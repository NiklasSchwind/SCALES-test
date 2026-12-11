"""
scales_dit: outpainting DiT for monthly regional tas/pr, conditioned on a
causal GSAT Transformer instead of an SSM.

    GSAT path (annual, K, from the trajectory start)
        -> GSATEncoder (pre-trained, frozen by default)
        -> baseline: forced response of normalised tas and pr, per calendar
           month of every year (`encoder.monthly`, default) or per year
    month m of a window starting at trajectory month st reads year
    (st + m) // 12 and calendar month (st + m) % 12

    DiT target (residual=True): x = (field - baseline) / sd[calendar month],
    the internal variability, scaled per channel and calendar month
    (`dit.residual_norm`; sd from the training data after stage 1)
    conditioning per month: c = MLP([P_b base, (P_h h), P_f mem(x_ctx), month])
    sampling: block by block (`context_len` months of context, `block_len`
    generated), each block's context the previous output; baseline added back.
    Without a starting context the first window is generated from the
    baseline alone (context_len + block_len months).

Training context (as in the ScalesMesh DiT): each block's clean context is a
random length from `dit.context_lengths` (default every whole year up to
context_len), or none at all with probability `dit.p_no_context`; the rest of
the window is generated and scored. With a fixed full context the DiT learns
that the level of its context is the best predictor of what follows, and a
free-running DiT then keeps its own offsets; with short or no context it has
to get the level from the baseline. Validation and sampling use the full
context (validation also reports the no-context loss).

What is the same as `ssm_dit_model.annual_elbo_dit` with `--dit_residual
--cond_no_u`: the DiT backbone (`DiT1D`, adaLN-Zero, one token per month,
dropout), linear flow matching with the context held clean, the field memory
(EMAs of completed years of the context), the month embedding, the
context-offset augmentation, block-wise sampling. What replaces the SSM: the
baseline comes from the GSAT Transformer, there is no z and no encoder of the
field history: the forecast starts from the field context alone.

Several ESMs (`cnp.z_dim` > 0): z_cnp is inferred from a context set of the
ESM's own months (`GSATEncoder.posterior`) and conditions the baseline
(stage 1, see gsat_encoder.py) and the DiT: the mean of q(z_cnp) of every
encoder seed, through an MLP, is added to the diffusion-time embedding, so it
drives every block's adaLN (as a class label does in a DiT; the old
multi_esm_model `ESMDiT1D`). It is one vector per sample, computed once from
the true history, so ESM identity cannot drift when later blocks run on
generated context. The last layer is zero-initialised. In training the
context set comes from another trajectory of the same ESM (the dataset's
`CNPContextSampler`); at inference it is the history passed to
`sample`/`sample_blocks` (its last `cnp.context_len` months), which therefore
should be longer than the DiT context: `history_len`.

End-to-end climate representation (`climate.enabled`, default): a second,
small causal GSAT Transformer (`ClimateEncoder`, QK-norm) is trained with the
DiT by the flow loss alone. Per DiT window, its per-year states are pooled
(mean over the window's months, or the state of its last year) to one vector
per sample, mapped by an MLP to the DiT width and added to the diffusion-time
embedding, so it modulates every block through adaLN (global conditioning, as
the ScalesMesh DiT conditions on its climate embedding). The baseline stays:
it sets the level of each month, and the DiT still generates the residual
around it. Without the climate vector, everything the DiT knows about the
forcing passes through the baseline, a forced MEAN of 2R channels fitted in
stage 1 (a rank-`baseline_rank` projection of it): whatever else of the GSAT
history matters for the field (the state dependence of variability, of the
seasonal cycle and of the covariance; where the baseline is biased) cannot
reach the DiT. One vector per window, not per month, so it cannot give the
DiT the instantaneous GSAT of every month, the shortcut that did not transfer
to SSP126 in the SSM+DiT (below).

Why no GSAT summaries in the per-month conditioning by default (`cond: [baseline]`): with
GSAT in the conditioning the SSM+DiT took a shortcut from the instantaneous
GSAT that did not transfer to held-out scenarios (SOO in SSP126). The encoder
state can be added with `cond: [baseline, hidden]`.
"""

import math
import os

import numpy as np
import torch
import torch.nn as nn

from proto_scales.scales_dit_archive.gsat_encoder import ClimateEncoder, GSATEncoder
from proto_scales.ssm_dit_model.dit import DiT1D
from proto_scales.ssm_dit_model.memory_kernel import MultiTimescaleMemory

MONTHS = 12
TIME_EMBED_SCALE = 1000.0       # flow time t in [0, 1] -> the DiT's timestep embedder
COND_OPTIONS = ("baseline", "hidden")


def _months(st, T, device):
    """Trajectory months st .. st+T-1, [B, T]."""
    return st.view(-1, 1).to(device) + torch.arange(T, device=device)


def monthly(x_ann, st, T):
    """Annual [B, Y, C] -> monthly [B, T, C] for months st .. st+T-1 of the
    trajectory (st: [B] long). Years past the end reuse the last one."""
    yi = (_months(st, T, x_ann.device) // MONTHS).clamp(max=x_ann.shape[1] - 1)
    return torch.gather(x_ann, 1, yi.unsqueeze(-1).expand(-1, -1, x_ann.shape[-1]))


def baseline_months(base, st, T):
    """Baseline [B, Y, P, C] (P = 12 calendar months or 1 annual value) ->
    [B, T, C] for months st .. st+T-1 of the trajectory."""
    B, Y, P, C = base.shape
    m = _months(st, T, base.device)
    yi = (m // MONTHS).clamp(max=Y - 1)
    pi = (m % MONTHS) if P == MONTHS else torch.zeros_like(m)
    flat = base.reshape(B, Y * P, C)
    return torch.gather(flat, 1, (yi * P + pi).unsqueeze(-1).expand(-1, -1, C))


class GlobalDiT(DiT1D):
    """`DiT1D` whose adaLN vector is t_embed(t) [+ esm_embed(z_cnp)]
    [+ clim_embed(climate vector)], one vector per sample that modulates
    every block. esm_dim 0 / clim_dim 0: no such input (then the state dict
    is that of a `DiT1D`). esm_embed's last layer starts at zero (z_cnp
    enters gradually); clim_embed's does not, so the climate encoder gets a
    gradient as soon as the blocks' adaLN layers leave zero."""

    def __init__(self, in_channels, cond_dim, max_len, esm_dim=0, clim_dim=0, **kw):
        super().__init__(in_channels, cond_dim, max_len, **kw)
        hidden = self.x_embed.out_features
        self.esm_dim, self.clim_dim = int(esm_dim), int(clim_dim)
        if self.esm_dim:
            self.esm_embed = nn.Sequential(nn.Linear(esm_dim, hidden), nn.SiLU(),
                                           nn.Linear(hidden, hidden))
            nn.init.zeros_(self.esm_embed[-1].weight)
            nn.init.zeros_(self.esm_embed[-1].bias)
        if self.clim_dim:
            self.clim_embed = nn.Sequential(nn.Linear(clim_dim, hidden), nn.SiLU(),
                                            nn.Linear(hidden, hidden))

    def forward(self, x, t_diff, cond, mask, esm=None, clim=None):
        B, T, _ = x.shape
        if T > self.max_len:
            raise ValueError(f"sequence length {T} exceeds max_len {self.max_len}")
        h = self.x_embed(torch.cat([x, mask], dim=-1))
        h = h + self.pos_embed[:, :T] + self.cond_embed(cond)
        c = self.t_embed(t_diff)
        if self.esm_dim:
            if esm is None:
                raise ValueError("a multi-ESM DiT needs z_cnp")
            c = c + self.esm_embed(esm)
        if self.clim_dim:
            if clim is None:
                raise ValueError("this DiT needs the climate vector")
            c = c + self.clim_embed(clim)
        for blk in self.blocks:
            h = blk(h, c)
        return self.final(h, c)


def context_choices(dc):
    """Training context lengths (months), validated."""
    cl = sorted({int(c) for c in dc.context_lengths}) or list(
        range(MONTHS, dc.context_len + 1, MONTHS))
    bad = [c for c in cl if not 0 < c <= dc.context_len]
    if bad:
        raise ValueError(f"dit.context_lengths must be in (0, context_len={dc.context_len}]; "
                         f"got {bad}")
    if not 0.0 <= dc.p_no_context < 1.0:
        raise ValueError(f"dit.p_no_context must be in [0, 1), got {dc.p_no_context}")
    return cl


class Conditioning(nn.Module):
    """Per-month conditioning of one DiT window."""

    def __init__(self, dc, y_dim, h_dim):
        super().__init__()
        bad = set(dc.cond) - set(COND_OPTIONS)
        if bad:
            raise ValueError(f"unknown dit.cond entries {bad}; choose from {COND_OPTIONS}")
        self.use_base = "baseline" in dc.cond
        self.use_h = "hidden" in dc.cond
        C = 2 * y_dim
        self.mem = MultiTimescaleMemory(tuple(dc.timescales_years), learnable=dc.learnable_timescales)
        self.mem_dim = C * self.mem.n_tau
        self.mem_proj = nn.Linear(self.mem_dim, dc.field_memory_rank)
        self.month_embed = nn.Embedding(MONTHS, dc.month_embed_dim)
        in_dim = dc.field_memory_rank + dc.month_embed_dim
        if self.use_base:
            self.base_proj = nn.Linear(C, dc.baseline_rank)
            in_dim += dc.baseline_rank
        if self.use_h:
            self.h_proj = nn.Linear(h_dim, dc.hidden_rank)
            in_dim += dc.hidden_rank
        self.proj = nn.Sequential(nn.Linear(in_dim, dc.cond_dim), nn.SiLU(),
                                  nn.Linear(dc.cond_dim, dc.cond_dim))

    def forward(self, base, h, x_ctx, n_total, start_month):
        """base [B, n_total, C], h [B, n_total, H] or None, x_ctx [B, n_ctx, C]
        (the context as the DiT sees it; n_ctx may be 0), start_month [B]."""
        B, n_ctx = x_ctx.shape[:2]
        if n_ctx == 0:
            m = x_ctx.new_zeros(B, n_total, self.mem_dim)
        else:
            m = self.mem(x_ctx)                                  # completed years only
            m = torch.cat([m, m[:, -1:].expand(B, n_total - n_ctx, -1)], dim=1)
        months = (start_month.view(-1, 1) + torch.arange(n_total, device=x_ctx.device)) % MONTHS
        parts = [self.mem_proj(m), self.month_embed(months)]
        if self.use_base:
            parts.append(self.base_proj(base))
        if self.use_h:
            parts.append(self.h_proj(h))
        return self.proj(torch.cat(parts, dim=-1))


class ScalesDiT(nn.Module):
    """
    forward(field, g, st, block_idx) -> loss (training; call through DDP)
    sample(field_ctx, g, ctx_start, n_fut) -> generated field (normalised)

    field: [B, context_len + horizon, 2R] normalised tas then pr; g: [B, Y]
    annual GSAT (K) from the trajectory start; st: [B] months since the
    trajectory start of the window's first month.
    """

    def __init__(self, cfg, encoder, y_dim):
        super().__init__()
        dc, ec = cfg.dit, cfg.encoder
        for name in ("context_len", "block_len"):
            if getattr(dc, name) % MONTHS:
                raise ValueError(f"dit.{name} must be whole years, got {getattr(dc, name)}")
        if dc.context_len < 2 * MONTHS:
            raise ValueError("dit.context_len must be >= 24 months (field memory)")
        self.y_dim = y_dim
        self.C = 2 * y_dim
        self.context_len, self.block_len = dc.context_len, dc.block_len
        self.window = dc.context_len + dc.block_len
        self.context_lengths = context_choices(dc)
        self.p_no_context = dc.p_no_context
        self.residual = dc.residual
        self.residual_norm = dc.residual and dc.residual_norm
        # std of the residual per calendar month and channel (set_residual_scale);
        # ones = no scaling
        self.register_buffer("res_sd", torch.ones(MONTHS, self.C))
        # GSAT scaler (K <-> normalised u) for the SSM+DiT-compatible API
        self.register_buffer("u_mean", torch.zeros(()))
        self.register_buffer("u_std", torch.ones(()))
        self.n_flow_steps = dc.n_flow_steps
        self.ctx_offset_std = dc.ctx_offset_std
        self.freeze_encoder = ec.freeze
        self.finetune_weight = ec.finetune_weight
        self.encoder = encoder
        if self.freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self.cond = Conditioning(dc, y_dim, encoder.h_dim)
        kw = dict(hidden=dc.hidden, depth=dc.depth, heads=dc.heads, mlp_ratio=dc.mlp_ratio,
                  dropout=dc.dropout, qk_norm=dc.qk_norm)
        self.multi_esm = encoder.z_dim > 0
        self.cnp_len = cfg.cnp.context_len if self.multi_esm else 0
        cc = cfg.climate
        self.climate = ClimateEncoder.from_config(cc) if cc.enabled else None
        if cc.pool not in ("mean", "last"):
            raise ValueError(f"climate.pool must be 'mean' or 'last', got {cc.pool!r}")
        self.clim_pool = cc.pool
        self.dit = GlobalDiT(self.C, dc.cond_dim, self.window,
                             esm_dim=encoder.esm_dim if self.multi_esm else 0,
                             clim_dim=self.climate.out_dim if self.climate is not None else 0,
                             **kw)

    @property
    def history_len(self):
        """Months of history `sample_blocks` should get: the DiT context, or
        the CNP context set if longer (multi-ESM)."""
        return max(self.context_len, self.cnp_len)

    def esm_latent(self, ctx):
        """z_cnp from a context set (field [B, L, C], g [B, Y], st [B]):
        q's mean of every seed [B, seeds, z_dim], or None (one ESM)."""
        if not self.multi_esm:
            return None
        if ctx is None:
            raise ValueError("a multi-ESM model needs a context set for z_cnp")
        grad = torch.enable_grad() if (self.training and not self.freeze_encoder) else torch.no_grad()
        with grad:
            return self.encoder.posterior(*ctx)[0]

    def _dit(self, x, t, cond, mask, z, clim=None):
        return self.dit(x, t, cond, mask, None if z is None else z.flatten(1), clim)

    def set_climate_stats(self, g_list):
        """Feature standardisation of the climate encoder from the training
        GSAT paths (list of [Y] arrays); no-op without it."""
        if self.climate is not None:
            self.climate.set_feature_stats(g_list)

    def climate_states(self, g):
        """Per-year states of the climate encoder [B, Y, d], or None."""
        return None if self.climate is None else self.climate(g)

    def climate_vec(self, hc, st, n):
        """Climate vector [B, d] of the window of n months starting at
        trajectory month st [B] (None without the climate encoder)."""
        if hc is None:
            return None
        if self.clim_pool == "mean":
            return monthly(hc, st, n).mean(1)
        yi = ((st.to(hc.device) + n - 1) // MONTHS).clamp(max=hc.shape[1] - 1)
        return hc[torch.arange(hc.shape[0], device=hc.device), yi]

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    # ------------------------------------------------------------------
    def _sd(self, st, T, device):
        """res_sd for months st .. st+T-1: [B, T, C]."""
        return self.res_sd[_months(st, T, device) % MONTHS]

    def to_dit(self, field, base, st):
        """Field -> what the DiT generates: the field, or the (scaled) residual."""
        if not self.residual:
            return field
        x = field - base
        return x / self._sd(st, x.shape[1], x.device) if self.residual_norm else x

    def from_dit(self, x, base, st):
        if not self.residual:
            return x
        if self.residual_norm:
            x = x * self._sd(st, x.shape[1], x.device)
        return x + base

    @torch.no_grad()
    def set_residual_scale(self, items, batch=16, sampler=None):
        """res_sd from training trajectories (dicts with field [T, C], g [Y]):
        the std of field - baseline per calendar month and channel.
        Multi-ESM: the baseline with z_cnp from a context set of another
        trajectory of the same ESM (`sampler`)."""
        if not self.residual_norm:
            return None
        dev = self.res_sd.device
        s1 = torch.zeros(MONTHS, self.C, dtype=torch.float64, device=dev)
        s2, n = torch.zeros_like(s1), torch.zeros(MONTHS, 1, dtype=torch.float64, device=dev)
        for i in range(0, len(items), batch):
            for j, t in enumerate(items[i:i + batch]):
                f = torch.as_tensor(t["field"], device=dev)
                g = torch.as_tensor(t["g"], dtype=torch.float32, device=dev)[None]
                z = None
                if self.multi_esm:
                    ctx = tuple(x.to(dev) for x in sampler.batch([t], fixed_seed=i + j))
                    z = self.encoder.posterior(*ctx)[0]
                base = baseline_months(self.encoder(g, z)[0], torch.zeros(1, dtype=torch.long,
                                                                          device=dev), f.shape[0])[0]
                r = (f - base).double().view(-1, MONTHS, self.C)          # whole years
                s1 += r.sum(0)
                s2 += (r ** 2).sum(0)
                n += r.shape[0]
        mean = s1 / n
        sd = (s2 / n - mean ** 2).clamp(min=1e-12).sqrt()
        self.res_sd.copy_(sd.float())
        return mean.float(), sd.float()

    @property
    def dit_residual(self):
        return self.residual

    def set_u_scaler(self, u_scaler):
        """Store the GSAT StandardScaler (fitted on u [N, T, 1])."""
        self.u_mean.fill_(float(np.asarray(u_scaler.mean_).reshape(-1)[0]))
        self.u_std.fill_(float(np.asarray(u_scaler.std_).reshape(-1)[0]))

    def encode(self, g, st, T, z=None):
        """Monthly baseline [B, T, C] and encoder state (or None) for months
        st .. st+T-1 of the trajectory; z: z_cnp (multi-ESM)."""
        ctx = torch.no_grad() if self.freeze_encoder else torch.enable_grad()
        with ctx:
            base_y, h_y = self.encoder(g, z)
        base = baseline_months(base_y, st, T)
        h = monthly(h_y, st, T) if self.cond.use_h else None
        return base, h

    def block_bounds(self, b, n_fut):
        bs = self.context_len + b * self.block_len
        nb = min(self.block_len, self.context_len + n_fut - bs)
        if nb <= 0:
            raise IndexError(f"block {b} is past the end of a {n_fut}-month future")
        return bs - self.context_len, bs, nb

    def n_blocks(self, n_fut):
        return max(1, math.ceil(n_fut / self.block_len))

    def draw_context(self):
        """Training context length (months) for one block."""
        if torch.rand(()) < self.p_no_context:
            return 0
        return self.context_lengths[int(torch.randint(len(self.context_lengths), ()))]

    @staticmethod
    def _mask(B, n_total, n_ctx, device):
        mask = torch.zeros(B, n_total, 1, device=device)
        mask[:, :n_ctx] = 1.0
        return mask

    # ------------------------------------------------------------------
    def forward(self, *args, **kwargs):
        return self.loss(*args, **kwargs)

    def flow_loss(self, x_win, base_win, h_win, start_month, n_ctx, t=None, z=None, clim=None):
        """Flow matching on one window: the first n_ctx months are clean
        context, the rest is generated and scored."""
        B, n_total, _ = x_win.shape
        if self.training and self.ctx_offset_std > 0 and n_ctx > 0:
            # constant offset per sample and channel on the context only: the
            # level of the context stops being a reliable predictor, so a
            # free-running DiT does not carry its own offsets forward
            s = torch.rand(B, 1, 1, device=x_win.device) * self.ctx_offset_std
            shift = s * torch.randn(B, 1, self.C, device=x_win.device)
            x_win = torch.cat([x_win[:, :n_ctx] + shift, x_win[:, n_ctx:]], dim=1)
        cond = self.cond(base_win, h_win, x_win[:, :n_ctx], n_total, start_month)
        mask = self._mask(B, n_total, n_ctx, x_win.device)
        if t is None:
            t = torch.rand(B, device=x_win.device)
        x1 = torch.randn_like(x_win)
        tb = t.view(B, 1, 1)
        x_in = mask * x_win + (1.0 - mask) * ((1.0 - tb) * x_win + tb * x1)
        pred = self._dit(x_in, t * TIME_EMBED_SCALE, cond, mask, z, clim)
        gen = 1.0 - mask
        return (((pred - (x1 - x_win)) ** 2) * gen).sum() / (gen.sum() * self.C)

    def loss(self, field, g, st, block_idx=(0,), t=None, n_ctx=None, return_parts=False,
             cnp_field=None, cnp_g=None, cnp_st=None):
        """Mean flow loss over the blocks in `block_idx`. Context per block:
        random (training) or `n_ctx` / context_len (evaluation, or when given).
        Multi-ESM: the context set for z_cnp (cnp_field [B, L, C], cnp_g, cnp_st)."""
        B, W, _ = field.shape
        n_fut = W - self.context_len
        z = self.esm_latent(None if cnp_field is None else (cnp_field, cnp_g, cnp_st))
        base, h = self.encode(g, st, W, z)
        hc = self.climate_states(g)
        x = self.to_dit(field, base, st)
        terms, parts = [], {}
        for b in block_idx:
            w0, bs, nb = self.block_bounds(int(b), n_fut)
            win = slice(w0, bs + nb)
            L = n_ctx if n_ctx is not None else (
                self.draw_context() if self.training else self.context_len)
            d = self.flow_loss(x[:, win], base[:, win], None if h is None else h[:, win],
                               (st + w0) % MONTHS, L, t, z,
                               self.climate_vec(hc, st + w0, bs + nb - w0))
            terms.append(d)
            parts[f"flow_blk{int(b)}"] = d.detach()
        total = torch.stack(terms).mean()
        parts["flow"] = total.detach()
        if not self.freeze_encoder and self.finetune_weight > 0:
            # keep the baseline the forced response while the DiT trains it too
            enc = ((field - base) ** 2).mean()
            total = total + self.finetune_weight * enc
            parts["encoder_mse"] = enc.detach()
        return (total, parts) if return_parts else total

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _sample_window(self, cond, x_ctx, n_gen, n_steps, generator, z=None, clim=None):
        B, n_ctx, _ = x_ctx.shape
        n_total = n_ctx + n_gen
        mask = self._mask(B, n_total, n_ctx, x_ctx.device)
        obs = torch.cat([x_ctx, x_ctx.new_zeros(B, n_gen, self.C)], dim=1)
        x = torch.randn(B, n_total, self.C, device=x_ctx.device, generator=generator)
        x = mask * obs + (1.0 - mask) * x
        ts = torch.linspace(1.0, 0.0, n_steps + 1, device=x_ctx.device)
        for i in range(n_steps):
            v = self._dit(x, ts[i].repeat(B) * TIME_EMBED_SCALE, cond, mask, z, clim)
            x = x - (ts[i] - ts[i + 1]) * v
            x = mask * obs + (1.0 - mask) * x
        return x[:, n_ctx:]

    @torch.no_grad()
    def sample(self, field_ctx, g, ctx_start, n_fut, n_steps=None, generator=None,
               return_baseline=False, field_fut_true=None, z=None):
        """
        field_ctx [B, L, 2R] normalised: the months before the forecast start
        (the last context_len are used), or None / L = 0 to start from the
        baseline alone. ctx_start [B] or int: trajectory month of
        field_ctx[:, 0] (with no context: of the first forecast month).
        g [B, Y] annual GSAT (K) from the trajectory start through the end of
        the forecast; n_fut months. `field_fut_true` [B, n_fut, 2R]: teacher
        forcing, every block's context is the true field instead of the
        generated one (diagnostic). Returns the generated field
        [B, n_fut, 2R] (normalised), plus the monthly baseline over the
        forecast with `return_baseline`. Multi-ESM: z_cnp from the last
        `cnp.context_len` months of field_ctx (all of it if shorter), unless
        `z` [B, seeds, z_dim] is given.
        """
        B = g.shape[0]
        dev = g.device
        L = 0 if field_ctx is None else field_ctx.shape[1]
        n_c0 = min(L, self.context_len)
        s0 = torch.as_tensor(ctx_start, device=dev).long().expand(B) + (L - n_c0)
        need_y = int((s0.max() + n_c0 + n_fut - 1) // MONTHS) + 1
        if g.shape[1] < need_y:
            raise ValueError(f"g covers {g.shape[1]} yr, the forecast needs {need_y}")
        n_steps = self.n_flow_steps if n_steps is None else int(n_steps)
        if self.multi_esm and z is None:
            if L == 0:
                raise ValueError("multi-ESM sampling needs a history (for z_cnp) or z")
            n_z = min(L, self.cnp_len)
            z = self.esm_latent((field_ctx[:, -n_z:].to(dev), g,
                                 torch.as_tensor(ctx_start, device=dev).long().expand(B) + (L - n_z)))
        base, h = self.encode(g, s0, n_c0 + n_fut, z)
        hc = self.climate_states(g)
        hist = base.new_zeros(B, 0, self.C)
        if n_c0:
            hist = self.to_dit(field_ctx[:, -n_c0:].to(dev), base[:, :n_c0], s0)
        true = None
        if field_fut_true is not None:
            true = torch.cat([hist, self.to_dit(field_fut_true[:, :n_fut].to(dev),
                                                base[:, n_c0:], s0 + n_c0)], dim=1)
        while hist.shape[1] < n_c0 + n_fut:
            have = hist.shape[1]
            n_c = min(self.context_len, have)
            n_gen = min(self.window - n_c, n_c0 + n_fut - have) if n_c == 0 else min(
                self.block_len, n_c0 + n_fut - have)
            w0 = have - n_c
            win = slice(w0, have + n_gen)
            ctx = (hist if true is None else true)[:, w0:have]
            cond = self.cond(base[:, win], None if h is None else h[:, win],
                             ctx, n_c + n_gen, (s0 + w0) % MONTHS)
            clim = self.climate_vec(hc, s0 + w0, n_c + n_gen)
            hist = torch.cat([hist, self._sample_window(cond, ctx, n_gen, n_steps,
                                                        generator, z, clim)], dim=1)
        fut = self.from_dit(hist[:, n_c0:], base[:, n_c0:], s0 + n_c0)
        return (fut, base[:, n_c0:]) if return_baseline else fut

    # ------------------------------------------------------------------
    # SSM+DiT-compatible inference API (annual_elbo_dit.AnnualELBOOutpaintingDiT)
    # ------------------------------------------------------------------
    def gsat_path(self, u_pre, u_ctx, u_fut, start_month=0):
        """
        Normalised monthly u (u_pre optional, u_ctx, u_fut; [B, T, 1]) -> annual
        GSAT in K [B, Y] and the trajectory month of u_ctx[:, 0] [B].

        The encoder was trained on calendar years from the trajectory start, so
        the series is left-padded with its first value up to a January
        (`start_month` = calendar month of u_ctx[:, 0]; padding with a constant
        is the same as starting the path there) and right-padded with its last
        value to whole years. Give `u_pre` back to the trajectory start
        whenever you have it: the encoder reads the path from where it begins.
        """
        u = torch.cat([x for x in (u_pre, u_ctx, u_fut) if x is not None], dim=1)[..., 0]
        u = u * self.u_std + self.u_mean
        B = u.shape[0]
        P = 0 if u_pre is None else u_pre.shape[1]
        sm = torch.as_tensor(start_month).reshape(-1).long()
        if sm.numel() > 1 and not torch.all(sm == sm[0]):
            raise ValueError("start_month must be the same for the whole batch")
        pad = (int(sm[0]) - P) % MONTHS
        tail = (-(pad + u.shape[1])) % MONTHS
        u = torch.cat([u[:, :1].expand(B, pad), u, u[:, -1:].expand(B, tail)], dim=1)
        g = u.view(B, -1, MONTHS).mean(-1)
        return g, torch.full((B,), pad + P, dtype=torch.long, device=u.device)

    @torch.no_grad()
    def sample_blocks(self, tas_ctx, pr_ctx, u_ctx, u_fut, start_month=0,
                      n_steps=None, generator=None,
                      tas_fut_true=None, pr_fut_true=None, return_baseline=False,
                      enc_months=None, u_pre=None):
        """
        Same call and return as `AnnualELBOOutpaintingDiT.sample_blocks`: all
        inputs normalised with the run's scalers (y/pr/u_scaler.out), u monthly
        and aligned with the field (u_ctx with tas_ctx, u_fut with the
        forecast), `u_pre` the GSAT before u_ctx (back to the trajectory start),
        `start_month` the calendar month of tas_ctx[:, 0]. The DiT reads the
        last `context_len` months of the history (a 0-month history starts
        from the baseline alone). `enc_months` is accepted and ignored: there
        is no field encoder. Teacher forcing with tas_fut_true / pr_fut_true.
        Returns (tas, pr[, tas_base, pr_base]), each [B, len(u_fut), y_dim];
        the baseline is the monthly forced response. Multi-ESM: z_cnp is
        inferred from the history (its last cnp.context_len months), so pass
        at least `history_len` months.
        """
        g, st = self.gsat_path(u_pre, u_ctx, u_fut, start_month)
        field_ctx = torch.cat([tas_ctx, pr_ctx], dim=-1)
        true = None if tas_fut_true is None else torch.cat([tas_fut_true, pr_fut_true], dim=-1)
        H = u_fut.shape[1]
        fut, base = self.sample(field_ctx, g, st, H, n_steps=n_steps, generator=generator,
                                return_baseline=True, field_fut_true=true)
        R = self.y_dim
        res = (fut[..., :R], fut[..., R:])
        return res + (base[..., :R], base[..., R:]) if return_baseline else res

    @torch.no_grad()
    def ssm_mean(self, tas_hist, pr_hist, u_hist, u_fut, enc_months=None, u_pre=None,
                 start_month=None):
        """
        Same call and return as `AnnualELBOOutpaintingDiT.ssm_mean`: the
        forced response (here: the GSAT encoder's baseline) as annual means over
        u_fut, (tas, pr) each [B, Y_fut, y_dim]. Deterministic. `start_month`
        (calendar month of u_hist[:, 0]) defaults to the one implied by u_pre
        starting in January, or January without u_pre.
        """
        if start_month is None:
            start_month = 0 if u_pre is None else u_pre.shape[1] % MONTHS
        g, st = self.gsat_path(u_pre, u_hist, u_fut, start_month)
        H = u_fut.shape[1]
        z = None
        if self.multi_esm:
            L = tas_hist.shape[1]
            n_z = min(L, self.cnp_len)
            hist = torch.cat([tas_hist, pr_hist], dim=-1)[:, -n_z:]
            z = self.esm_latent((hist, g, st + (L - n_z)))
        base, _ = self.encode(g, st + u_hist.shape[1], H, z)
        Y = H // MONTHS
        ann = base[:, :Y * MONTHS].reshape(base.shape[0], Y, MONTHS, self.C).mean(2)
        return ann[..., :self.y_dim], ann[..., self.y_dim:]

    @torch.no_grad()
    def forced(self, g, annual=True, z=None):
        """Forced response of GSAT paths g [B, Y] (normalised): [B, Y, C]
        annual means, or [B, Y, P, C] per calendar month with annual=False.
        z: z_cnp [B, seeds, z_dim] (multi-ESM; see `esm_latent`)."""
        base = self.encoder(g, z)[0]
        return base.mean(2) if annual else base


# ─────────────────────────────────────────────────────────────────────────────
def build_model(cfg, y_dim, encoder=None):
    if encoder is None:
        encoder = GSATEncoder.from_config(cfg.encoder, 2 * y_dim, cfg.cnp)
    return ScalesDiT(cfg, encoder, y_dim)


def load_scales_dit_annual(run_dir, y_dim=None, u_dim=1, device="gpu", ema=True,
                          checkpoint=None, u_scaler=None, **_):
    """
    Same signature, checkpoint selection and return as
    `annual_elbo_dit.load_elbo_dit_annual`: checkpoint None/"latest" -> the
    highest epoch in run_dir/checkpoints, else model_out; "model_out" or an
    epoch number explicitly; `ema` picks the weights of an epoch checkpoint.
    y_dim and u_dim are checked against the run. `u_scaler` (a path or a
    StandardScaler) overrides run_dir/u_scaler.out; runs that predate it get
    it refitted from their data (see `refit_u_scaler`). Returns (model,
    tas_scaler, pr_scaler, u_scaler), model in eval mode.
    """
    import glob
    import re
    from proto_scales.ssm_model.scales_ssm import StandardScaler

    if device in ("gpu", "cuda"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if checkpoint in (None, "latest"):
        eps = [int(re.search(r"epoch(\d+)", f).group(1)) for f in
               glob.glob(os.path.join(run_dir, "checkpoints", "scales_dit_epoch*.pt"))]
        checkpoint = max(eps) if eps else None
    elif checkpoint == "model_out":
        checkpoint = None
    model, tas_sc, pr_sc, regions, _ = load_scales_dit(run_dir, device, checkpoint, ema)
    if y_dim is not None and int(y_dim) != len(regions):
        raise ValueError(f"y_dim {y_dim} != {len(regions)} regions of the run")
    if int(u_dim) != 1:
        raise ValueError("scales_dit reads one forcing (GSAT): u_dim must be 1")
    u_path = os.path.join(run_dir, "u_scaler.out")
    if u_scaler is not None:
        u_sc = StandardScaler.from_file(u_scaler) if isinstance(u_scaler, str) else u_scaler
    elif os.path.exists(u_path):
        u_sc = StandardScaler.from_file(u_path)
    else:
        u_sc = refit_u_scaler(run_dir, tas_sc)
    model.set_u_scaler(u_sc)
    return model, tas_sc, pr_sc, u_sc


def refit_u_scaler(run_dir, tas_sc=None, save=True):
    """
    The GSAT scaler of a run that predates u_scaler.out: refit exactly as
    training does (same scenarios, members and split from its config.yaml, so
    the same scaler), checked against the run's saved tas scaler, and written
    to run_dir/u_scaler.out for the next load. Reads the run's data (its
    data.cluster / data.path / data.cache).
    """
    from proto_scales.scales_dit_archive.config import load_run_config
    from proto_scales.scales_dit_archive.data import fit_scalers, load_members, split_members

    cfg = load_run_config(run_dir, verbose=False)
    print(f"[load] {run_dir} has no u_scaler.out: refitting it from {cfg.data.data_path()}")
    train, _ = split_members(load_members(cfg.data)[0])
    tas_fit, _, u_sc = fit_scalers(train)
    if tas_sc is not None and not (np.allclose(tas_fit.mean_, tas_sc.mean_)
                                   and np.allclose(tas_fit.std_, tas_sc.std_)):
        raise RuntimeError("the refitted tas scaler differs from the run's y_scaler.out: the "
                           "data differ from training; pass u_scaler= explicitly")
    if save:
        u_sc.save(os.path.join(run_dir, "u_scaler.out"))
        print(f"[load] wrote {os.path.join(run_dir, 'u_scaler.out')} (checked against y_scaler.out)")
    return u_sc


def load_scales_dit(run_dir, device="cpu", checkpoint=None, ema=True):
    """(model, tas_scaler, pr_scaler, regions, cfg) from a training run.
    checkpoint: None -> model_out (best EMA); else an epoch number."""
    from proto_scales.scales_dit_archive.config import load_run_config
    from proto_scales.ssm_model.scales_ssm import StandardScaler

    cfg = load_run_config(run_dir)
    with open(os.path.join(run_dir, "regions.txt")) as f:
        regions = f.read().split()
    model = build_model(cfg, len(regions))
    if checkpoint is None:
        sd = torch.load(os.path.join(run_dir, "model_out"), map_location="cpu")
    else:
        ck = torch.load(os.path.join(run_dir, "checkpoints", f"scales_dit_epoch{int(checkpoint):04d}.pt"),
                        map_location="cpu")
        sd = ck["ema" if ema else "model"]
    # buffers added after the first runs; their defaults are what those runs
    # used (no residual scaling; the u scaler is set by load_scales_dit_annual)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if k not in ("res_sd", "u_mean", "u_std")]
    if bad or unexpected:
        raise RuntimeError(f"state dict of {run_dir} does not match its config: missing "
                           f"{bad}, unexpected {unexpected}")
    model.to(device).eval()
    tas_sc = StandardScaler.from_file(os.path.join(run_dir, "y_scaler.out"))
    pr_sc = StandardScaler.from_file(os.path.join(run_dir, "pr_scaler.out"))
    return model, tas_sc, pr_sc, regions, cfg
