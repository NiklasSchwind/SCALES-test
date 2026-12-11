"""
scales_original_dit: the MISCH-MASCH network (github.com/NiklasSchwind/
MischMasch, misch_masch/model.py, commit 8235e89) with rectified flow instead
of v-prediction diffusion, behind our inference API.

Network (unchanged, `MischMaschDiT`)
    one token per month, channels = all regions of tas and pr; input
    [x_t, clean context, context mask] (2C + 1) -> d_model, + learned
    position + calendar-month embedding; adaLN-Zero DiT blocks with RMS
    QK-norm; the conditioning vector c = MLP(timestep embedding)
    + MLP(GMT encoder) + ESM embedding drives every block. The GMT encoder is
    a causal Transformer over the normalised annual GMT of the whole
    trajectory (sinusoidal year positions), read out at the last year of the
    window and concatenated with explicit path features (level, 10-yr mean,
    10/50-yr trends, running mean, cumulative GMT, peak, overshoot depth,
    elapsed years).

Flow matching instead of diffusion (`flow_loss`, `sample_window`)
    x_t = (1 - t) x0 + t noise, t ~ U(0, 1), target velocity noise - x0
    (the convention of scales_dit); the network's timestep input is
    t * flow.time_scale (1000: the range of their diffusion timesteps, so the
    same sinusoidal embedding). Everything else of their loss is kept: the
    clean prefix replaces x_t inside the context, the loss is the mean
    squared error over the generated positions only. Sampling: Euler from
    t = 1 to 0 in flow.sample_steps steps with the context pinned; the
    ensemble spread comes from the initial noise (their sampler is ancestral,
    eta = 1, so its spread also came from per-step noise). Their optional
    GMT-consistency projector is not ported (it needs area weights; their run
    script does not use it).

Inference API (as scales_dit / the SSM+DiT)
    `load_scales_original_dit_annual(run_dir, ...)` -> (model, tas_scaler,
    pr_scaler, u_scaler); `model.sample_blocks(tas_ctx, pr_ctx, u_ctx, u_fut,
    start_month, n_steps, generator, tas_fut_true, pr_fut_true, ..., u_pre)`
    with everything normalised with the run's StandardScalers
    (y/pr/u_scaler.out). Internally the field goes back to physical units and
    into the MISCH-MASCH normalisation (signed cube root of pr, per channel
    and calendar month), and back. Windows of `crop.window` months walk the
    forecast with a stride of `crop.inference_stride` (default window // 2,
    their run script): each window gets the previous window - stride months
    as clean context (the true history for the first one), the last window
    takes more context so it keeps its full length (as their sampler snaps
    the last window to the end). `ssm_mean` returns (None, None): there is
    no forced-response output.
"""

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from proto_scales.scales_original_dit.data import (MONTHS, Normalizer, gmt_path_features, window_features,
                                                   n_gmt_features)

# ─────────────────────────── MISCH-MASCH network (verbatim) ──────────────────


def timestep_embedding(t, dim, max_period=10_000.0):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def sinusoidal_positions(n, dim, device=None):
    pos = torch.arange(n, dtype=torch.float32, device=device)
    return timestep_embedding(pos, dim)


class RMSNorm(nn.Module):
    """RMS normalisation, computed in fp32 so it is safe under bf16 autocast."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(dt)


class SelfAttention(nn.Module):
    """Multi-head self-attention with optional QK normalisation."""

    def __init__(self, dim, n_heads, dropout=0.0, causal=False, qk_norm=True):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.causal = causal
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.dropout = dropout
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x):
        B, L, D = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=self.causal)
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.proj(out)


class Mlp(nn.Module):
    def __init__(self, dim, ratio, dropout=0.0):
        super().__init__()
        hidden = int(dim * ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(approximate="tanh"),
            nn.Dropout(dropout), nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return self.net(x)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """Pre-LN transformer block with adaLN-Zero conditioning."""

    def __init__(self, dim, n_heads, mlp_ratio, dropout=0.0, qk_norm=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = SelfAttention(dim, n_heads, dropout, qk_norm=qk_norm)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim, mlp_ratio, dropout)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        x = x + g1.unsqueeze(1) * self.attn(modulate(self.norm1(x), s1, sc1))
        x = x + g2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), s2, sc2))
        return x


class PlainBlock(nn.Module):
    """Ordinary pre-LN block, used inside the (unconditioned) GMT encoder."""

    def __init__(self, dim, n_heads, mlp_ratio=4.0, causal=True, qk_norm=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, n_heads, causal=causal, qk_norm=qk_norm)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_ratio)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class GMTEncoder(nn.Module):
    """Encodes the full GMT history up to a given year into a vector (causal:
    one pass gives a valid embedding at every year end)."""

    def __init__(self, m, n_feats):
        super().__init__()
        d = m.gmt_d_model
        self.in_proj = nn.Linear(1, d)
        self.positional = getattr(m, "gmt_positional", True)
        self.register_buffer("pos", sinusoidal_positions(m.gmt_max_years, d), persistent=False)
        # kept when off, so the parameter set (and the optimiser) is unchanged
        self.pos_proj = nn.Linear(d, d)
        self.blocks = nn.ModuleList([
            PlainBlock(d, m.gmt_heads, causal=True, qk_norm=m.qk_norm)
            for _ in range(m.gmt_depth)
        ])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d + n_feats, m.cond_dim), nn.SiLU(),
            nn.Linear(m.cond_dim, m.cond_dim),
        )
        self.max_years = m.gmt_max_years
        self.pool = getattr(m, "gmt_pool", "last")

    def forward(self, gmt, end_year, feats, win_start=None, win_len=None):
        """gmt: (B, Y) normalised annual GMT. end_year: (B,). feats: (B, F).
        gmt_pool=mean also needs win_start, win_len (B,): the window's first
        trajectory month and its length."""
        B, Y = gmt.shape
        if Y > self.max_years:
            raise ValueError(f"GMT history of {Y} years exceeds gmt_max_years={self.max_years}")
        h = self.in_proj(gmt.unsqueeze(-1))
        if self.positional:
            h = h + self.pos_proj(self.pos[:Y]).unsqueeze(0)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        if self.pool == "mean":
            # mean of the yearly states over the window's months (each year
            # weighted by its months in the window)
            n = int(win_len.max())
            j = torch.arange(n, device=h.device)
            yi = ((win_start.view(B, 1) + j) // 12).clamp(0, Y - 1)            # (B, n)
            valid = (j.view(1, n) < win_len.view(B, 1)).to(h.dtype)
            hs = h.gather(1, yi.unsqueeze(-1).expand(B, n, h.shape[-1]))
            h_end = (hs * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        else:
            idx = end_year.clamp(0, Y - 1).view(B, 1, 1).expand(B, 1, h.shape[-1])
            h_end = h.gather(1, idx).squeeze(1)
        return self.head(torch.cat([h_end, feats], dim=-1))


class MischMaschDiT(nn.Module):
    """Denoiser / velocity network for a (C, W) window of regional tas/pr.
    `m`: the model config, `C`: number of channels (their cfg.data.n_channels)."""

    def __init__(self, m, C, n_gmt_feats):
        super().__init__()
        d = m.d_model
        self.C, self.d = C, d
        self.in_proj = nn.Linear(2 * C + 1, d)
        self.pos_emb = nn.Parameter(torch.zeros(1, m.max_window, d))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.month_emb = nn.Embedding(12, d)
        nn.init.normal_(self.month_emb.weight, std=0.02)

        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.gmt_encoder = GMTEncoder(m, n_gmt_feats)
        self.cond_proj = nn.Sequential(nn.Linear(m.cond_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.esm_emb = nn.Embedding(max(m.n_esm, 1), d)
        nn.init.zeros_(self.esm_emb.weight)

        self.blocks = nn.ModuleList([
            DiTBlock(d, m.n_heads, m.mlp_ratio, m.dropout, qk_norm=m.qk_norm)
            for _ in range(m.depth)
        ])
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.out_proj = nn.Linear(d, C)
        for mod in (self.ada_out[1], self.out_proj):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x_t, t, ctx, ctx_mask, gmt, end_year, gmt_feats, month_idx, esm_id=None,
                win_start=None, win_len=None):
        B, C, W = x_t.shape
        tok = torch.cat([x_t, ctx, ctx_mask.unsqueeze(1)], dim=1)
        h = self.in_proj(tok.transpose(1, 2))
        h = h + self.pos_emb[:, :W] + self.month_emb(month_idx)
        c = self.t_mlp(timestep_embedding(t, self.d))
        c = c + self.cond_proj(self.gmt_encoder(gmt, end_year, gmt_feats, win_start, win_len))
        if esm_id is not None:
            c = c + self.esm_emb(esm_id)
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.ada_out(c).chunk(2, dim=-1)
        h = modulate(self.norm_out(h), shift, scale)
        return self.out_proj(h).transpose(1, 2)


# ─────────────────────────── flow matching + our API ─────────────────────────
def _months(st, T, device):
    return st.view(-1, 1).to(device) + torch.arange(T, device=device)


class ScalesOriginalDiT(nn.Module):
    """`MischMaschDiT` (as `net`) + rectified flow + the MISCH-MASCH
    normaliser and our run's StandardScalers as buffers + our inference API."""

    COND_KEYS = ("ctx", "ctx_mask", "gmt", "end_year", "gmt_feats", "month_idx", "esm_id",
                 "win_start", "win_len")

    def __init__(self, cfg, n_tas, n_pr):
        super().__init__()
        self.cfg = cfg
        self.n_tas, self.n_pr = int(n_tas), int(n_pr)
        self.y_dim = self.n_tas
        C = self.C = self.n_tas + self.n_pr
        self.net = MischMaschDiT(cfg.model, C, n_gmt_features(cfg.model))
        self.window = cfg.crop.window
        self.stride = cfg.crop.stride
        self.time_scale = float(cfg.flow.time_scale)
        self.n_flow_steps = int(cfg.flow.sample_steps)
        self.use_elapsed = cfg.model.use_elapsed_time_feature
        self.pr_cbrt = cfg.crop.pr_transform == "signed_cbrt"
        # MISCH-MASCH normaliser (set_normalizer)
        self.register_buffer("mm_mu", torch.zeros(C, MONTHS))
        self.register_buffer("mm_sd", torch.ones(C, MONTHS))
        self.register_buffer("gmt_mu", torch.zeros(()))
        self.register_buffer("gmt_sd", torch.ones(()))
        # our StandardScalers, for the API (set_api_scalers)
        for k, n in (("tas", self.n_tas), ("pr", self.n_pr)):
            self.register_buffer(f"{k}_mean", torch.zeros(n))
            self.register_buffer(f"{k}_std", torch.ones(n))
        self.register_buffer("u_mean", torch.zeros(()))
        self.register_buffer("u_std", torch.ones(()))

    # ---- API attributes (scales_dit / SSM+DiT) ------------------------------
    dit_residual = False
    multi_esm = False

    @property
    def context_len(self):
        """Context (months) of every window after the first: window - stride."""
        return self.window - self.stride

    @property
    def block_len(self):
        return self.stride

    @property
    def history_len(self):
        """Months of history worth passing: the last window can take up to
        window - 12 months of context."""
        return self.window - 12

    def n_blocks(self, n_fut):
        return max(1, math.ceil(n_fut / self.block_len))

    # ---- normalisation --------------------------------------------------------
    def set_normalizer(self, norm):
        if norm.start_month != 0:
            raise ValueError("trajectories must start in January (start_month 0)")
        self.mm_mu.copy_(torch.as_tensor(norm.mu, dtype=torch.float32))
        self.mm_sd.copy_(torch.as_tensor(norm.sd, dtype=torch.float32))
        self.gmt_mu.fill_(norm.gmt_mu)
        self.gmt_sd.fill_(norm.gmt_sd)

    def normalizer(self):
        return Normalizer(self.mm_mu.double().cpu().numpy(), self.mm_sd.double().cpu().numpy(),
                          float(self.gmt_mu), float(self.gmt_sd), self.n_tas, self.n_pr,
                          "signed_cbrt" if self.pr_cbrt else "none", 0)

    def set_api_scalers(self, tas_sc, pr_sc, u_sc):
        for k, sc in (("tas", tas_sc), ("pr", pr_sc)):
            getattr(self, f"{k}_mean").copy_(torch.as_tensor(np.asarray(sc.mean_).reshape(-1)))
            getattr(self, f"{k}_std").copy_(torch.as_tensor(np.asarray(sc.std_).reshape(-1)))
        self.set_u_scaler(u_sc)

    def set_u_scaler(self, u_sc):
        self.u_mean.fill_(float(np.asarray(u_sc.mean_).reshape(-1)[0]))
        self.u_std.fill_(float(np.asarray(u_sc.std_).reshape(-1)[0]))

    def to_mm(self, phys, st):
        """Raw field [B, T, C] (months st.. of the trajectory) -> MISCH-MASCH
        normalised [B, C, T]."""
        y = phys.float()
        if self.pr_cbrt:
            y = torch.cat([y[..., :self.n_tas], torch.sign(y[..., self.n_tas:])
                           * y[..., self.n_tas:].abs().pow(1.0 / 3.0)], dim=-1)
        m = _months(st, y.shape[1], y.device) % MONTHS
        return ((y - self.mm_mu.T[m]) / self.mm_sd.T[m]).transpose(1, 2)

    def from_mm(self, x, st):
        """MISCH-MASCH normalised [B, C, T] -> raw [B, T, C]."""
        x = x.transpose(1, 2).float()
        m = _months(st, x.shape[1], x.device) % MONTHS
        y = x * self.mm_sd.T[m] + self.mm_mu.T[m]
        if self.pr_cbrt:
            y = torch.cat([y[..., :self.n_tas], torch.sign(y[..., self.n_tas:])
                           * y[..., self.n_tas:].abs().pow(3.0)], dim=-1)
        return y

    def std_to_phys(self, tas, pr):
        return torch.cat([tas * self.tas_std + self.tas_mean, pr * self.pr_std + self.pr_mean], -1)

    def phys_to_std(self, y):
        R = self.n_tas
        return ((y[..., :R] - self.tas_mean) / self.tas_std,
                (y[..., R:] - self.pr_mean) / self.pr_std)

    # ---- flow matching ----------------------------------------------------------
    def _net(self, x, t, cond):
        return self.net(x, t * self.time_scale, *(cond.get(k) for k in self.COND_KEYS))

    def flow_loss(self, batch, generator=None):
        """Their masked loss with a velocity target (see module docstring)."""
        x0 = batch["x0"]
        B = x0.shape[0]
        t = torch.rand(B, device=x0.device, generator=generator)
        noise = torch.randn(x0.shape, device=x0.device, generator=generator, dtype=x0.dtype)
        tb = t.view(B, 1, 1)
        x_t = (1.0 - tb) * x0 + tb * noise
        keep = batch["ctx_mask"]
        x_t = torch.where(keep.unsqueeze(1).bool(), x0, x_t)
        v_pred = self._net(x_t, t, batch)
        w = (1.0 - keep).unsqueeze(1)
        se = (v_pred - (noise - x0)) ** 2 * w
        return se.sum() / w.expand_as(se).sum().clamp(min=1.0)

    forward = flow_loss

    @torch.no_grad()
    def sample_window(self, cond, shape, n_steps=None, generator=None):
        """Euler from noise (t = 1) to data (t = 0), context pinned."""
        n_steps = int(n_steps or self.n_flow_steps)
        dev = cond["ctx"].device
        x = torch.randn(shape, device=dev, generator=generator)
        keep = cond["ctx_mask"].unsqueeze(1).bool()
        ts = torch.linspace(1.0, 0.0, n_steps + 1, device=dev)
        for i in range(n_steps):
            x = torch.where(keep, cond["ctx"], x)
            v = self._net(x, ts[i].expand(shape[0]), cond)
            x = x - (ts[i] - ts[i + 1]) * v
        return torch.where(keep, cond["ctx"], x)

    @torch.no_grad()
    def generate(self, G, s0, hist=None, n_fut=0, true_fut=None, n_steps=None,
                 generator=None, esm_id=0):
        """
        Core sampler in MISCH-MASCH units. G [B, Y] normalised annual GMT from
        the trajectory start; hist [B, C, Lh] (Lh may be 0 / None); s0 [B]
        trajectory month of hist[..., 0] (without history: of the first
        forecast month); true_fut [B, C, n_fut]: teacher forcing (every
        window's context from the truth). Returns [B, C, n_fut].
        """
        B, dev = G.shape[0], G.device
        C, W, O = self.C, self.window, self.context_len
        s0 = torch.as_tensor(s0, device=dev).long().expand(B)
        Lh = 0 if hist is None else hist.shape[-1]
        total = Lh + n_fut
        need_y = int((s0.max() + total - 1) // MONTHS) + 1
        if G.shape[1] < need_y:
            raise ValueError(f"the GMT path covers {G.shape[1]} yr, the forecast needs {need_y}")
        buf = torch.zeros(B, C, total, device=dev)
        if Lh:
            buf[..., :Lh] = hist
        src = buf if true_fut is None else torch.cat([buf[..., :Lh], true_fut.to(dev)], -1)
        Gn = G.float().cpu().numpy()
        esm = torch.full((B,), int(esm_id), dtype=torch.long, device=dev)
        filled = Lh
        while filled < total:
            rem = total - filled
            if filled == 0:
                L, n_gen = 0, min(W, rem)
            else:
                n_gen = min(W - O, rem)
                # the last window takes more context to keep its length
                L = min(W - n_gen, filled, W - 12)
            Wn, w0 = L + n_gen, filled - L
            ctx = torch.zeros(B, C, Wn, device=dev)
            mask = torch.zeros(B, Wn, device=dev)
            if L:
                ctx[..., :L] = src[..., w0:filled]
                mask[:, :L] = 1.0
            start = s0 + w0
            end_year = (start + Wn) // MONTHS - 1
            st_np = start.detach().cpu().numpy()
            feats = np.stack([window_features(Gn[b], int(st_np[b]), Wn, int(end_year[b]), self.cfg.model)
                              for b in range(B)])
            cond = dict(ctx=ctx, ctx_mask=mask, gmt=G.float(), end_year=end_year,
                        gmt_feats=torch.from_numpy(feats).to(dev),
                        month_idx=_months(start, Wn, dev) % MONTHS, esm_id=esm,
                        win_start=start.to(dev), win_len=torch.full((B,), Wn, device=dev))
            x = self.sample_window(cond, (B, C, Wn), n_steps, generator)
            buf[..., filled:filled + n_gen] = x[..., L:]
            if true_fut is None:
                src = buf
            filled += n_gen
        return buf[..., Lh:]

    # ---- SSM+DiT-compatible API -------------------------------------------------
    def gsat_path(self, u_pre, u_ctx, u_fut, start_month=0):
        """Normalised monthly u -> annual GSAT in K [B, Y] from the trajectory
        start, and the trajectory month of u_ctx[:, 0] [B] (as scales_dit:
        left-padded to a January with the first value, right-padded to whole
        years). Give u_pre back to the trajectory start: the GMT encoder's
        year positions, the running and cumulative features and the elapsed
        time count from where the path begins."""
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
        return u.view(B, -1, MONTHS).mean(-1), torch.full((B,), pad + P, dtype=torch.long,
                                                          device=u.device)

    @torch.no_grad()
    def sample_blocks(self, tas_ctx, pr_ctx, u_ctx, u_fut, start_month=0, n_steps=None,
                      generator=None, tas_fut_true=None, pr_fut_true=None,
                      return_baseline=False, enc_months=None, u_pre=None, esm_id=0):
        """
        Same call and return as `ScalesDiT.sample_blocks`: inputs normalised
        with the run's scalers, u monthly and aligned with the field, u_pre
        the GSAT before u_ctx back to the trajectory start, start_month the
        calendar month of tas_ctx[:, 0]. The last `history_len` months of the
        history are used (a 0-month history starts unconditionally, as their
        first window). Returns (tas, pr) [B, len(u_fut), y_dim], normalised;
        with return_baseline also (None, None): there is no baseline.
        `enc_months` is ignored. `esm_id`: index into data.esms.
        """
        g, st = self.gsat_path(u_pre, u_ctx, u_fut, start_month)
        G = (g - self.gmt_mu) / self.gmt_sd
        L = tas_ctx.shape[1]
        Lu = min(L, self.history_len)
        s0 = st + (L - Lu)
        hist = self.to_mm(self.std_to_phys(tas_ctx[:, L - Lu:], pr_ctx[:, L - Lu:]), s0) if Lu else None
        H = u_fut.shape[1]
        true = None
        if tas_fut_true is not None:
            true = self.to_mm(self.std_to_phys(tas_fut_true[:, :H], pr_fut_true[:, :H]), s0 + Lu)
        out = self.generate(G, s0, hist, H, true, n_steps, generator, esm_id)
        tas, pr = self.phys_to_std(self.from_mm(out, s0 + Lu))
        return (tas, pr, None, None) if return_baseline else (tas, pr)

    def ssm_mean(self, *args, **kwargs):
        """No forced-response output: (None, None)."""
        return None, None


# ─────────────────────────────────────────────────────────────────────────────
def build_model(cfg, n_tas, n_pr):
    return ScalesOriginalDiT(cfg, n_tas, n_pr)


CHECKPOINTS = {None: "best.pt", "best": "best.pt", "model_out": "best.pt",
               "latest": "last.pt", "last": "last.pt"}


def load_scales_original_dit(run_dir, device="cpu", checkpoint=None, ema=True):
    """(model, tas_scaler, pr_scaler, u_scaler, regions, cfg) from a run.
    checkpoint: None / "best" -> best.pt (their inference default), "last" /
    "latest" -> last.pt, or a path."""
    from proto_scales.scales_original_dit.config import Config
    from proto_scales.ssm_model.scales_ssm import StandardScaler

    if device in ("gpu", "cuda"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    path = checkpoint if (isinstance(checkpoint, str) and os.path.sep in checkpoint) else \
        os.path.join(run_dir, CHECKPOINTS.get(checkpoint, str(checkpoint)))
    if not os.path.exists(path) and checkpoint is None:
        path = os.path.join(run_dir, "last.pt")              # no validation set: no best.pt
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ck["config"])
    with open(os.path.join(run_dir, "regions.txt")) as f:
        regions = f.read().split()
    nt = ck["normalizer"]
    model = build_model(cfg, nt["n_tas"], nt["n_pr"])
    sd = ck["ema"] if (ema and ck.get("ema") is not None) else ck["model"]
    model.load_state_dict(sd)
    model.to(device).eval()
    scs = [StandardScaler.from_file(os.path.join(run_dir, f))
           for f in ("y_scaler.out", "pr_scaler.out", "u_scaler.out")]
    print(f"[load] {path} (step {ck.get('step')}, {'EMA' if sd is ck.get('ema') else 'raw'} "
          f"weights{', val ' + format(ck['extra']['val_loss'], '.4f') if ck.get('extra', {}).get('val_loss') is not None else ''})")
    return (model, *scs, regions, cfg)


def load_scales_original_dit_annual(run_dir, y_dim=None, u_dim=1, device="gpu", ema=True,
                                    checkpoint=None, u_scaler=None, **_):
    """Same signature and return as `load_scales_dit_annual`: (model,
    tas_scaler, pr_scaler, u_scaler), model in eval mode. checkpoint None ->
    best.pt; "latest"/"last" -> last.pt."""
    from proto_scales.ssm_model.scales_ssm import StandardScaler
    model, tas_sc, pr_sc, u_sc, regions, _ = load_scales_original_dit(run_dir, device,
                                                                     checkpoint, ema)
    if y_dim is not None and int(y_dim) != len(regions):
        raise ValueError(f"y_dim {y_dim} != {len(regions)} regions of the run")
    if int(u_dim) != 1:
        raise ValueError("scales_original_dit reads one forcing (GMT): u_dim must be 1")
    if u_scaler is not None:
        u_sc = StandardScaler.from_file(u_scaler) if isinstance(u_scaler, str) else u_scaler
        model.set_u_scaler(u_sc)
    return model, tas_sc, pr_sc, u_sc
