"""
scales_dit: outpainting DiT for monthly regional tas/pr, conditioned on a
causal GSAT Transformer instead of an SSM.

    GSAT path (annual, K, from the trajectory start)
        -> GSATEncoder (pre-trained, frozen by default)
        -> base_y: annual forced response of normalised tas, pr  [B, Y, 2R]
    month m of a window starting at trajectory month st reads year (st + m) // 12

    DiT target (residual=True): x = field - base, the internal variability
    conditioning per month: c = MLP([P_b base, (P_h h), P_f mem(x_ctx), month])
    sampling: block by block (`context_len` months of context, `block_len`
    generated), each block's context the previous output; base added back.

What is the same as `ssm_dit_model.annual_elbo_dit` with `--dit_residual
--cond_no_u`: the DiT backbone (`DiT1D`, adaLN-Zero, one token per month,
dropout), linear flow matching with the context held clean, the field memory
(EMAs of completed years of the context), the month embedding, the
context-offset augmentation, block-wise sampling. What replaces the SSM: the
baseline comes from the GSAT Transformer, there is no z and no encoder of the
field history: the forecast starts from the field context alone.

Why no GSAT summaries in the conditioning by default (`cond: [baseline]`): with
GSAT in the conditioning the SSM+DiT took a shortcut from the instantaneous
GSAT that did not transfer to held-out scenarios (SOO in SSP126). The encoder
state can be added with `cond: [baseline, hidden]`.
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from proto_scales.scales_dit.gsat_encoder import GSATEncoder
from proto_scales.ssm_dit_model.dit import DiT1D
from proto_scales.ssm_dit_model.memory_kernel import MultiTimescaleMemory

MONTHS = 12
TIME_EMBED_SCALE = 1000.0       # flow time t in [0, 1] -> the DiT's timestep embedder
COND_OPTIONS = ("baseline", "hidden")


def monthly(x_ann, st, T):
    """Annual [B, Y, C] -> monthly [B, T, C] for months st .. st+T-1 of the
    trajectory (st: [B] long). Years past the end reuse the last one."""
    yi = (st.view(-1, 1) + torch.arange(T, device=x_ann.device)) // MONTHS
    yi = yi.clamp(max=x_ann.shape[1] - 1)
    return torch.gather(x_ann, 1, yi.unsqueeze(-1).expand(-1, -1, x_ann.shape[-1]))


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
        self.mem_proj = nn.Linear(C * self.mem.n_tau, dc.field_memory_rank)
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
        (the context as the DiT sees it), start_month [B] long."""
        B, n_ctx = x_ctx.shape[:2]
        m = self.mem(x_ctx)                                      # completed years only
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
        self.residual = dc.residual
        self.n_flow_steps = dc.n_flow_steps
        self.ctx_offset_std = dc.ctx_offset_std
        self.freeze_encoder = ec.freeze
        self.finetune_weight = ec.finetune_weight
        self.encoder = encoder
        if self.freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self.cond = Conditioning(dc, y_dim, encoder.h_dim)
        self.dit = DiT1D(self.C, dc.cond_dim, dc.context_len + dc.block_len, hidden=dc.hidden,
                         depth=dc.depth, heads=dc.heads, mlp_ratio=dc.mlp_ratio,
                         dropout=dc.dropout)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    # ------------------------------------------------------------------
    def encode(self, g, st, T):
        """Monthly baseline [B, T, C] and encoder state (or None)."""
        ctx = torch.no_grad() if self.freeze_encoder else torch.enable_grad()
        with ctx:
            base_y, h_y = self.encoder(g)
        base = monthly(base_y, st, T)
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

    def _mask(self, B, n_total, device):
        mask = torch.zeros(B, n_total, 1, device=device)
        mask[:, :self.context_len] = 1.0
        return mask

    # ------------------------------------------------------------------
    def forward(self, *args, **kwargs):
        return self.loss(*args, **kwargs)

    def flow_loss(self, x_win, base_win, h_win, start_month, t=None):
        B, n_total, _ = x_win.shape
        n_ctx = self.context_len
        if self.training and self.ctx_offset_std > 0:
            # constant offset per sample and channel on the context only: the
            # level of the context stops being a reliable predictor, so a
            # free-running DiT does not carry its own offsets forward
            s = torch.rand(B, 1, 1, device=x_win.device) * self.ctx_offset_std
            shift = s * torch.randn(B, 1, self.C, device=x_win.device)
            x_win = torch.cat([x_win[:, :n_ctx] + shift, x_win[:, n_ctx:]], dim=1)
        cond = self.cond(base_win, h_win, x_win[:, :n_ctx], n_total, start_month)
        mask = self._mask(B, n_total, x_win.device)
        if t is None:
            t = torch.rand(B, device=x_win.device)
        x1 = torch.randn_like(x_win)
        tb = t.view(B, 1, 1)
        x_in = mask * x_win + (1.0 - mask) * ((1.0 - tb) * x_win + tb * x1)
        pred = self.dit(x_in, t * TIME_EMBED_SCALE, cond, mask)
        gen = 1.0 - mask
        return (((pred - (x1 - x_win)) ** 2) * gen).sum() / (gen.sum() * self.C)

    def loss(self, field, g, st, block_idx=(0,), t=None, return_parts=False):
        B, W, _ = field.shape
        n_fut = W - self.context_len
        base, h = self.encode(g, st, W)
        x = field - base if self.residual else field
        terms, parts = [], {}
        for b in block_idx:
            w0, bs, nb = self.block_bounds(int(b), n_fut)
            win = slice(w0, bs + nb)
            d = self.flow_loss(x[:, win], base[:, win], None if h is None else h[:, win],
                               (st + w0) % MONTHS, t)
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
    def _sample_window(self, cond, x_ctx, n_block, n_steps, generator):
        B, n_ctx, _ = x_ctx.shape
        n_total = n_ctx + n_block
        mask = self._mask(B, n_total, x_ctx.device)
        obs = F.pad(x_ctx, (0, 0, 0, n_block))
        x = torch.randn(B, n_total, self.C, device=x_ctx.device, generator=generator)
        x = mask * obs + (1.0 - mask) * x
        ts = torch.linspace(1.0, 0.0, n_steps + 1, device=x_ctx.device)
        for i in range(n_steps):
            v = self.dit(x, ts[i].repeat(B) * TIME_EMBED_SCALE, cond, mask)
            x = x - (ts[i] - ts[i + 1]) * v
            x = mask * obs + (1.0 - mask) * x
        return x[:, n_ctx:]

    @torch.no_grad()
    def sample(self, field_ctx, g, ctx_start, n_fut, n_steps=None, generator=None,
               return_baseline=False):
        """
        field_ctx [B, L, 2R] normalised, L >= context_len: the months before the
        forecast start (only the last context_len are used); ctx_start [B] or
        int: trajectory month of field_ctx[:, 0]; g [B, Y] annual GSAT (K) from
        the trajectory start through the end of the forecast; n_fut months.
        Returns the generated field [B, n_fut, 2R] (normalised), plus the
        monthly baseline over the forecast with `return_baseline`.
        """
        B, L, _ = field_ctx.shape
        dev = field_ctx.device
        if L < self.context_len:
            raise ValueError(f"need >= {self.context_len} months of context, got {L}")
        st = torch.as_tensor(ctx_start, device=dev).long().expand(B) + (L - self.context_len)
        need_y = int((st.max() + self.context_len + n_fut - 1) // MONTHS) + 1
        if g.shape[1] < need_y:
            raise ValueError(f"g covers {g.shape[1]} yr, the forecast needs {need_y}")
        n_steps = self.n_flow_steps if n_steps is None else int(n_steps)
        T = self.context_len + n_fut
        base, h = self.encode(g, st, T)
        ctx = field_ctx[:, -self.context_len:]
        hist = ctx - base[:, :self.context_len] if self.residual else ctx
        done = 0
        while done < n_fut:
            w0, bs, nb = self.block_bounds(done // self.block_len, n_fut)
            win = slice(w0, bs + nb)
            cond = self.cond(base[:, win], None if h is None else h[:, win],
                             hist[:, w0:bs], self.context_len + nb, (st + w0) % MONTHS)
            hist = torch.cat([hist, self._sample_window(cond, hist[:, w0:bs], nb, n_steps,
                                                        generator)], dim=1)
            done += nb
        fut = hist[:, self.context_len:]
        if self.residual:
            fut = fut + base[:, self.context_len:]
        return (fut, base[:, self.context_len:]) if return_baseline else fut

    @torch.no_grad()
    def forced(self, g):
        """Annual forced response [B, Y, 2R] (normalised) of GSAT paths g [B, Y]."""
        return self.encoder(g)[0]


# ─────────────────────────────────────────────────────────────────────────────
def build_model(cfg, y_dim, encoder=None):
    if encoder is None:
        encoder = GSATEncoder.from_config(cfg.encoder, 2 * y_dim)
    return ScalesDiT(cfg, encoder, y_dim)


def load_scales_dit(run_dir, device="cpu", checkpoint=None, ema=True):
    """(model, tas_scaler, pr_scaler, regions, cfg) from a training run.
    checkpoint: None -> model_out (best EMA); else an epoch number."""
    from proto_scales.scales_dit.config import load_run_config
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
    model.load_state_dict(sd)
    model.to(device).eval()
    tas_sc = StandardScaler.from_file(os.path.join(run_dir, "y_scaler.out"))
    pr_sc = StandardScaler.from_file(os.path.join(run_dir, "pr_scaler.out"))
    return model, tas_sc, pr_sc, regions, cfg
