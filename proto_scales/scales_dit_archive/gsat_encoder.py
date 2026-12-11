"""
GSAT encoder: the causal Transformer of the comparative study
(ssm_dit_model/gsat_history_nn.py, kind "transformer"), as a torch module that
maps the annual GSAT path from the trajectory start to

    base [B, Y, P, 2R]  the forced response of normalised tas and pr (the
                     DiT's baseline): per calendar month (P = 12, `monthly`)
                     or per year (P = 1), and
    h    [B, Y, H]   the Transformer state (optional DiT conditioning).

Same architecture: per-year summary features of the path (g, 10-yr mean, 10-
and 50-yr trends, running maximum, overshoot depth; optionally the clock
features t, cum, mean), standardised with training statistics, a linear input
layer, a pre-norm Transformer encoder with a causal mask and NO positional
encoding, and a linear head on [state, features]. Several seeds form an
ensemble; the baseline is their mean.

Several ESMs (`cnp.z_dim` > 0): every seed has its own CNP encoder
q(z_cnp | context set) = N(mu, sigma^2) (`CNPContextEncoder`, as in
multi_esm_model) and reads z_cnp twice: added to every year's input
embedding (the response dynamics may differ), and as FiLM on the Transformer
state before the head, h -> h (1 + gamma(z)) + beta(z) (the forced pattern
per degree, where ESMs differ most; the product with the GSAT features is
what a per-ESM pattern scaling needs). A context point is one month: the
normalised tas and pr of all regions, the GSAT of its year (standardised with
the g feature's statistics) and sin/cos of the calendar month.

QK normalisation (`encoder.qk_norm`): the Transformer is then our own causal
pre-norm stack (`CausalTransformer`: LayerNorm on q and k per head, GELU
feed-forward, no final LayerNorm, as the study's) instead of `nn.TransformerEncoder`; without
it, the study's architecture (and old encoder.pt files) unchanged.

`ClimateEncoder`: a second, small causal Transformer over the same kind of
features, trained end to end by the DiT's flow loss (stage 2) rather than on
the forced mean. Its states, pooled over a DiT window, condition every DiT
block through adaLN (see model.py).

Pre-training (`pretrain`) follows `NNResponse.fit`: MSE over all outputs,
members drawn with equal total weight per scenario, AdamW, cosine decay,
gradient clipping 1, early stopping on the held-out members. Differences from
the study: it fits tas AND pr, in normalised units (the study: tas in K), and with `monthly` the targets are the 12 monthly
values of each year (the forced change of the seasonal cycle), not annual
means.
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from proto_scales.ssm_dit_model.dit import Attention

CLOCK_FEATS = ("t", "cum", "mean")
N_BASE_FEATS = 6


def _trail(g, w, kern):
    """out[:, t] = sum_j kern[j] g[:, t - w + 1 + j], left-padded with g[:, 0]."""
    gp = torch.cat([g[:, :1].expand(-1, w - 1), g], dim=1)
    return gp.unfold(1, w, 1) @ kern


def summary_features(g, clock=()):
    """[B, Y] annual GSAT (K) -> [B, Y, F]; torch version of
    `gsat_history_nn.summary_features` (same columns, same order)."""
    def trend(w):
        x = torch.arange(w, dtype=g.dtype, device=g.device) - (w - 1) / 2.0
        return _trail(g, w, x / (x ** 2).sum()) * 10.0
    gmax = torch.cummax(g, dim=1).values
    cols = [g, _trail(g, 10, torch.full((10,), 0.1, dtype=g.dtype, device=g.device)),
            trend(10), trend(50), gmax, gmax - g]
    if clock:
        t = torch.arange(g.shape[1], dtype=g.dtype, device=g.device).expand_as(g)
        cum = torch.cumsum(g, dim=1)
        feats = {"t": t / 100.0, "cum": cum / 100.0, "mean": cum / (t + 1.0)}
        cols += [feats[n] for n in clock]
    return torch.stack(cols, dim=-1)


def cnp_kl(mu, sigma):
    """KL(N(mu, sigma^2) || N(0, I)) summed over the last dim."""
    return (0.5 * (mu ** 2 + sigma ** 2 - 1.0) - torch.log(sigma)).sum(-1)


class CNPContextEncoder(nn.Module):
    """Context set [B, L, point_dim] -> (mu, sigma) [B, z_dim]: a shared MLP
    per point, mean over points, a head; sigma >= sigma_min
    (`multi_esm_model.multi_esm_elbo_dit.CNPContextEncoder`)."""

    def __init__(self, point_dim, z_dim=4, r_dim=128, hidden=256, sigma_min=0.1):
        super().__init__()
        self.sigma_min = float(sigma_min)
        self.point_mlp = nn.Sequential(
            nn.Linear(point_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, r_dim))
        self.head = nn.Sequential(nn.Linear(r_dim, hidden), nn.SiLU(),
                                  nn.Linear(hidden, 2 * z_dim))

    def forward(self, points):
        r = self.point_mlp(points).mean(dim=1)
        mu, s = self.head(r).chunk(2, dim=-1)
        return mu, self.sigma_min + (1.0 - self.sigma_min) * F.softplus(s)


class CausalBlock(nn.Module):
    """Pre-norm Transformer layer with a causal mask and QK normalisation."""

    def __init__(self, hidden, heads, ff_mult=2, dropout=0.0, qk_norm=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.attn = Attention(hidden, heads, dropout, qk_norm=qk_norm, causal=True)
        self.norm2 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, ff_mult * hidden), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(ff_mult * hidden, hidden))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        return x + self.drop(self.ff(self.norm2(x)))


class CausalTransformer(nn.Module):
    """[B, Y, H] -> [B, Y, H]: `layers` CausalBlocks. No positional encoding
    (as the study's encoder): with a causal mask the position is implicit,
    and the response should not depend on the calendar. No final LayerNorm:
    it removes the amplitude of each year's state, which the baseline head
    needs (a synthetic two-ESM fit reached half the amplitude with it)."""

    def __init__(self, hidden, layers=2, heads=4, ff_mult=2, dropout=0.0, qk_norm=True):
        super().__init__()
        self.blocks = nn.ModuleList([CausalBlock(hidden, heads, ff_mult, dropout, qk_norm)
                                     for _ in range(layers)])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


class GSATTransformer(nn.Module):
    """One seed: `SeqNet(kind="transformer")` returning (output, state);
    with `z_dim` > 0 also its CNP encoder and the z_cnp input / FiLM layers."""

    def __init__(self, n_feat, n_out, hidden=64, layers=2, heads=4, ff_mult=2, dropout=0.0,
                 z_dim=0, point_dim=0, cnp_r_dim=128, cnp_hidden=256, sigma_min=0.1,
                 qk_norm=False):
        super().__init__()
        self.inp = nn.Linear(n_feat, hidden)
        self.qk_norm = bool(qk_norm)
        if self.qk_norm:
            self.enc = CausalTransformer(hidden, layers, heads, ff_mult, dropout, qk_norm=True)
        else:
            layer = nn.TransformerEncoderLayer(hidden, heads, ff_mult * hidden, dropout=dropout,
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(hidden + n_feat, n_out)
        self.z_dim = int(z_dim)
        if self.z_dim:
            self.cnp = CNPContextEncoder(point_dim, z_dim, cnp_r_dim, cnp_hidden, sigma_min)
            self.z_in = nn.Linear(z_dim, hidden)
            self.z_film = nn.Linear(z_dim, 2 * hidden)

    def forward(self, x, z=None):
        Y = x.shape[1]
        e = self.inp(x)
        if self.z_dim:
            if z is None:
                raise ValueError("this encoder needs z_cnp (a multi-ESM run)")
            e = e + self.z_in(z)[:, None]
        if self.qk_norm:
            h = self.enc(e)
        else:
            mask = torch.triu(torch.full((Y, Y), float("-inf"), device=x.device), 1)
            h = self.enc(e, mask=mask)
        if self.z_dim:
            gamma, beta = self.z_film(z)[:, None].chunk(2, dim=-1)
            h = h * (1.0 + gamma) + beta
        return self.head(torch.cat([h, x], dim=-1)), h


class GSATEncoder(nn.Module):
    """Ensemble of `GSATTransformer`s over standardised summary features.
    `n_channels` outputs per year, or per calendar month with `monthly`."""

    def __init__(self, n_channels, hidden=64, layers=2, heads=4, ff_mult=2, dropout=0.0,
                 clock=(), seeds=3, monthly=False, z_dim=0, cnp_r_dim=128, cnp_hidden=256,
                 sigma_min=0.1, qk_norm=False):
        super().__init__()
        bad = set(clock) - set(CLOCK_FEATS)
        if bad:
            raise ValueError(f"unknown clock features {bad}; choose from {CLOCK_FEATS}")
        self.clock = tuple(clock)
        self.n_feat = N_BASE_FEATS + len(self.clock)
        self.n_channels = n_channels
        self.periods = 12 if monthly else 1
        n_out = self.n_out = n_channels * self.periods
        self.h_dim = hidden * seeds
        self.z_dim = int(z_dim)
        self.point_dim = n_channels + 3 if self.z_dim else 0     # field, g, sin/cos month
        self.esm_dim = self.z_dim * seeds                        # all seeds' mu (DiT adaLN)
        self.net_kw = dict(hidden=hidden, layers=layers, heads=heads, ff_mult=ff_mult,
                           dropout=dropout, z_dim=self.z_dim, point_dim=self.point_dim,
                           cnp_r_dim=cnp_r_dim, cnp_hidden=cnp_hidden, sigma_min=sigma_min,
                           qk_norm=qk_norm)
        self.nets = nn.ModuleList([self.new_net() for _ in range(seeds)])
        self.register_buffer("feat_mu", torch.zeros(self.n_feat))
        self.register_buffer("feat_sd", torch.ones(self.n_feat))

    def new_net(self):
        return GSATTransformer(self.n_feat, self.n_out, **self.net_kw)

    @classmethod
    def from_config(cls, ec, n_channels, cc=None):
        """cc: the CNPConfig (None or z_dim 0: a single-ESM encoder)."""
        kw = {} if cc is None else dict(z_dim=cc.z_dim, cnp_r_dim=cc.r_dim,
                                        cnp_hidden=cc.hidden, sigma_min=cc.sigma_min)
        return cls(n_channels, ec.hidden, ec.layers, ec.heads, ec.ff_mult, ec.dropout,
                   tuple(ec.clock), ec.seeds, ec.monthly, qk_norm=ec.qk_norm, **kw)

    def features(self, g):
        x = summary_features(g.to(self.feat_mu.dtype), self.clock)
        return (x - self.feat_mu) / self.feat_sd

    def set_feature_stats(self, g_list):
        """Standardisation from the training trajectories (list of [Y] arrays)."""
        with torch.no_grad():
            x = torch.cat([summary_features(torch.as_tensor(g, dtype=torch.float32)[None],
                                            self.clock)[0] for g in g_list])
            self.feat_mu.copy_(x.mean(0))
            self.feat_sd.copy_(x.std(0) + 1e-6)

    def context_points(self, field, g, st):
        """Context set -> CNP points [B, L, n_channels + 3]: field [B, L, C]
        (normalised), g [B, Y] annual GSAT (K) of its trajectory from the
        start, st [B] its first month since the trajectory start."""
        B, L, _ = field.shape
        m = st.view(-1, 1).to(field.device) + torch.arange(L, device=field.device)
        yi = (m // 12).clamp(max=g.shape[1] - 1)
        gm = torch.gather(g.to(field.dtype), 1, yi)
        gm = (gm - self.feat_mu[0]) / self.feat_sd[0]
        ang = (2.0 * math.pi / 12.0) * (m % 12).to(field.dtype)
        return torch.cat([field, gm[..., None], torch.sin(ang)[..., None],
                          torch.cos(ang)[..., None]], dim=-1)

    def posterior(self, field, g, st):
        """q(z_cnp) of every seed from one context set: (mu, sigma)
        [B, seeds, z_dim]."""
        pts = self.context_points(field, g, st)
        mus, sds = zip(*(net.cnp(pts) for net in self.nets))
        return torch.stack(mus, 1), torch.stack(sds, 1)

    def forward(self, g, z=None):
        """g [B, Y] annual GSAT in K from the trajectory start, z [B, seeds,
        z_dim] (multi-ESM only) -> (base [B, Y, periods, n_channels] mean over
        seeds, h [B, Y, h_dim] states of all seeds)."""
        x = self.features(g)
        outs, hs = zip(*(net(x, None if z is None else z[:, i])
                         for i, net in enumerate(self.nets)))
        base = torch.stack(outs).mean(0)
        return base.view(*base.shape[:2], self.periods, self.n_channels), torch.cat(hs, dim=-1)


class ClimateEncoder(nn.Module):
    """
    End-to-end GSAT representation for the DiT's global adaLN conditioning:
    annual GSAT path g [B, Y] (K, from the trajectory start) -> per-year
    state [B, Y, hidden] of a small causal Transformer with QK-norm over the
    standardised summary features (`summary_features`, its own `clock`).
    Unlike the baseline encoder it has no target of its own: the DiT's flow
    loss trains it, so it can carry whatever of the GSAT history the
    generated field needs beyond the forced mean (changes of variability,
    of the seasonal cycle, of the spatial covariance; corrections of the
    baseline where it is biased). `set_feature_stats` from the training paths
    before training.
    """

    def __init__(self, hidden=32, layers=2, heads=2, ff_mult=2, dropout=0.0, clock=(),
                 qk_norm=True):
        super().__init__()
        bad = set(clock) - set(CLOCK_FEATS)
        if bad:
            raise ValueError(f"unknown clock features {bad}; choose from {CLOCK_FEATS}")
        self.clock = tuple(clock)
        self.n_feat = N_BASE_FEATS + len(self.clock)
        self.out_dim = hidden
        self.inp = nn.Linear(self.n_feat, hidden)
        self.enc = CausalTransformer(hidden, layers, heads, ff_mult, dropout, qk_norm)
        self.register_buffer("feat_mu", torch.zeros(self.n_feat))
        self.register_buffer("feat_sd", torch.ones(self.n_feat))

    @classmethod
    def from_config(cls, cc):
        return cls(cc.hidden, cc.layers, cc.heads, cc.ff_mult, cc.dropout, tuple(cc.clock),
                   cc.qk_norm)

    set_feature_stats = GSATEncoder.set_feature_stats
    features = GSATEncoder.features

    def forward(self, g):
        return self.enc(self.inp(self.features(g)))


def _pad(arrs, fill=0.0):
    Y = max(len(a) for a in arrs)
    out = np.full((len(arrs), Y) + arrs[0].shape[1:], fill, dtype=np.float32)
    for i, a in enumerate(arrs):
        out[i, :len(a)] = a
    return torch.from_numpy(out)


def pretrain(ec, train, val, n_channels, device="cpu", verbose=True, cc=None, sampler=None):
    """
    Stage 1. `train`, `val`: lists of dicts with g [Y] (K), field [12 Y,
    n_channels] (normalised), scenario (and esm). Fits each seed on the
    annual means of the field, or with `ec.monthly` on its 12 monthly values
    per year; early stopping on `val`. Multi-ESM (`cc.z_dim` > 0, with a
    `CNPContextSampler` over the training items): each step draws a context
    set per member from another trajectory of its ESM, z_cnp ~ q(z | context)
    (reparameterised), loss MSE + cc.kl_weight * KL; validation with fixed
    contexts and z = mu. Returns a GSATEncoder in eval mode.
    """
    from proto_scales.scales_dit_archive.data import annual, scenario_weights

    enc = GSATEncoder.from_config(ec, n_channels, cc)
    use_z = enc.z_dim > 0
    if use_z and sampler is None:
        raise ValueError("a multi-ESM encoder needs a CNPContextSampler")
    n_out = enc.n_out

    def target(f):
        if enc.periods == 1:
            return annual(f)
        Y = f.shape[0] // 12
        return f[:12 * Y].reshape(Y, 12 * f.shape[1])
    enc.set_feature_stats([t["g"] for t in train])
    enc.to(device)

    def tensors(items):
        G = _pad([t["g"] for t in items]).to(device)
        T = _pad([target(t["field"]) for t in items]).to(device)
        M = _pad([np.ones(len(t["g"])) for t in items]).to(device)
        return G, T, M

    Gt, Tt, Mt = tensors(train)
    Gv, Tv, Mv = tensors(val) if val else (None, None, None)
    # validation contexts: drawn once (fixed), from the training pool
    Cv = tuple(x.to(device) for x in sampler.batch(val, fixed_seed=12345)) if use_z and val else None
    with torch.no_grad():
        Xt = enc.features(Gt)
        Xv = enc.features(Gv) if val else None
    p = torch.as_tensor(scenario_weights(train), dtype=torch.double)
    if verbose:
        print(f"[encoder] {len(set(t['scenario'] for t in train))} scenarios, {len(train)} "
              f"train / {len(val)} held-out members, {enc.n_feat} features "
              f"(clock {list(enc.clock) or 'none'}) -> {n_channels} channels x "
              f"{'12 months' if enc.periods == 12 else '1 annual mean'}, padded to "
              f"{Gt.shape[1]} yr; {ec.seeds} seeds x {ec.steps} steps, batch {ec.batch}, "
              f"lr {ec.lr}", flush=True)

    def latent(net, ctx, sample):
        if not use_z:
            return None, None
        mu, sd = net.cnp(enc.context_points(*ctx))
        return (mu + sd * torch.randn_like(sd) if sample else mu), cnp_kl(mu, sd).mean()

    def loss_fn(net, X, T, M, ctx=None, sample=False):
        z, kl = latent(net, ctx, sample)
        r2 = ((net(X, z)[0] - T) ** 2).mean(-1)
        mse = (r2 * M).sum() / M.sum()
        return mse, kl

    items_t = list(train)
    for seed in range(len(enc.nets)):
        t0 = time.time()
        torch.manual_seed(seed)               # fresh default init per seed, as in the study
        gen = torch.Generator().manual_seed(seed)
        net = enc.new_net().to(device)
        enc.nets[seed] = net
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=ec.lr, weight_decay=ec.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ec.steps)
        best, best_state, run, v = float("inf"), None, [], float("nan")
        for step in range(1, ec.steps + 1):
            idx = torch.multinomial(p, ec.batch, replacement=True, generator=gen)
            ctx = (tuple(x.to(device) for x in sampler.batch([items_t[i] for i in idx.tolist()]))
                   if use_z else None)
            idx = idx.to(device)
            mse, kl = loss_fn(net, Xt[idx], Tt[idx], Mt[idx], ctx, sample=True)
            loss = mse if kl is None else mse + cc.kl_weight * kl
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), ec.grad_clip)
            opt.step()
            sched.step()
            run.append(mse.item())
            if val and (step % ec.val_every == 0 or step == ec.steps):
                net.eval()
                with torch.no_grad():
                    v = float(loss_fn(net, Xv, Tv, Mv, Cv)[0])
                net.train()
                if v < best:
                    best = v
                    best_state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            if verbose and ec.log_every and (step % ec.log_every == 0 or step == 1):
                print(f"[encoder] seed {seed + 1}/{ec.seeds} step {step}/{ec.steps}: train "
                      f"RMSE {np.sqrt(np.mean(run)):.3f}, held-out "
                      f"{'-' if np.isnan(v) else f'{np.sqrt(v):.3f}'} (normalised units)",
                      flush=True)
                run = []
        if best_state is not None:
            net.load_state_dict(best_state)
        if verbose:
            print(f"[encoder] seed {seed + 1}/{ec.seeds}: best held-out RMSE "
                  f"{np.sqrt(best) if best_state is not None else float('nan'):.3f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    enc.eval()
    if val and verbose:
        with torch.no_grad():
            z = enc.posterior(*Cv)[0] if use_z else None
            r2 = ((enc(Gv, z)[0].flatten(2) - Tv) ** 2).mean(-1)
            print(f"[encoder] ensemble held-out RMSE "
                  f"{float(((r2 * Mv).sum() / Mv.sum()).sqrt()):.3f} (normalised units)")
    return enc


@torch.no_grad()
def z_separation(enc, items, sampler, n_ctx=8, device="cpu"):
    """How well z_cnp tells ESMs apart: mu of `n_ctx` context sets per ESM
    (other trajectories of it), per seed: the ratio of the between-ESM std of
    the ESM means to the within-ESM std (> 1: the ESMs are separated).
    Returns {seed: ratio} and the ESM means [n_esm, seeds, z_dim]."""
    esms = sorted({t["esm"] for t in items})
    rng = np.random.default_rng(0)
    mus = []
    for e in esms:
        pick = [t for t in items if t["esm"] == e]
        sel = [pick[int(i)] for i in rng.integers(0, len(pick), n_ctx)]
        ctx = tuple(x.to(device) for x in sampler.batch(sel, fixed_seed=int(rng.integers(1 << 30))))
        mus.append(enc.posterior(*ctx)[0])                      # [n_ctx, S, z]
    mu = torch.stack(mus)                                        # [E, n_ctx, S, z]
    means = mu.mean(1)
    between = means.std(0).norm(dim=-1)                          # [S]
    within = mu.std(1).mean(0).norm(dim=-1)
    return {i: float(between[i] / within[i].clamp(min=1e-8)) for i in range(mu.shape[2])}, means
