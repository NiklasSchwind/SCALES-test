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

Pre-training (`pretrain`) follows `NNResponse.fit`: MSE over all outputs,
members drawn with equal total weight per scenario, AdamW, cosine decay,
gradient clipping 1, early stopping on the held-out members. Differences from
the study: it fits tas AND pr, in normalised units (the study: tas in K), and with `monthly` the targets are the 12 monthly
values of each year (the forced change of the seasonal cycle), not annual
means.
"""

import time

import numpy as np
import torch
import torch.nn as nn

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


class GSATTransformer(nn.Module):
    """One seed: `SeqNet(kind="transformer")` returning (output, state)."""

    def __init__(self, n_feat, n_out, hidden=64, layers=2, heads=4, ff_mult=2, dropout=0.0):
        super().__init__()
        self.inp = nn.Linear(n_feat, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, ff_mult * hidden, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(hidden + n_feat, n_out)

    def forward(self, x):
        Y = x.shape[1]
        mask = torch.triu(torch.full((Y, Y), float("-inf"), device=x.device), 1)
        h = self.enc(self.inp(x), mask=mask)
        return self.head(torch.cat([h, x], dim=-1)), h


class GSATEncoder(nn.Module):
    """Ensemble of `GSATTransformer`s over standardised summary features.
    `n_channels` outputs per year, or per calendar month with `monthly`."""

    def __init__(self, n_channels, hidden=64, layers=2, heads=4, ff_mult=2, dropout=0.0,
                 clock=(), seeds=3, monthly=False):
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
        self.nets = nn.ModuleList([
            GSATTransformer(self.n_feat, n_out, hidden, layers, heads, ff_mult, dropout)
            for _ in range(seeds)])
        self.register_buffer("feat_mu", torch.zeros(self.n_feat))
        self.register_buffer("feat_sd", torch.ones(self.n_feat))

    @classmethod
    def from_config(cls, ec, n_channels):
        return cls(n_channels, ec.hidden, ec.layers, ec.heads, ec.ff_mult, ec.dropout,
                   tuple(ec.clock), ec.seeds, ec.monthly)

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

    def forward(self, g):
        """g [B, Y] annual GSAT in K from the trajectory start -> (base
        [B, Y, periods, n_channels] mean over seeds, h [B, Y, h_dim] states of
        all seeds)."""
        x = self.features(g)
        outs, hs = zip(*(net(x) for net in self.nets))
        base = torch.stack(outs).mean(0)
        return base.view(*base.shape[:2], self.periods, self.n_channels), torch.cat(hs, dim=-1)


def _pad(arrs, fill=0.0):
    Y = max(len(a) for a in arrs)
    out = np.full((len(arrs), Y) + arrs[0].shape[1:], fill, dtype=np.float32)
    for i, a in enumerate(arrs):
        out[i, :len(a)] = a
    return torch.from_numpy(out)


def pretrain(ec, train, val, n_channels, device="cpu", verbose=True):
    """
    Stage 1. `train`, `val`: lists of dicts with g [Y] (K), field [12 Y,
    n_channels] (normalised), scenario. Fits each seed on the annual means of
    the field, or with `ec.monthly` on its 12 monthly values per year; early
    stopping on `val`. Returns a GSATEncoder in eval mode.
    """
    from proto_scales.scales_dit.data import annual, scenario_weights

    enc = GSATEncoder.from_config(ec, n_channels)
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

    def loss_fn(net, X, T, M):
        r2 = ((net(X)[0] - T) ** 2).mean(-1)
        return (r2 * M).sum() / M.sum()

    for seed in range(len(enc.nets)):
        t0 = time.time()
        torch.manual_seed(seed)               # fresh default init per seed, as in the study
        gen = torch.Generator().manual_seed(seed)
        net = GSATTransformer(enc.n_feat, n_out, ec.hidden, ec.layers, ec.heads,
                              ec.ff_mult, ec.dropout).to(device)
        enc.nets[seed] = net
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=ec.lr, weight_decay=ec.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ec.steps)
        best, best_state, run, v = float("inf"), None, [], float("nan")
        for step in range(1, ec.steps + 1):
            idx = torch.multinomial(p, ec.batch, replacement=True, generator=gen).to(device)
            loss = loss_fn(net, Xt[idx], Tt[idx], Mt[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), ec.grad_clip)
            opt.step()
            sched.step()
            run.append(loss.item())
            if val and (step % ec.val_every == 0 or step == ec.steps):
                net.eval()
                with torch.no_grad():
                    v = float(loss_fn(net, Xv, Tv, Mv))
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
            r2 = ((enc(Gv)[0].flatten(2) - Tv) ** 2).mean(-1)
            print(f"[encoder] ensemble held-out RMSE "
                  f"{float(((r2 * Mv).sum() / Mv.sum()).sqrt()):.3f} (normalised units)")
    return enc
