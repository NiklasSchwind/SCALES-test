"""
Small sequence models on the GSAT trajectory, for `eval_linear_response`.

The most flexible "function of GSAT history" in that comparison: a causal GRU
or causal Transformer over yearly GSAT summary features, mapping each year to
the regional tas of that year. Mirrors the GSAT encoder of the first (u-only)
SCALES DiT: a causal Transformer over the annual GSAT series plus explicit
causal summaries of the path. CPU is enough (one value per year, a few hundred
trajectories).

Inputs per year (`summary_features`):
    g, 10-yr mean, 10- and 50-yr trends (K per decade), running maximum,
    overshoot depth (max - g)
  with `clock=True` also, as in the old DiT, the start-dependent ones:
    elapsed years / 100 ("t"), cumulative integral / 100 ("cum"), running
    mean ("mean"); or pass a subset, e.g. clock=("cum",), to ablate them.
    "t" is calendar time (all trajectories start in 1850) and does not
    transfer to scenarios with other timing; "cum" and "mean" are properties
    of the GSAT path.

A third kind, "mlp", is NOT a sequence model: a pointwise MLP on per-year
features, by default `filter_features` (g, g^2 and their exponential
filters, 1-1000 yr, started in equilibrium). That is the structure of the
SSM with the nonlinear forced readout: linear filters (reservoirs) of
nonlinear functions of GSAT, read out nonlinearly, plus optionally the
cumulative integral (clock=("cum",)). If it matches the Transformer with
"cum", the SSM's readout is enough; if not, the Transformer needs its
sequence flexibility.

Training: MSE in K over all regions, members sampled with the same scenario
balance as the ridge fits (every scenario the same total weight), Adam with
cosine decay, early stopping on one held-out member per scenario (same
forcing, different noise: this stops fitting noise, it does not tune for
scenario generalisation). Several seeds; predictions are averaged over them.
"""

import os
import time

import numpy as np
from scipy.signal import lfilter
import torch
import torch.nn as nn


def _trail(g, w, kern):
    """out[t] = sum_j kern[j] g[t - w + 1 + j] (oldest first), padded with g[0]."""
    gp = np.concatenate([np.full(w - 1, g[0]), g])
    return np.convolve(gp, kern[::-1], mode="valid")


CLOCK_FEATS = ("t", "cum", "mean")


def summary_features(g, clock=False):
    """[Y] annual GSAT -> [Y, F] causal summaries of the path."""
    def trend(w):
        x = np.arange(w) - (w - 1) / 2.0
        return _trail(g, w, x / (x ** 2).sum()) * 10.0
    gmax = np.maximum.accumulate(g)
    cols = [g, _trail(g, 10, np.full(10, 0.1)), trend(10), trend(50), gmax, gmax - g]
    if clock:
        names = CLOCK_FEATS if clock is True else tuple(clock)
        t = np.arange(len(g), dtype=float)
        cum = np.cumsum(g)
        feats = {"t": t / 100.0, "cum": cum / 100.0, "mean": cum / (t + 1.0)}
        cols += [feats[n] for n in names]
    return np.stack(cols, axis=1)


DEFAULT_TAUS = tuple(np.logspace(0, 3, 13))


def ema_bank(x, taus):
    """[Y] -> [Y, K]: exponential filters of x, started in equilibrium with x[0]
    (same as `eval_linear_response.filter_bank` without the raw column)."""
    cols = []
    for tau in taus:
        a = 1.0 - np.exp(-1.0 / tau)
        m, _ = lfilter([a], [1.0, -(1.0 - a)], x, zi=[(1.0 - a) * x[0]])
        cols.append(m)
    return np.stack(cols, axis=1)


def filter_features(g, taus=DEFAULT_TAUS, clock=False):
    """[Y] GSAT -> [Y, F]: g, filters of g, g^2, filters of g^2 (the `prefilter`
    features of the ridge study), plus the clock inputs as in `summary_features`."""
    cols = [g[:, None], ema_bank(g, taus), (g ** 2)[:, None], ema_bank(g ** 2, taus)]
    if clock:
        cols.append(summary_features(g, clock)[:, 6:])
    return np.concatenate(cols, axis=1)


class SeqNet(nn.Module):
    """Causal GRU or Transformer encoder + linear head (with a skip from the
    input features). The Transformer has no positional encoding: only the
    causal mask, so it gets no explicit clock."""

    def __init__(self, n_feat, n_out, kind="gru", hidden=64, layers=2, heads=4):
        super().__init__()
        self.kind = kind
        self.inp = nn.Linear(n_feat, hidden)
        if kind == "gru":
            self.enc = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
        elif kind == "mlp":                  # pointwise: no information across years
            mods = []
            for _ in range(layers):
                mods += [nn.SiLU(), nn.Linear(hidden, hidden)]
            self.enc = nn.Sequential(*mods, nn.SiLU())
        elif kind == "transformer":
            layer = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout=0.0,
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:
            raise ValueError(f"unknown kind {kind}")
        self.head = nn.Linear(hidden + n_feat, n_out)

    def forward(self, x):
        h = self.inp(x)
        if self.kind == "gru":
            h, _ = self.enc(h)
        elif self.kind == "mlp":
            h = self.enc(h)
        else:
            Y = x.shape[1]
            mask = torch.triu(torch.full((Y, Y), float("-inf"), device=x.device), 1)
            h = self.enc(h, mask=mask)
        return self.head(torch.cat([h, x], dim=-1))


def _pad(arrs, Y, fill=0.0):
    out = np.full((len(arrs), Y) + arrs[0].shape[1:], fill, dtype=np.float32)
    for i, a in enumerate(arrs):
        out[i, :len(a)] = a
    return out


class NNResponse:
    """
    Fit on {scenario: [members]} where a member is dict(g [Y], tas [Y, R]);
    `predict(members)` -> ensemble mean [Y, R], averaged over seeds.
    """

    def __init__(self, kind="gru", hidden=64, layers=2, steps=1500, lr=3e-3,
                 batch=32, seeds=3, clock=False, val_every=50, threads=None, verbose=True,
                 log_every=100, feats="auto", taus=DEFAULT_TAUS):
        self.kind, self.hidden, self.layers = kind, hidden, layers
        self.steps, self.lr, self.batch, self.seeds = steps, lr, batch, seeds
        self.clock, self.val_every, self.verbose = clock, val_every, verbose
        self.log_every = log_every
        # "summary" (path summaries) or "filters" (prefilter features); auto:
        # filters for the pointwise MLP, which has no other memory.
        self.feats = ("filters" if kind == "mlp" else "summary") if feats == "auto" else feats
        self.taus = tuple(taus)
        # On a Slurm node torch defaults to all cores of the node, not the job's
        # allocation: oversubscription can slow it down many times.
        threads = threads or os.environ.get("SLURM_CPUS_PER_TASK")
        if threads:
            torch.set_num_threads(int(threads))
        self.models = []

    def _feats(self, m):
        if self.feats == "filters":
            return filter_features(m["g"], self.taus, self.clock)
        if self.feats == "ssm":                 # a trained SSM's [u, h_u, s] (see eval_linear_response)
            x = m["ssm_f"]
            if self.clock:
                x = np.concatenate([x, summary_features(m["g"], self.clock)[:, 6:]], axis=1)
            return x
        return summary_features(m["g"], self.clock)

    def fit(self, data):
        scens = list(data)
        tr, va, w = [], [], []
        for s in scens:
            ms = data[s]
            hold = len(ms) - 1 if len(ms) > 1 else None
            for i, m in enumerate(ms):
                if i == hold:
                    va.append(m)
                else:
                    tr.append(m)
                    w.append(1.0 / (len(scens) * (len(ms) - (hold is not None))))
        Xtr = [self._feats(m) for m in tr]
        cat = np.concatenate(Xtr)
        self.mu, self.sd = cat.mean(0), cat.std(0) + 1e-6
        Y = max(len(m["g"]) for m in tr + va)
        def tensors(ms):
            X = _pad([(self._feats(m) - self.mu) / self.sd for m in ms], Y)
            T = _pad([m["tas"] for m in ms], Y)
            M = _pad([np.ones(len(m["g"])) for m in ms], Y)
            return torch.from_numpy(X), torch.from_numpy(T), torch.from_numpy(M)
        Xt, Tt, Mt = tensors(tr)
        Xv, Tv, Mv = tensors(va) if va else (None, None, None)
        p = torch.as_tensor(np.asarray(w) / np.sum(w), dtype=torch.double)
        if self.verbose:
            lens = sorted({len(m["g"]) for m in tr + va})
            print(f"[nn] {self.kind} on {self.feats} features: {len(scens)} scenarios, {len(tr)} train / {len(va)} "
                  f"held-out members, {Xt.shape[-1]} inputs -> {Tt.shape[-1]} regions, "
                  f"padded to {Y} yr (lengths {lens[0]}-{lens[-1]}), batch {self.batch}, "
                  f"{self.steps} steps x {self.seeds} seeds, {torch.get_num_threads()} "
                  f"torch threads", flush=True)

        def loss_fn(net, X, T, M):
            r2 = ((net(X) - T) ** 2).mean(-1)
            return (r2 * M).sum() / M.sum()

        self.models = []
        for seed in range(self.seeds):
            t0 = time.time()
            torch.manual_seed(seed)
            g = torch.Generator().manual_seed(seed)
            net = SeqNet(Xt.shape[-1], Tt.shape[-1], self.kind, self.hidden, self.layers)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.steps)
            best, best_state, run, v = float("inf"), None, [], float("nan")
            for step in range(1, self.steps + 1):
                idx = torch.multinomial(p, self.batch, replacement=True, generator=g)
                loss = loss_fn(net, Xt[idx], Tt[idx], Mt[idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                run.append(loss.item())
                if Xv is not None and (step % self.val_every == 0 or step == self.steps):
                    with torch.no_grad():
                        v = float(loss_fn(net, Xv, Tv, Mv))
                    if v < best:
                        best = v
                        best_state = {k: x.clone() for k, x in net.state_dict().items()}
                if self.verbose and self.log_every and (step % self.log_every == 0 or step == 1):
                    el = time.time() - t0
                    left = el / step * (self.steps - step + (self.seeds - seed - 1) * self.steps)
                    print(f"[nn] {self.kind} seed {seed + 1}/{self.seeds} step {step}/"
                          f"{self.steps}: train RMSE {np.sqrt(np.mean(run)):.3f} K, held-out "
                          f"{'-' if np.isnan(v) else f'{np.sqrt(v):.3f}'} K (best "
                          f"{'-' if np.isinf(best) else f'{np.sqrt(best):.3f}'}) | {el / step:.2f} "
                          f"s/step, {el / 60:.1f} min, ~{left / 60:.0f} min left for {self.kind}",
                          flush=True)
                    run = []
            if best_state is not None:
                net.load_state_dict(best_state)
            net.eval()
            self.models.append(net)
            if self.verbose:
                print(f"[nn] {self.kind} seed {seed + 1}/{self.seeds}: best held-out-member RMSE "
                      f"{np.sqrt(best):.3f} K ({time.time() - t0:.0f} s)", flush=True)
        return self

    @torch.no_grad()
    def predict(self, members):
        Y = max(len(m["g"]) for m in members)
        X = torch.from_numpy(_pad([(self._feats(m) - self.mu) / self.sd for m in members], Y))
        P = np.mean([net(X).numpy() for net in self.models], axis=0)     # [N, Y, R]
        out = np.full(P.shape, np.nan)
        for i, m in enumerate(members):
            out[i, :len(m["g"])] = P[i, :len(m["g"])]
        return np.nanmean(out, axis=0)
