"""
Data for scales_dit: the MISCH-MASCH data handling
(misch_masch/data.py, commit 8235e89) on our trajectories.

The trajectories come from scales_dit_archive's loader (`load_members`: the
prepare_data pipeline, tas and pr anomalies in physical units, monthly GSAT
`u` with its one-month lead over the field). A "sim" here is what MISCH-MASCH
reads from one array of shape (1 + n_tas + n_pr, T):

    y    (C, T) raw tas then pr (whole years from the trajectory start,
         column 0 = January)
    gmt  (Y,)   annual GMT in K: the annual mean of u (their row 0 is the
                annual value repeated 12 times; we have monthly GSAT)

Everything after that is theirs: per-(channel, calendar-month)
standardisation after a signed cube root of pr (`Normalizer`, fitted on ALL
sims, train and validation, as they do), the causal path features
(`gmt_path_features`), crops at every month start with a random clean prefix
(`CropDataset`), right-padding of the GMT histories (`collate`), and the
split of simulations by group (`group_split`).
"""

from typing import Hashable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

MONTHS = 12
N_GMT_FEATURES_BASE = 8                  # with the cumulative and running-mean features


# ─────────────────────────────── transforms ──────────────────────────────────
def signed_cbrt(x):
    if isinstance(x, torch.Tensor):
        return torch.sign(x) * x.abs().pow(1.0 / 3.0)
    return np.sign(x) * np.abs(x) ** (1.0 / 3.0)


def signed_cube(x):
    if isinstance(x, torch.Tensor):
        return torch.sign(x) * x.abs().pow(3.0)
    return np.sign(x) * np.abs(x) ** 3.0


def gmt_path_features(gmt_annual_norm, end_idx, cum="leaky", cum_tau=1000.0, mean=True):
    """Causal summaries of the (normalised) GMT path up to and including year
    `end_idx` (MISCH-MASCH's, without their elapsed-years feature):
    cum   "leaky" (default): bounded, clock-free (tau / 100) * EMA_tau of the
          path, an equilibrium-started leaky integrator with e-folding time
          cum_tau years (as the SSM's warming integrators); about sum / 100
          for t << tau, saturating at (tau / 100) * level.
          "sum" (MISCH-MASCH, for older runs): sum / 100 of the normalised
          path = (cumulative GMT in K - gmt_mu * years) / (100 gmt_sd), so it
          is unbounded and carries a clock (-gmt_mu * years). "none": dropped.
    mean  running mean since the start (MISCH-MASCH: in; scales_dit_archive: not)."""
    g = gmt_annual_norm[: end_idx + 1]
    cur = g[-1]
    feats = [
        cur,                                  # current level
        g[-10:].mean(),                       # 10-yr mean
        cur - g[max(0, end_idx - 9)],         # 10-yr trend
        cur - g[max(0, end_idx - 49)],        # 50-yr trend
    ]
    if mean:
        feats.append(g.mean())                # running mean since start
    if cum == "sum":
        feats.append(g.sum() / 100.0)         # cumulative GMT (heat-uptake proxy)
    elif cum == "leaky":
        feats.append(cum_tau / 100.0 * leaky_integral(g, cum_tau))
    elif cum != "none":
        raise ValueError(f"unknown cum feature {cum!r}")
    feats += [
        g.max(),                              # peak so far
        cur - g.max(),                        # overshoot depth (<= 0)
    ]
    return np.asarray(feats, dtype=np.float32)


def leaky_integral(g, tau):
    """Last value of the equilibrium-started EMA s_t = s_{t-1} + a (g_t - s_{t-1}),
    s_{-1} = g_0, a = 1 - exp(-1/tau)."""
    g = np.asarray(g, dtype=np.float64)
    a = 1.0 - np.exp(-1.0 / tau)
    T = len(g) - 1
    w = a * (1.0 - a) ** (T - np.arange(T + 1))
    return float((1.0 - a) ** (T + 1) * g[0] + (w * g).sum())


def feature_kw(model_cfg):
    """gmt_path_features options from the model config."""
    return dict(cum=getattr(model_cfg, "cum_feature", "leaky"),
                cum_tau=getattr(model_cfg, "cum_tau", 1000.0),
                mean=getattr(model_cfg, "mean_feature", True))


def window_path_features(gmt_annual_norm, start, n, **kw):
    """Path features averaged over the n months starting at trajectory month
    `start` (each year weighted by its months in the window): the "mean"
    window summary (model.gmt_pool=mean), as scales_dit_archive's climate.pool=mean."""
    yrs = np.minimum((start + np.arange(n)) // 12, len(gmt_annual_norm) - 1)
    uy, cnt = np.unique(yrs, return_counts=True)
    f = np.stack([gmt_path_features(gmt_annual_norm, int(y), **kw) for y in uy])
    return (f * cnt[:, None]).sum(0) / cnt.sum()


def window_features(gmt_annual_norm, start, n, end_year, model_cfg):
    """The path features of one window for model.gmt_pool."""
    kw = feature_kw(model_cfg)
    if getattr(model_cfg, "gmt_pool", "last") == "mean":
        return window_path_features(gmt_annual_norm, start, n, **kw).astype(np.float32)
    return gmt_path_features(gmt_annual_norm, end_year, **kw)


def n_gmt_features(model_cfg):
    kw = feature_kw(model_cfg)
    return N_GMT_FEATURES_BASE - int(not kw["mean"]) - int(kw["cum"] == "none")


# ─────────────────────────────── normaliser ──────────────────────────────────
class Normalizer:
    """Per-(channel, calendar-month) mean/std (after the pr transform), plus
    GMT mean/std over annual values (MISCH-MASCH, with the field as (C, T)
    and the annual GMT given separately)."""

    def __init__(self, mu, sd, gmt_mu, gmt_sd, n_tas, n_pr, pr_transform, start_month=0):
        self.mu = np.asarray(mu, dtype=np.float64)          # (C, 12)
        self.sd = np.asarray(sd, dtype=np.float64)
        self.gmt_mu = float(gmt_mu)
        self.gmt_sd = float(gmt_sd)
        self.n_tas, self.n_pr = int(n_tas), int(n_pr)
        self.pr_transform = pr_transform
        self.start_month = int(start_month)

    def _fwd_pr(self, y):
        if self.pr_transform == "none":
            return y
        y = y.copy()
        y[self.n_tas:] = signed_cbrt(y[self.n_tas:])
        return y

    def _inv_pr(self, y):
        if self.pr_transform == "none":
            return y
        y = y.copy()
        y[..., self.n_tas:, :] = signed_cube(y[..., self.n_tas:, :])
        return y

    @classmethod
    def fit(cls, ys, gmts, n_tas, n_pr, pr_transform, start_month=0, per_month=True):
        """ys: list of (C, T) raw fields; gmts: list of (Y,) annual GMT.
        per_month=False: one mean/std per channel over all months, repeated in
        the 12 month columns (the seasonal cycle stays in the normalised field)."""
        C = n_tas + n_pr
        s1 = np.zeros((C, 12))
        s2 = np.zeros((C, 12))
        cnt = np.zeros((C, 12))
        gsum = gsq = gn = 0.0
        for y, g in zip(ys, gmts):
            y = np.asarray(y, dtype=np.float64)
            if pr_transform == "signed_cbrt":
                y = y.copy()
                y[n_tas:] = signed_cbrt(y[n_tas:])
            months = (np.arange(y.shape[1]) + start_month) % 12
            for m in range(12):
                sel = y[:, months == m]
                s1[:, m] += sel.sum(axis=1)
                s2[:, m] += (sel ** 2).sum(axis=1)
                cnt[:, m] += sel.shape[1]
            g = np.asarray(g, dtype=np.float64)
            gsum += g.sum()
            gsq += (g ** 2).sum()
            gn += g.size
        if not per_month:
            s1, s2, cnt = (np.repeat(a.sum(1, keepdims=True), 12, axis=1) for a in (s1, s2, cnt))
        mu = s1 / np.maximum(cnt, 1.0)
        sd = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1.0) - mu ** 2, 0.0))
        sd = np.where(sd < 1e-12, 1.0, sd)
        gmt_mu = gsum / gn
        gmt_sd = float(np.sqrt(max(gsq / gn - gmt_mu ** 2, 1e-24)))
        return cls(mu, sd, gmt_mu, gmt_sd, n_tas, n_pr, pr_transform, start_month)

    def month_index(self, t0, n):
        return (np.arange(t0, t0 + n) + self.start_month) % 12

    def transform_targets(self, y, t0=0):
        """(C, T) raw -> (C, T) normalised."""
        y = self._fwd_pr(np.asarray(y, dtype=np.float64))
        m = self.month_index(t0, y.shape[1])
        return ((y - self.mu[:, m]) / self.sd[:, m]).astype(np.float32)

    def inverse_transform_targets(self, y, t0=0):
        """(..., C, T) normalised -> raw."""
        y = np.asarray(y, dtype=np.float64)
        m = self.month_index(t0, y.shape[-1])
        return self._inv_pr(y * self.sd[:, m] + self.mu[:, m])

    def transform_gmt(self, g):
        return ((np.asarray(g, dtype=np.float64) - self.gmt_mu) / self.gmt_sd).astype(np.float32)

    def state_dict(self):
        return dict(mu=self.mu, sd=self.sd, gmt_mu=self.gmt_mu, gmt_sd=self.gmt_sd,
                    n_tas=self.n_tas, n_pr=self.n_pr, pr_transform=self.pr_transform,
                    start_month=self.start_month)

    @classmethod
    def from_state_dict(cls, d):
        return cls(**d)


# ─────────────────────────────── our trajectories ────────────────────────────
def sims_from_members(members, esm_index=None):
    """{group: [trajectory dicts]} (scales_dit_archive.data.load_members) -> list of
    sims: dict(y (C, T) raw, gmt (Y,) K, u (T, 1) monthly GSAT (K; only for
    the API's u scaler), group, esm_id, name), whole years."""
    sims = []
    for grp, ms in members.items():
        for m in ms:
            Y = m["tas"].shape[0] // MONTHS
            T = Y * MONTHS
            y = np.concatenate([m["tas"][:T], m["pr"][:T]], axis=1).T.astype(np.float64)
            g = m["u"][:T, 0].astype(np.float64).reshape(Y, MONTHS).mean(1)
            sims.append(dict(y=y, gmt=g, u=m["u"][:T].astype(np.float64), group=grp,
                             name=m["name"],
                             esm_id=0 if esm_index is None else esm_index[m.get("esm", "")]))
    return sims


def member_split(groups):
    """scales_dit_archive's split on sim indices: the last member of every group with
    more than one is validation."""
    by = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    tr, va = [], []
    for g, idx in by.items():
        if len(idx) > 1:
            tr += idx[:-1]
            va.append(idx[-1])
        else:
            tr += idx
    return sorted(tr), sorted(va)


def group_split(n_sims, groups=None, val_fraction=0.15, seed=0):
    """Split simulations (never crops) into train/val by group (MISCH-MASCH,
    unchanged): all sims of a group on the same side."""
    if groups is None:
        groups = list(range(n_sims))
    groups = list(groups)
    assert len(groups) == n_sims
    uniq = sorted(set(groups), key=lambda g: str(g))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n_val = max(1, int(round(val_fraction * len(uniq)))) if val_fraction > 0 else 0
    val_groups = {uniq[j] for j in perm[:n_val]}
    return ([i for i, g in enumerate(groups) if g not in val_groups],
            [i for i, g in enumerate(groups) if g in val_groups])


# ─────────────────────────────── dataset ─────────────────────────────────────
class CropDataset(Dataset):
    """Crops with a randomly sized clean prefix (MISCH-MASCH, unchanged).
    Items: x0 (C, W), ctx (C, W), ctx_mask (W,), month_idx (W,), gmt (Y,)
    normalised annual GMT of the whole sim, end_year (), gmt_feats (F,),
    esm_id ()."""

    def __init__(self, sims, normalizer, cfg, sim_indices=None, train=True, cnp_pool=None):
        """cnp_pool (multi-ESM): a CNPPool; items then also carry the z_cnp
        context set cnp_field (C, Lc), cnp_gmt, cnp_month, cnp_mask (Lc,)."""
        self.cfg = cfg
        self.cnp_pool = cnp_pool
        c = cfg.crop
        self.norm = normalizer
        self.train = train
        self.window = c.window
        if sim_indices is None:
            sim_indices = range(len(sims))
        self.targets: List[np.ndarray] = []
        self.gmts: List[np.ndarray] = []
        self.esm_ids: List[int] = []
        self.sim_ids: List[int] = []                 # index into `sims`
        self.index: List[Tuple[int, int]] = []
        step = 12 if c.january_start else 1
        for local, gi in enumerate(sim_indices):
            s = sims[gi]
            y = normalizer.transform_targets(s["y"], t0=0)
            self.targets.append(np.ascontiguousarray(y))
            self.gmts.append(normalizer.transform_gmt(s["gmt"]))
            self.esm_ids.append(int(s.get("esm_id", 0)))
            self.sim_ids.append(int(gi))
            for x in range(0, y.shape[1] - c.window + 1, step):
                self.index.append((local, x))
        self._ctx_choices = np.asarray(list(c.context_lengths), dtype=np.int64)

    def __len__(self):
        return len(self.index)

    def _sample_ctx_len(self, rng):
        if rng.random() < self.cfg.crop.p_no_context:
            return 0
        return int(rng.choice(self._ctx_choices))

    def __getitem__(self, i):
        local, x = self.index[i]
        W = self.window
        y = self.targets[local][:, x:x + W]
        gmt = self.gmts[local]
        end_year = (x + W) // 12 - 1
        # train: fresh randomness; validation: deterministic per crop
        rng = np.random.default_rng() if self.train else np.random.default_rng(i + 12345)
        L = min(self._sample_ctx_len(rng), W - 12)
        ctx = np.zeros_like(y)
        ctx_mask = np.zeros(W, dtype=np.float32)
        if L > 0:
            ctx[:, :L] = y[:, :L]
            ctx_mask[:L] = 1.0
        month_idx = ((np.arange(x, x + W) + self.norm.start_month) % 12).astype(np.int64)
        feats = window_features(gmt, x, W, end_year, self.cfg.model)
        item = dict(
            x0=torch.from_numpy(np.ascontiguousarray(y)),
            ctx=torch.from_numpy(ctx),
            ctx_mask=torch.from_numpy(ctx_mask),
            month_idx=torch.from_numpy(month_idx),
            gmt=torch.from_numpy(gmt),
            end_year=torch.tensor(end_year, dtype=torch.long),
            gmt_feats=torch.from_numpy(feats),
            esm_id=torch.tensor(self.esm_ids[local], dtype=torch.long),
            win_start=torch.tensor(x, dtype=torch.long),
            win_len=torch.tensor(W, dtype=torch.long),
        )
        if self.cnp_pool is not None:
            item.update(self.cnp_pool.sample(self.esm_ids[local], self.sim_ids[local], rng))
        return item


class CNPPool:
    """Context sets for z_cnp, drawn from the TRAINING trajectories (those of
    `dataset`, a CropDataset, whose normalised arrays it shares): for an item
    of ESM e from trajectory k, a random `context_len`-month stretch of
    another training trajectory of ESM e (k itself only if ESM e has no other;
    counted in n_fallback). Shorter trajectories give a shorter, masked set."""

    def __init__(self, dataset, context_len):
        self.ds = dataset
        self.L = int(context_len)
        self.by_esm = {}
        for local, e in enumerate(dataset.esm_ids):
            self.by_esm.setdefault(e, []).append(local)
        self.n_fallback = 0

    def sample(self, esm_id, sim_id, rng):
        cand = [j for j in self.by_esm.get(esm_id, []) if self.ds.sim_ids[j] != sim_id]
        if not cand:
            cand = self.by_esm.get(esm_id, [])
            if not cand:
                raise ValueError(f"no training trajectory of ESM {esm_id} for its z_cnp context")
            self.n_fallback += 1
        j = cand[int(rng.integers(len(cand)))]
        y, g = self.ds.targets[j], self.ds.gmts[j]
        T = y.shape[1]
        n = min(self.L, T)
        a = int(rng.integers(T - n + 1))
        months = np.arange(a, a + n)
        field = np.zeros((y.shape[0], self.L), dtype=np.float32)
        field[:, :n] = y[:, a:a + n]
        gm = np.zeros(self.L, dtype=np.float32)
        gm[:n] = g[np.minimum(months // 12, len(g) - 1)]
        mon = np.zeros(self.L, dtype=np.int64)
        mon[:n] = (months + self.ds.norm.start_month) % 12
        mask = np.zeros(self.L, dtype=np.float32)
        mask[:n] = 1.0
        return dict(cnp_field=torch.from_numpy(field), cnp_gmt=torch.from_numpy(gm),
                    cnp_month=torch.from_numpy(mon), cnp_mask=torch.from_numpy(mask))


def collate(batch):
    """Right-pad the GMT histories; the encoder is causal, so the padding
    cannot reach the readout at end_year."""
    ymax = max(b["gmt"].shape[0] for b in batch)
    gmt = torch.zeros(len(batch), ymax)
    for i, b in enumerate(batch):
        gmt[i, :b["gmt"].shape[0]] = b["gmt"]
    out = {k: torch.stack([b[k] for b in batch]) for k in batch[0] if k != "gmt"}
    out["gmt"] = gmt
    return out
