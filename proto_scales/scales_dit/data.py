"""
Data for scales_dit: whole trajectories (no 150-yr chunks), split by member,
normalised, and cut into DiT training windows.

Trajectories come from `eval_jepa_rollout.load_trajectories`, i.e. the same
`prepare_data` pipeline as the SSM+DiT training, with the same one-month lead
of GSAT over the field. Each trajectory keeps its start (1850 for SSPs, which
include the historical run), so the GSAT encoder always reads the path from
the trajectory start.

Split: as in the comparative study, the last member of every scenario with
more than one member is held out (validation for both stages: early stopping
of the encoder and best-checkpoint selection of the DiT); single-member
scenarios are training only.
"""

import os
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

from proto_scales.ssm_dit_model.eval_jepa_rollout import load_trajectories
from proto_scales.ssm_model.scales_ssm import StandardScaler

MONTHS = 12


def load_members(cfg_data):
    """{scenario: [trajectory dicts]} and the region names; cached if
    `cfg_data.cache` is set. A trajectory: name, scenario, tas/pr [T, R],
    u [T, 1] (GSAT, K)."""
    scens = cfg_data.train_scenarios()
    cache = cfg_data.cache
    if cache and os.path.exists(cache):
        with open(cache, "rb") as f:
            blob = pickle.load(f)
        missing = [s for s in scens if s not in blob["members"]]
        if not missing:
            print(f"[data] loaded {cache}")
            members = {s: blob["members"][s] for s in scens}
            return _cap(members, cfg_data.max_members), blob["regions"]
        print(f"[data] cache {cache} lacks {missing}; reloading")
    trajs, regions = load_trajectories(cfg_data.data_path(), scens)
    members = {s: [] for s in scens}
    for tr in trajs:
        s = tr["name"].split(":")[0]
        tr["scenario"] = s
        for k in ("tas", "pr", "u"):
            tr[k] = np.asarray(tr[k], dtype=np.float32)
        members[s].append(tr)
    for s in scens:
        members[s].sort(key=lambda t: t["name"])
        if not members[s]:
            print(f"[warn] no files for scenario {s}")
    members = {s: ms for s, ms in members.items() if ms}
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump({"members": members, "regions": regions}, f)
        print(f"[data] cached to {cache}")
    return _cap(members, cfg_data.max_members), regions


def _cap(members, n):
    return {s: ms[:n] if n else ms for s, ms in members.items()}


def split_members(members):
    """(train, val): {scenario: [members]}; the last member of each scenario
    with more than one is held out."""
    tr, va = {}, {}
    for s, ms in members.items():
        if len(ms) > 1:
            tr[s], va[s] = ms[:-1], ms[-1:]
        else:
            tr[s] = list(ms)
    return tr, va


def fit_scalers(train):
    """StandardScalers over all training months: per region for tas and pr,
    and for GSAT (u). The u scaler is only for the SSM+DiT-compatible
    inference API (`sample_blocks` takes normalised u); the model itself
    reads GSAT in K."""
    ms = [m for v in train.values() for m in v]
    tas = np.concatenate([m["tas"] for m in ms])[None]
    pr = np.concatenate([m["pr"] for m in ms])[None]
    u = np.concatenate([m["u"] for m in ms])[None]
    return StandardScaler().fit(tas), StandardScaler().fit(pr), StandardScaler().fit(u)


def annual(x):
    """[T, ...] -> [T // 12, ...] means over complete years from the start."""
    Y = x.shape[0] // MONTHS
    return x[:Y * MONTHS].reshape(Y, MONTHS, *x.shape[1:]).mean(1)


def prepare(members, tas_sc, pr_sc):
    """Normalised field and annual GSAT per member: list of dicts with
    field [T, 2R] (normalised tas, pr; whole years), g [Y] (K), scenario, name."""
    out = []
    for s, ms in members.items():
        for m in ms:
            Y = m["tas"].shape[0] // MONTHS
            T = Y * MONTHS
            f = np.concatenate([tas_sc.transform(m["tas"][None, :T])[0],
                                pr_sc.transform(m["pr"][None, :T])[0]], axis=-1)
            out.append(dict(scenario=s, name=m["name"], field=f.astype(np.float32),
                            g=annual(m["u"][:T, 0]).astype(np.float64)))
    return out


def scenario_weights(items):
    """Per item: 1 / (n_scenarios * items of its scenario)."""
    scen = [it["scenario"] for it in items]
    n = {s: scen.count(s) for s in set(scen)}
    return np.array([1.0 / (len(n) * n[s]) for s in scen])


def pad_g(trajs):
    """[K, Ymax] annual GSAT, right-padded with the last value, and lengths."""
    Y = max(len(t["g"]) for t in trajs)
    G = np.zeros((len(trajs), Y), dtype=np.float32)
    for i, t in enumerate(trajs):
        G[i, :len(t["g"])] = t["g"]
        G[i, len(t["g"]):] = t["g"][-1]
    return G, np.array([len(t["g"]) for t in trajs])


class WindowDataset(Dataset):
    """
    Windows of `context_len + horizon` months from whole trajectories, every
    `stride` months (coprime with 12, so every calendar phase is seen).

    Item: (field [W, 2R], g [Ymax] annual GSAT of the window's trajectory
    from its start, st = window start in months since the trajectory start).
    The calendar month of the window start is st % 12.
    """

    def __init__(self, trajs, context_len, horizon, stride=7):
        if np.gcd(int(stride), MONTHS) != 1:
            raise ValueError(f"stride must be coprime with 12, got {stride}")
        self.trajs = trajs
        self.W = int(context_len) + int(horizon)
        self.G, self.lens = pad_g(trajs)
        self.index, self.too_short = [], []
        for k, t in enumerate(trajs):
            T = t["field"].shape[0]
            if T < self.W:
                self.too_short.append(t["name"])
            for st in range(0, T - self.W + 1, int(stride)):
                self.index.append((k, st))
        scen = [trajs[k]["scenario"] for k, _ in self.index]
        n = {s: scen.count(s) for s in set(scen)}
        self.weights = np.array([1.0 / (len(n) * n[s]) for s in scen])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        k, st = self.index[i]
        f = self.trajs[k]["field"][st:st + self.W]
        return torch.from_numpy(f), torch.from_numpy(self.G[k]), torch.tensor(st)
