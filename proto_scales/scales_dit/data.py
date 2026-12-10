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

Several ESMs (`data.esms`): the members are grouped by "ESM/scenario" (one
ESM: by scenario, as before), the split is per group, the scalers are pooled
over all ESMs (one tas and one pr scaler per region, as in ScalesMesh), and
sampling gives every ESM the same weight, then every scenario of it.
`CNPContextSampler` draws the context sets for z_cnp.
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
    """{group: [trajectory dicts]} and the region names. group: the scenario
    (one ESM) or "ESM/scenario" (several). A trajectory: name, esm, scenario,
    tas/pr [T, R], u [T, 1] (GSAT, K). Cached per ESM if `cfg_data.cache` is
    set (a path; with several ESMs "{esm}" in it is replaced by the ESM, or
    the ESM is appended to the file name)."""
    esms = cfg_data.esm_list()
    out, regions = {}, None
    for esm in esms:
        members, reg = _load_esm(cfg_data, esm, _cache_path(cfg_data.cache, esm, len(esms) > 1))
        if regions is None:
            regions = reg
        elif list(reg) != list(regions):
            raise ValueError(f"{esm}: regions differ from {esms[0]}'s")
        for s, ms in members.items():
            for m in ms:
                m["esm"] = esm
            out[s if len(esms) == 1 else f"{esm}/{s}"] = ms
    return out, regions


def _cache_path(cache, esm, multi):
    if not cache:
        return None
    if "{esm}" in cache:
        return cache.format(esm=esm)
    if not multi:
        return cache
    root, ext = os.path.splitext(cache)
    return f"{root}_{esm}{ext or '.pkl'}"


def _load_esm(cfg_data, esm, cache):
    scens = cfg_data.train_scenarios()
    if cache and os.path.exists(cache):
        with open(cache, "rb") as f:
            blob = pickle.load(f)
        missing = [s for s in scens if s not in blob["members"]]
        if not missing:
            print(f"[data] loaded {cache}")
            members = {s: blob["members"][s] for s in scens if blob["members"][s]}
            return _cap(members, cfg_data.max_members), blob["regions"]
        print(f"[data] cache {cache} lacks {missing}; reloading")
    trajs, regions = load_trajectories(cfg_data.data_path(esm), scens)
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
            print(f"[warn] {esm}: no files for scenario {s}")
    members = {s: ms for s, ms in members.items() if ms}
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        # an empty entry per missing scenario: the cache is then complete for
        # this scenario list
        # write then rename: under DDP every rank loads and caches the same data
        tmp = f"{cache}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"members": {s: members.get(s, []) for s in scens},
                         "regions": regions}, f)
        os.replace(tmp, cache)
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
    field [T, 2R] (normalised tas, pr; whole years), g [Y] (K), esm,
    scenario (the group: "ESM/scenario" with several ESMs), name."""
    out = []
    for s, ms in members.items():
        for m in ms:
            Y = m["tas"].shape[0] // MONTHS
            T = Y * MONTHS
            f = np.concatenate([tas_sc.transform(m["tas"][None, :T])[0],
                                pr_sc.transform(m["pr"][None, :T])[0]], axis=-1)
            out.append(dict(scenario=s, esm=m.get("esm", ""), name=m["name"],
                            field=f.astype(np.float32),
                            g=annual(m["u"][:T, 0]).astype(np.float64)))
    return out


def group_weights(esm, scen):
    """Per item: every ESM the same total weight, within it every scenario
    (group) the same, within that every item: 1 / (n_esm * n_groups(esm) *
    n_items(group)). One ESM: 1 / (n_scenarios * n_items(scenario))."""
    n_g = {}
    for e, s in zip(esm, scen):
        n_g[(e, s)] = n_g.get((e, s), 0) + 1
    n_e = {}
    for e, _ in n_g:
        n_e[e] = n_e.get(e, 0) + 1
    return np.array([1.0 / (len(n_e) * n_e[e] * n_g[(e, s)]) for e, s in zip(esm, scen)])


def scenario_weights(items):
    """Per item, see `group_weights`."""
    return group_weights([it.get("esm", "") for it in items], [it["scenario"] for it in items])


def pad_g(trajs):
    """[K, Ymax] annual GSAT, right-padded with the last value, and lengths."""
    Y = max(len(t["g"]) for t in trajs)
    G = np.zeros((len(trajs), Y), dtype=np.float32)
    for i, t in enumerate(trajs):
        G[i, :len(t["g"])] = t["g"]
        G[i, len(t["g"]):] = t["g"][-1]
    return G, np.array([len(t["g"]) for t in trajs])


class CNPContextSampler:
    """
    Context sets for z_cnp: a random `length`-month window of a trajectory of
    the same ESM, never the target trajectory itself. `pool`: the training
    items (prepared dicts); trajectories shorter than `length` are skipped.
    draw(esm, exclude) -> (field [L, C], g [Y], st): the window, its
    trajectory's annual GSAT (from the trajectory start) and the window start
    in months since then.
    """

    def __init__(self, pool, length, seed=0):
        self.length = int(length)
        self.pool = [t for t in pool if t["field"].shape[0] >= self.length]
        self.by_esm = {}
        for i, t in enumerate(self.pool):
            self.by_esm.setdefault(t["esm"], []).append(i)
        self.rng = np.random.default_rng(seed)
        short = {t["esm"] for t in pool} - set(self.by_esm)
        if short:
            raise ValueError(f"cnp.context_len {self.length}: no trajectory that long for {short}")

    def draw(self, esm, exclude=None, rng=None):
        rng = rng or self.rng
        cand = [i for i in self.by_esm[esm] if self.pool[i]["name"] != exclude]
        t = self.pool[int(rng.choice(cand or self.by_esm[esm]))]
        st = int(rng.integers(0, t["field"].shape[0] - self.length + 1))
        return t["field"][st:st + self.length], t["g"], st

    def batch(self, items, fixed_seed=None):
        """Context sets for a list of items as tensors (field [B, L, C], g
        [B, Ymax] right-padded with the last value, st [B])."""
        rng = None if fixed_seed is None else np.random.default_rng(fixed_seed)
        draws = [self.draw(t["esm"], t["name"], rng) for t in items]
        G, _ = pad_g([{"g": d[1]} for d in draws])
        f = np.stack([d[0] for d in draws]).astype(np.float32)
        return (torch.from_numpy(f), torch.from_numpy(G),
                torch.tensor([d[2] for d in draws], dtype=torch.long))


class WindowDataset(Dataset):
    """
    Windows of `context_len + horizon` months from whole trajectories, every
    `stride` months (coprime with 12, so every calendar phase is seen).

    Item: (field [W, 2R], g [Ymax] annual GSAT of the window's trajectory
    from its start, st = window start in months since the trajectory start).
    The calendar month of the window start is st % 12. With a `cnp_sampler`
    (multi-ESM) the item also has a context set from another trajectory of
    the same ESM: (cnp field [L, 2R], cnp g [Ymax'], cnp st), drawn anew each
    time (fixed per item with `fixed_context`, for validation).
    """

    def __init__(self, trajs, context_len, horizon, stride=7, cnp_sampler=None,
                 fixed_context=False):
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
        self.weights = group_weights([trajs[k].get("esm", "") for k, _ in self.index],
                                     [trajs[k]["scenario"] for k, _ in self.index])
        self.cnp = cnp_sampler
        self.fixed_context = fixed_context

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        k, st = self.index[i]
        f = self.trajs[k]["field"][st:st + self.W]
        item = (torch.from_numpy(f), torch.from_numpy(self.G[k]), torch.tensor(st))
        if self.cnp is None:
            return item
        t = self.trajs[k]
        rng = np.random.default_rng(i) if self.fixed_context else None
        cf, cg, cst = self.cnp.draw(t["esm"], t["name"], rng)
        # GSAT of the context's trajectory, padded to the longest of the pool
        cG = np.full(self.cnp_ymax, cg[-1], dtype=np.float32)
        cG[:len(cg)] = cg
        return item + (torch.from_numpy(np.ascontiguousarray(cf)), torch.from_numpy(cG),
                       torch.tensor(cst))

    def esm_batches(self, batch_size):
        """Batches of window indices in order, never mixing ESMs: [(esm,
        [indices])]. With one ESM the same batches as a sequential loader."""
        out, cur, cur_e = [], [], None
        for i, (k, _) in enumerate(self.index):
            e = self.trajs[k].get("esm", "")
            if cur and (e != cur_e or len(cur) == batch_size):
                out.append((cur_e, cur))
                cur = []
            cur_e = e
            cur.append(i)
        if cur:
            out.append((cur_e, cur))
        return out

    @property
    def cnp_ymax(self):
        if not hasattr(self, "_cnp_ymax"):
            self._cnp_ymax = max(len(t["g"]) for t in self.cnp.pool)
        return self._cnp_ymax
