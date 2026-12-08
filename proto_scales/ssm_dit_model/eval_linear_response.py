"""
Can a response to GSAT history, fitted without SSP126, predict SSP126?

A test independent of any SSM/DiT training. It separates two explanations
for the leave-SSP126-out SOO error (the SSM warms steadily after about 2065,
ACCESS plateaus until about 2150 and then warms):

  - one linear response to GSAT history explains all scenarios, and the
    SSM's forcing pathway does not find it   -> `linear` predicts SSP126 well
  - the slow regional response depends on the warming level (e.g. the SOO
    delay differs between ssp534-over's high peak and SSP126's low plateau)
                                             -> `linear` fails like the SSM,
                                                `quadratic` does better

Models, fitted per region on annual means of every member of the training
scenarios, each member driven by its own GSAT:
    pattern     tas = a + b g_t                    (instantaneous pattern scaling)
    linear      tas = a + b g_t + sum_k c_k m_k,t  with m_k an exponential
                filter of GSAT, timescale tau_k (default 13 values, 1 to 1000
                yr, log-spaced), started in equilibrium with the first year,
                like the model's reservoirs: a linear response with any
                sum-of-exponentials kernel.
    prefilter   linear + the same filters of g^2: nonlinear in GSAT FIRST,
                then filtered linearly. This is the SSM's structure (reservoir
                targets from a GRU over GSAT, then linear relaxation, read
                by a linear emission).
    quadratic   linear + squares of [g, m_k] + g * m_k: the slow filtered
                states combined nonlinearly AFTER filtering (what a
                nonlinear emission over the reservoirs could do).
    If quadratic beats prefilter, the SSM needs its nonlinearity after the
    reservoirs (emission_hidden > 0 over [h_u, s]), not only before.
    path        prefilter + filters of the running maximum of GSAT and of the
                overshoot depth (max - g): path memory / hysteresis, which no
                smoothing of GSAT produces. Input features like these could
                feed the SSM's reservoirs.
    path+clock  path + elapsed time (and its square), the cumulative GSAT
                integral and the running mean since the trajectory start, as
                in the old GSAT-trajectory DiT. All depend on where the
                trajectory starts; elapsed time is the calendar year for
                SSPs. If only this one gets the late SOO rise, the rise is
                learned from the calendar, not from GSAT.
Ridge in standardised features; each training scenario gets the same total
weight whatever its number of members and years. The ridge strength is picked
per model by leave-one-scenario-out CV over the training scenarios, which is
itself a generalisation table (which scenarios the others predict) and is
printed.

Run on the cluster from the repo root, e.g.

    python -m proto_scales.ssm_dit_model.eval_linear_response --cluster IIASA \
        --run_dir outputs_ssm_scales/annual_elbo_dit_<leave-SSP126-out run> \
        --test_scenarios ssp126 --region SOO

`--run_dir` takes the training scenarios from its train_scenarios.txt
(`--ssm_run`, which also loads that run's model, implies it)
(otherwise `--train_scenarios`, default the training script's list).

Output (in --out, default <run_dir>/linear_response or ./linear_response):
    loso.csv              leave-one-scenario-out RMSE per scenario and model
    test_errors.csv       bias / RMSE per region, model and period, test scenarios
    response_<region>.png ensemble means: ESM, GSAT and the three models for
                          the --show scenarios, minus-ESM below, and the
                          linear / quadratic step responses (warming-level
                          dependence shows as differently shaped normalised
                          curves for 1, 2 and 4 K steps)
    predictions.npz       ensemble-mean predictions per scenario and model, for
                          overlaying with eval_elbo_dit_bias output; also the
                          ESM members (esmm__<scen>, [M, Y, R]) for the noise
                          floor in classify_regions
"""

import argparse
import os
import time
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import lfilter

from proto_scales.ssm_dit_model.eval_jepa_rollout import MODEL_PATHS, load_trajectories
from proto_scales.ssm_dit_model.gsat_history_nn import NNResponse
from proto_scales.train_annual_elbo_dit import TRAIN_SCENARIOS

MONTHS = 12
KINDS = ("pattern", "linear", "prefilter", "quadratic", "path", "path+clock")
STYLE = {"pattern": dict(color="grey", lw=1.2),
         "linear": dict(color="tab:blue", lw=1.5),
         "prefilter": dict(color="tab:orange", lw=1.5, ls="-."),
         "quadratic": dict(color="tab:purple", lw=1.5, ls="--"),
         "path": dict(color="tab:brown", lw=1.5),
         "path+clock": dict(color="black", lw=1.2, ls=":"),
         "gru": dict(color="tab:cyan", lw=1.6),
         "transformer": dict(color="tab:olive", lw=1.6),
         "mlp": dict(color="tab:pink", lw=1.6),
         "ssm": dict(color="tab:purple", lw=1.8),
         "ssm_z0": dict(color="tab:purple", lw=1.2, ls="--")}
NN_KINDS = ("gru", "transformer", "mlp")


# ─────────────────────────────────────────────────────────────────────────────
# features and fitting
# ─────────────────────────────────────────────────────────────────────────────
def filter_bank(g, taus):
    """[Y] annual GSAT -> [Y, 1 + K]: g and its exponential filters, each
    started in equilibrium with g[0]: m_t = m_{t-1} + a (g_t - m_{t-1})."""
    cols = [g]
    for tau in taus:
        a = 1.0 - np.exp(-1.0 / tau)
        m, _ = lfilter([a], [1.0, -(1.0 - a)], g, zi=[(1.0 - a) * g[0]])
        cols.append(m)
    return np.stack(cols, axis=1)


def features(g, taus, kind):
    B = filter_bank(g, taus)
    if kind == "pattern":
        return B[:, :1]
    if kind == "linear":
        return B
    pre = np.concatenate([B, filter_bank(g ** 2, taus)], axis=1)
    if kind == "prefilter":
        return pre
    if kind in ("path", "path+clock"):
        gmax = np.maximum.accumulate(g)
        F = [pre, filter_bank(gmax, taus), filter_bank(gmax - g, taus)]
        if kind == "path+clock":
            t = np.arange(len(g), dtype=float)
            cum = np.cumsum(g)
            F.append(np.stack([t, t ** 2, cum, cum / (t + 1.0)], axis=1))
        return np.concatenate(F, axis=1)
    return np.concatenate([B, B ** 2, B[:, :1] * B[:, 1:]], axis=1)


def suff_stats(Xs, Ys):
    """Weighted sufficient statistics of one scenario: every member gets
    1 / n_members, spread evenly over its years."""
    n = len(Xs)
    W = 0.0
    sx = sy = Sxx = Sxy = 0.0
    for X, Y in zip(Xs, Ys):
        w = 1.0 / (n * len(X))
        W += w * len(X)
        sx = sx + w * X.sum(0)
        sy = sy + w * Y.sum(0)
        Sxx = Sxx + w * X.T @ X
        Sxy = Sxy + w * X.T @ Y
    return dict(W=W, sx=sx, sy=sy, Sxx=Sxx, Sxy=Sxy)


def fit(stats, lam):
    """Ridge in standardised features from summed sufficient statistics.
    Returns (beta [F, R], intercept [R])."""
    W = sum(s["W"] for s in stats)
    sx = sum(s["sx"] for s in stats)
    sy = sum(s["sy"] for s in stats)
    mx, my = sx / W, sy / W
    Cxx = sum(s["Sxx"] for s in stats) - W * np.outer(mx, mx)
    Cxy = sum(s["Sxy"] for s in stats) - W * np.outer(mx, my)
    var = np.clip(np.diag(Cxx), 1e-12, None)
    beta = np.linalg.solve(Cxx + lam * np.diag(var), Cxy)
    return beta, my - mx @ beta


def stack_members(arrs, dtype=float):
    """[M, Y, ...] of [Y_m, ...] arrays aligned at their start (NaN past a
    member's end)."""
    Y = max(len(a) for a in arrs)
    out = np.full((len(arrs), Y) + arrs[0].shape[1:], np.nan, dtype=dtype)
    for i, a in enumerate(arrs):
        out[i, :len(a)] = a
    return out


def ens_mean(arrs):
    """Mean over members of [Y_m, ...] arrays aligned at their start (NaN past
    a member's end)."""
    return np.nanmean(stack_members(arrs), axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# data
# ─────────────────────────────────────────────────────────────────────────────
def annual(x):
    Y = x.shape[0] // MONTHS
    return x[:Y * MONTHS].reshape(Y, MONTHS, *x.shape[1:]).mean(1)


def load(model_path, scenarios, cache):
    if cache and os.path.exists(cache):
        with open(cache, "rb") as f:
            data, regions = pickle.load(f)
        missing = [s for s in scenarios if s not in data]
        if not missing:
            print(f"[data] from cache {cache}")
            return {s: data[s] for s in scenarios}, regions
    else:
        data, regions, missing = {}, None, list(scenarios)
    trajs, new_regions = load_trajectories(model_path, missing)
    regions = new_regions or regions
    for t in trajs:
        s = t["name"].split(":")[0]
        data.setdefault(s, []).append(dict(g=annual(t["u"][:, 0]), tas=annual(t["tas"])))
    if cache and trajs:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump((data, regions), f)
        print(f"[data] cached in {cache}", flush=True)
    absent = [s for s in scenarios if s not in data]
    if absent:
        print(f"[warn] no files for scenarios {absent} in {model_path}", flush=True)
    return {s: data[s] for s in scenarios if s in data}, regions


def drop_nonfinite(data, regions):
    """Drop members whose GSAT or tas is not finite anywhere; report what went."""
    for s, members in data.items():
        keep = []
        for i, m in enumerate(members):
            bad_g = ~np.isfinite(m["g"])
            bad_t = ~np.isfinite(m["tas"])
            if bad_g.any() or bad_t.any():
                cols = [regions[j] for j in np.flatnonzero(bad_t.any(0))][:6]
                print(f"[data] {s} member {i}: dropped, non-finite GSAT years "
                      f"{int(bad_g.sum())}, tas regions {cols}", flush=True)
            else:
                keep.append(m)
        if not keep:
            raise SystemExit(f"{s}: no member without non-finite values")
        data[s] = keep
    return data


@torch.no_grad()
def ssm_forced(args, data, scens, regions, ri):
    """
    Load the --ssm_run model; for every member compute, from its own GSAT
    (normalised with the run's u scaler, pathway started in 1850 in
    equilibrium, as in training with the forcing history):
      m["ssm_f"]  [Y, 1 + feat] = [u, h_u, s], the forcing features the
                  emission reads (for --nn_feats ssm);
    and return the ensemble-mean forced response in K per scenario:
      ssm     mean over --ssm_samples free-running z (process noise, z0 = 0),
              i.e. the SSM's own ensemble mean without a context;
      ssm_z0  z = 0 throughout. With a nonlinear emission the two differ
              (E[f(z)] != f(E[z])); the gap shows how much the readout leans on z.
    """
    from proto_scales.ssm_dit_model.annual_elbo_dit import load_elbo_dit_annual
    ck = args.ssm_checkpoint
    ck = int(ck) if ck not in (None, "model_out", "latest") else ck
    model, tas_sc, _, u_sc = load_elbo_dit_annual(args.ssm_run, len(regions), 1, device="cpu",
                                                  checkpoint=ck)
    ssm = model.ssm_encoder.ssm
    if ssm.reservoir_k == 0:
        raise SystemExit("--ssm_run model has no forcing pathway (reservoir_k = 0)")
    print(f"[ssm] {args.ssm_run}: emission "
          f"{'linear' if isinstance(ssm.emit_res, torch.nn.Linear) else 'MLP'} over [z, h_u, s], "
          f"z_dim {ssm.z_dim}, {ssm.reservoir_k} reservoirs per region"
          f"{', forced readout ' + str(ssm.forced_readout_hidden) if ssm.forced_readout is not None else ''}")
    taus = ssm.reservoir_efolding_years()
    print(f"[ssm] reservoir e-folding times (yr), {args.region}: "
          + ", ".join(f"{t:.0f}" for t in sorted(taus[ri].tolist()))
          + f" | max over regions {taus.max():.0f}, median of each region's slowest "
          f"{taus.max(1).values.median():.0f}", flush=True)
    um, us = float(np.ravel(u_sc.mean_)[0]), float(np.ravel(u_sc.std_)[0])
    tm = np.asarray(tas_sc.mean_).reshape(-1)
    ts = np.asarray(tas_sc.std_).reshape(-1)
    if tm.size != len(regions):
        raise SystemExit(f"--ssm_run has {tm.size} regions, the data {len(regions)}")
    S = args.ssm_samples
    out = {"ssm": {}, "ssm_z0": {}}
    for s in scens:
        free, zero = [], []
        for m in data[s]:
            u = torch.tensor((m["g"] - um) / us, dtype=torch.float32).reshape(1, -1, 1)
            f = ssm.forcing_features(u)                                   # [1, Y, F]
            m["ssm_f"] = torch.cat([u, f], -1)[0].numpy()
            Y = u.shape[1]
            z = ssm.roll_forward(torch.zeros(S, ssm.z_dim), u.expand(S, Y, 1), stochastic=True)
            free.append(ssm.emit_mean(z, u.expand(S, Y, 1), f.expand(S, Y, -1)).mean(0).numpy())
            zero.append(ssm.emit_mean(torch.zeros(1, Y, ssm.z_dim), u, f)[0].numpy())
        out["ssm"][s] = ens_mean(free) * ts + tm
        out["ssm_z0"][s] = ens_mean(zero) * ts + tm
        print(f"[ssm] {s}: forced response of {len(data[s])} members", flush=True)
    return out


def calendar(scen, Y, start):
    """Calendar years for SSPs (historical start), years since start otherwise."""
    return start + np.arange(Y) if scen.startswith("ssp") else np.arange(Y)


PERIODS = {"<2015": (None, 2015), "2015-2100": (2015, 2101),
           "2101-2200": (2101, 2201), "2201+": (2201, None)}


# ─────────────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cluster", default="IIASA", choices=list(MODEL_PATHS))
    p.add_argument("--esm", default="ACCESS-ESM1-5")
    p.add_argument("--run_dir", default=None,
                   help="Training run: its train_scenarios.txt defines the training set")
    p.add_argument("--train_scenarios", nargs="+", default=None)
    p.add_argument("--test_scenarios", nargs="+", default=["ssp126"])
    p.add_argument("--show", nargs="+", default=["ssp534-over", "ssp126"],
                   help="Scenarios to plot")
    p.add_argument("--region", default="SOO")
    p.add_argument("--taus", nargs="+", type=float,
                   default=list(np.logspace(0, 3, 13)), help="Filter timescales (yr)")
    p.add_argument("--ridges", nargs="+", type=float,
                   default=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    p.add_argument("--traj_start_year", type=int, default=1850)
    p.add_argument("--out", default=None)
    p.add_argument("--no_cache", action="store_true")
    p.add_argument("--cache", default=None,
                   help="Path of the annual-data cache (default <out>/annual_<esm>.pkl). With "
                        "a complete cache no data files are read, e.g. to run on a laptop")
    p.add_argument("--plot_kinds", nargs="+", default=["pattern", "linear", "prefilter",
                                                       "path+clock"],
                   help="Ridge fits to draw (the --nn models are always drawn)")
    g = p.add_argument_group("sequence models on the GSAT trajectory (CPU is enough)")
    g.add_argument("--nn", nargs="*", default=[], choices=list(NN_KINDS),
                   help="Also fit these, e.g. --nn gru transformer")
    g.add_argument("--nn_feats", default="auto", choices=["auto", "summary", "filters", "ssm"],
                   help="Per-year inputs: summary = path summaries (g, means, trends, max, "
                        "overshoot); filters = the prefilter features (g, g^2 and their --taus "
                        "filters), i.e. what the SSM's reservoirs provide. auto: filters for mlp, "
                        "summary for gru/transformer; ssm = the --ssm_run model's own forcing "
                        "features [u, h_u, reservoirs], fixed (needs --ssm_run)")
    g = p.add_argument_group("a trained SSM (annual_elbo_dit run) in the comparison")
    g.add_argument("--ssm_run", default=None,
                   help="Run directory (model_out or checkpoints/, y/u scalers, config.txt). Adds "
                        "its forced response from 1850 as 'ssm' (mean over --ssm_samples "
                        "free-running z) and 'ssm_z0' (z = 0), prints its reservoir timescales "
                        "for --region, and enables --nn_feats ssm")
    g.add_argument("--ssm_checkpoint", default=None,
                   help="Epoch number or model_out (default: latest epoch, else model_out)")
    g.add_argument("--ssm_samples", type=int, default=32)
    g.add_argument("--nn_seeds", type=int, default=3)
    g.add_argument("--nn_steps", type=int, default=1500)
    g.add_argument("--nn_hidden", type=int, default=64)
    g.add_argument("--nn_layers", type=int, default=2)
    g.add_argument("--nn_lr", type=float, default=3e-3)
    g.add_argument("--nn_clock", action="store_true",
                   help="Add the old DiT's start-dependent inputs (elapsed time, cumulative "
                        "integral, running mean)")
    g.add_argument("--nn_clock_feats", nargs="+", default=None, choices=["t", "cum", "mean"],
                   help="Only these clock inputs (implies --nn_clock): t = elapsed years "
                        "(calendar time), cum = cumulative GSAT integral, mean = running mean")
    g.add_argument("--nn_loso", action="store_true",
                   help="Leave-one-scenario-out table for the nn models too (one fit per "
                        "training scenario and seed: slower)")
    g.add_argument("--nn_threads", type=int, default=None, help="torch CPU threads")
    args = p.parse_args()
    if args.run_dir is None and args.ssm_run is not None:
        args.run_dir = args.ssm_run          # usually the same run: its scenarios and out dir
        print(f"[setup] --run_dir defaults to --ssm_run {args.ssm_run}", flush=True)

    if args.train_scenarios is not None:
        train = args.train_scenarios
    elif args.run_dir is not None:
        with open(os.path.join(args.run_dir, "train_scenarios.txt")) as f:
            train = [l.strip() for l in f if l.strip()]
    else:
        train = list(TRAIN_SCENARIOS)
    leak = sorted(set(train) & set(args.test_scenarios))
    if leak:
        print(f"[warn] test scenarios also in training: {leak} (in-sample test)")
    out = args.out or os.path.join(args.run_dir or ".", "linear_response")
    os.makedirs(out, exist_ok=True)
    print(f"[setup] train: {train}\n[setup] test: {args.test_scenarios}")

    scens = list(dict.fromkeys(train + args.test_scenarios + args.show))
    path = MODEL_PATHS[args.cluster].format(model=args.esm)
    cache = None if args.no_cache else (args.cache or os.path.join(out, f"annual_{args.esm}.pkl"))
    data, regions = load(path, scens, cache)
    data = drop_nonfinite(data, regions)
    # Like training (`load_data` skips scenarios without files): drop missing
    # training / plot scenarios, but a missing test scenario is an error.
    missing_test = [s for s in args.test_scenarios if s not in data]
    if missing_test:
        raise SystemExit(f"no files for test scenarios {missing_test}")
    skipped = [s for s in train if s not in data]
    if skipped:
        print(f"[warn] training scenarios without files, skipped (as in training): {skipped}",
              flush=True)
    train = [s for s in train if s in data]
    if not train:
        raise SystemExit("no training scenario has data (check --train_scenarios / the cache)")
    scens = [s for s in scens if s in data]
    if args.region not in regions:
        raise SystemExit(f"region {args.region!r} not in the data; regions: {regions}")
    ri = regions.index(args.region)
    for s in scens:
        print(f"[data] {s}: {len(data[s])} members, "
              f"{min(len(m['g']) for m in data[s])}-{max(len(m['g']) for m in data[s])} yr",
              flush=True)
    taus = np.asarray(args.taus)
    ssm_preds = ssm_forced(args, data, scens, regions, ri) if args.ssm_run else {}
    if args.nn_feats == "ssm" and not args.ssm_run:
        raise SystemExit("--nn_feats ssm needs --ssm_run")

    X = {k: {s: [features(m["g"], taus, k) for m in data[s]] for s in scens} for k in KINDS}
    T = {s: [m["tas"] for m in data[s]] for s in scens}
    target = {s: ens_mean(T[s]) for s in scens}
    stats = {k: {s: suff_stats(X[k][s], T[s]) for s in train} for k in KINDS}

    def predict(beta_b, k, s):
        beta, b = beta_b
        return ens_mean([x @ beta + b for x in X[k][s]])

    def rmse(a, b):
        return np.sqrt(np.nanmean((a - b) ** 2, axis=0))      # [R]

    # ---- leave-one-scenario-out: ridge choice + generalisation table --------
    print("[fit] leave-one-scenario-out ridge selection ...", flush=True)
    lam, loso_rows = {}, []
    for k in KINDS:
        best = None
        for l in args.ridges:
            errs = {s: rmse(predict(fit([stats[k][o] for o in train if o != s], l), k, s),
                            target[s]) for s in train}
            score = np.mean([e.mean() for e in errs.values()])
            if best is None or score < best[0]:
                best = (score, l, errs)
        lam[k] = best[1]
        for s, e in best[2].items():
            loso_rows.append(dict(scenario=s, model=k, ridge=best[1], members=len(T[s]),
                                  years=len(target[s]), rmse_region=e[ri],
                                  rmse_mean_regions=e.mean()))
    # ---- sequence models -----------------------------------------------------
    clock = tuple(args.nn_clock_feats) if args.nn_clock_feats else args.nn_clock
    clock_txt = ", ".join(clock) if isinstance(clock, tuple) else ("t, cum, mean" if clock else "none")
    nn_kw = dict(hidden=args.nn_hidden, layers=args.nn_layers, steps=args.nn_steps,
                 lr=args.nn_lr, seeds=args.nn_seeds, clock=clock,
                 threads=args.nn_threads, feats=args.nn_feats, taus=tuple(args.taus))
    nn_models = {}
    for k in args.nn:
        print(f"[nn] fitting {k} on all training scenarios "
              f"(clock inputs: {clock_txt}) ...", flush=True)
        nn_models[k] = NNResponse(kind=k, **nn_kw).fit({s: data[s] for s in train})
        if args.nn_loso:
            for s in train:
                print(f"[nn] {k} leave out {s} ({train.index(s) + 1}/{len(train)}) ...",
                      flush=True)
                m = NNResponse(kind=k, verbose=False, **nn_kw).fit(
                    {o: data[o] for o in train if o != s})
                e = rmse(m.predict(data[s]), target[s])
                loso_rows.append(dict(scenario=s, model=k, ridge=np.nan, members=len(T[s]),
                                      years=len(target[s]), rmse_region=e[ri],
                                      rmse_mean_regions=e.mean()))
    loso = pd.DataFrame(loso_rows)
    loso.to_csv(os.path.join(out, "loso.csv"), index=False)
    print(f"\n[loso] leave-one-scenario-out RMSE (K), {args.region} / mean over regions; "
          f"ridge {lam}")
    piv = loso.pivot(index="scenario", columns="model",
                     values=["rmse_region", "rmse_mean_regions"])
    print(piv.round(3).to_string())

    # ---- final fit on all training scenarios, test --------------------------
    fits = {k: fit(list(stats[k].values()), lam[k]) for k in KINDS}
    preds = {k: {s: predict(fits[k], k, s) for s in scens} for k in KINDS}
    for k, m in nn_models.items():
        t0 = time.time()
        preds[k] = {s: m.predict(data[s]) for s in scens}
        print(f"[nn] {k}: predicted {len(scens)} scenarios ({time.time() - t0:.0f} s)", flush=True)
    preds.update(ssm_preds)
    methods = list(KINDS) + list(nn_models) + list(ssm_preds)
    rows = []
    for s in args.test_scenarios:
        yrs = calendar(s, len(target[s]), args.traj_start_year)
        for k in methods:
            d = preds[k][s] - target[s]
            for name, (lo, hi) in PERIODS.items():
                sel = np.ones_like(yrs, bool)
                if lo is not None:
                    sel &= yrs >= lo
                if hi is not None:
                    sel &= yrs < hi
                if not sel.any():
                    continue
                bias = np.nanmean(d[sel], 0)
                r = np.sqrt(np.nanmean(d[sel] ** 2, 0))
                for j, reg in enumerate(regions):
                    rows.append(dict(scenario=s, model=k, period=name, region=reg,
                                     bias=bias[j], rmse=r[j]))
    test = pd.DataFrame(rows)
    test.to_csv(os.path.join(out, "test_errors.csv"), index=False)
    for s in args.test_scenarios:
        t = test[test.scenario == s]
        print(f"\n[test] {s}: ensemble mean of {len(T[s])} members")
        print(f"  {args.region} bias (K):")
        order = [q for q in PERIODS if q in set(t.period)]
        print(t[t.region == args.region].pivot(index="period", columns="model", values="bias")
              .reindex(order).round(3).to_string())
        print("  median over regions of |bias| (K):")
        print(t.assign(abias=t.bias.abs()).groupby(["period", "model"]).abias.median()
              .unstack().reindex(order).round(3).to_string())
        worst = (t[(t.model == "linear")].assign(abias=t.bias.abs())
                 .groupby("region").abias.max().sort_values(ascending=False).head(8))
        print("  regions with the largest |bias| (linear, any period): "
              + ", ".join(f"{r} {v:.2f}" for r, v in worst.items()))

    np.savez(os.path.join(out, "predictions.npz"),
             regions=np.array(regions), **{f"{k}__{s}": preds[k][s] for k in methods for s in scens},
             **{f"esm__{s}": target[s] for s in scens},
             **{f"esmm__{s}": stack_members(T[s], np.float32) for s in scens},
             **{f"gsat__{s}": ens_mean([m["g"] for m in data[s]]) for s in scens})

    # ---- plot ---------------------------------------------------------------
    print("[plot] ...", flush=True)
    show = [s for s in args.show if s in scens]
    fig, axs = plt.subplots(2, len(show) + 1, figsize=(6 * (len(show) + 1), 7),
                            gridspec_kw=dict(height_ratios=[3, 2]), squeeze=False)
    for c, s in enumerate(show):
        yrs = calendar(s, len(target[s]), args.traj_start_year)
        g = ens_mean([m["g"] for m in data[s]])
        tag = "test" if s in args.test_scenarios else ("train" if s in train else "")
        ax, axd = axs[0, c], axs[1, c]
        ax.plot(yrs, g, color="tab:green", lw=1.2, label="GSAT")
        ax.plot(yrs, target[s][:, ri], color="tab:red", lw=1.3, label="ESM")
        for k in [k for k in methods
                  if k in args.plot_kinds or k in nn_models or k in ssm_preds]:
            ax.plot(yrs, preds[k][s][:, ri], label=k, **STYLE[k])
            axd.plot(yrs, preds[k][s][:, ri] - target[s][:, ri], **STYLE[k])
        axd.axhline(0, color="tab:red", lw=0.8)
        ax.set_title(f"{s} ({tag}, {len(T[s])} members) | {args.region}", fontsize=10)
        axd.set_ylabel("minus ESM [K]")
        ax.set_ylabel("Δ tas [K]")
        axd.set_xlabel("year")
        ax.legend(fontsize=8)
        for a in (ax, axd):
            a.grid(alpha=0.3)

    # step responses: GSAT held at 0 for 50 yr, then a step of size A
    Y0, Y1 = 50, 500
    yrs = np.arange(Y1) - Y0
    for row, ks in enumerate((("linear", "prefilter"), ("quadratic", "path"))):
        ax = axs[row, -1]
        for k in ks:
            beta, b = fits[k]
            base = features(np.zeros(Y1), taus, k) @ beta[:, ri] + b[ri]
            steps = ((1.0, "-"),) if k == "linear" else ((1.0, "-"), (2.0, "--"), (4.0, ":"))
            for A, ls in steps:
                g = np.where(np.arange(Y1) >= Y0, A, 0.0)
                ax.plot(yrs, (features(g, taus, k) @ beta[:, ri] + b[ri] - base) / A,
                        ls=ls, color=STYLE[k]["color"], label=f"{k}: {A:g} K step / {A:g}")
        ax.set_title(f"{' / '.join(ks)}: {args.region} response to a GSAT step, per K",
                     fontsize=10)
        ax.set_xlabel("years after step")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path_png = os.path.join(out, f"response_{args.region}.png")
    fig.savefig(path_png, dpi=130)
    print(f"\n[out] {out}: loso.csv, test_errors.csv, predictions.npz, "
          f"{os.path.basename(path_png)}")


if __name__ == "__main__":
    main()
