"""
Prefilter + MLP: can a nonlinear function of filtered GSAT history, fitted on
the DiT training scenarios, predict a held-out scenario in every region?

No SSM, no DiT: per year, the input is g, g^2 and their exponential filters
(1-1000 yr, started in equilibrium; `gsat_history_nn.filter_features`), the
output all regional tas of that year. This is the structure of the SSM's
forced readout (filters = reservoirs / warming integrators, then a nonlinear
readout) with nothing else around it. If it gets a region right on the
held-out scenario, the GSAT history carries the information and the SSM (or
its training) loses it; if it fails too, the training scenarios do not
constrain that region's response (coverage), or GSAT alone is not enough.

Models (`--models`):
    linear      ridge on g and its filters (a linear response, any
                sum-of-exponentials kernel)
    prefilter   ridge on g, g^2 and their filters
    mlp         pointwise MLP on the prefilter features (`--hidden`,
                `--layers`, averaged over `--seeds`)
    mlp_cum     the same + the cumulative GSAT integral (a clock-like input:
                good on SSPs, suspicious for overshoot scenarios)
    transformer causal Transformer over yearly GSAT path summaries (g, 10-yr
                mean, 10/50-yr trends, running max, overshoot depth;
                `gsat_history_nn.summary_features`), as in eval_linear_response
    transformer_cum  the same + the cumulative GSAT integral / 100
    mlp_t, transformer_t  + elapsed years / 100 since the trajectory start (a
                calendar for SSPs, which all start in 1850; for the idealised
                runs the years since the start of their piControl part): the
                old ScalesMesh DiT's elapsed-time feature, a possible aerosol
                proxy
All fitted on every member of every training scenario, each scenario the
same total weight; the MLP stops early on one held-out member per scenario.

Data: annual means of the local CSVs (`--data_root/<esm>`), cached in
`--cache_dir`. Training scenarios: `train_annual_elbo_dit.TRAIN_SCENARIOS`,
with `--add_data` / `--rm_data` as in the training script.

Run from proto_scales/.. (the repo root), CPU only:

    python -m proto_scales.ssm_dit_model.prefilter_mlp.run_prefilter_mlp \
        --test ssp126 --tag ho_ssp126
    python -m proto_scales.ssm_dit_model.prefilter_mlp.run_prefilter_mlp \
        --test ssp126 --add_data ssp126 --tag in_ssp126

Outputs (results/<tag>/):
    sustained_bias.csv     per scenario (train: in-sample fit, test: held
                           out), region and model: max |30-yr running mean| of
                           the ensemble-mean bias, signed; noise floor of the
                           ESM ensemble mean (split-half, or pooled from the
                           other scenarios' members below --min_members)
    summary.txt            what is printed at the end
    bias_bars_<test>.png   all regions, sustained bias per model, noise floor
    bias_grid_<test>.png   all regions, 30-yr running-mean bias over time
    regions_<test>.png     all regions, ESM ensemble mean and the models
    predictions.npz        same layout as eval_linear_response, so
                           classify_regions --heldout results/ho_ssp126
                           --insample results/in_ssp126 --model mlp works
"""

import argparse
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from proto_scales.ssm_dit_model.classify_regions import (
    noise_floor, pooled_floor, pseudo_single_members, sustained_bias)
from proto_scales.ssm_dit_model.eval_linear_response import (
    calendar, drop_nonfinite, ens_mean, features, fit, load, stack_members, suff_stats)
from proto_scales.ssm_dit_model.gsat_history_nn import DEFAULT_TAUS, NNResponse

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = "/Users/vkain/data_models/data/scales_cmip6"
START = 1850
STYLE = {"esm": dict(color="k", lw=1.4),
         "linear": dict(color="tab:blue", lw=1.0, ls="--"),
         "prefilter": dict(color="tab:orange", lw=1.2, ls="-."),
         "mlp": dict(color="tab:red", lw=1.5),
         "mlp_cum": dict(color="tab:purple", lw=1.2, ls=":"),
         "transformer": dict(color="tab:green", lw=1.3, ls="--"),
         "transformer_cum": dict(color="tab:cyan", lw=1.5),
         "mlp_t": dict(color="tab:olive", lw=1.2, ls="--"),
         "transformer_t": dict(color="tab:blue", lw=1.6),
         "ssm": dict(color="tab:brown", lw=1.6),
         "ssm_z0": dict(color="tab:brown", lw=1.0, ls=":")}
# name -> (NNResponse kind, clock inputs)
NN_MODELS = {"mlp": ("mlp", False), "mlp_cum": ("mlp", ("cum",)),
             "transformer": ("transformer", False), "transformer_cum": ("transformer", ("cum",)),
             "mlp_t": ("mlp", ("t",)), "transformer_t": ("transformer", ("t",))}


def train_scenarios(add, rm):
    from proto_scales.train_annual_elbo_dit import TRAIN_SCENARIOS
    out = list(TRAIN_SCENARIOS) + [s for s in add if s not in TRAIN_SCENARIOS]
    return [s for s in out if s not in rm]


def running_mean(d, w):
    k = np.ones(w) / w
    return np.stack([np.convolve(d[:, j], k, mode="valid") for j in range(d.shape[1])], 1)


def fit_models(args, data):
    """{name: callable(members) -> ensemble-mean prediction [Y, R]}."""
    models = {}
    for kind in ("linear", "prefilter"):
        if kind not in args.models:
            continue
        stats = [suff_stats([features(m["g"], args.taus, kind) for m in ms],
                            [m["tas"] for m in ms]) for ms in data.values()]
        beta, b0 = fit(stats, args.ridge_lam)
        models[kind] = (lambda ms, s=None, beta=beta, b0=b0, kind=kind:
                        ens_mean([features(m["g"], args.taus, kind) @ beta + b0 for m in ms]))
        print(f"[fit] {kind}: ridge {args.ridge_lam}", flush=True)
    for name, (kind, clock) in NN_MODELS.items():
        if name not in args.models:
            continue
        t0 = time.time()
        tf = kind == "transformer"
        nn = NNResponse(kind=kind, hidden=args.hidden, layers=args.layers,
                        steps=args.tf_steps if tf else args.steps, lr=args.lr,
                        batch=args.batch, seeds=args.tf_seeds if tf else args.seeds,
                        clock=clock, taus=args.taus, threads=args.threads,
                        log_every=args.log_every)
        nn.fit(data)
        models[name] = lambda ms, s=None, nn=nn: nn.predict(ms)
        print(f"[fit] {name}: {time.time() - t0:.0f} s", flush=True)
    return models


def region_grid(n):
    nc = int(np.ceil(np.sqrt(n * 1.6)))
    return int(np.ceil(n / nc)), nc


def plot_bars(path, regions, sb, floor, thr, title):
    names = list(sb)
    key = "mlp" if "mlp" in sb else names[-1]
    order = np.argsort(-np.abs(sb[key]))
    x = np.arange(len(regions))
    fig, ax = plt.subplots(figsize=(max(12, 0.28 * len(regions)), 4.5))
    lim = np.maximum(thr, floor[order])
    ax.fill_between(x, -lim, lim, step="mid", color="0.88", label=f"max({thr} K, noise floor)")
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        ax.bar(x - 0.4 + (i + 0.5) * w, sb[n][order], w, color=STYLE[n]["color"], label=n)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [regions[i] for i in order], rotation=90, fontsize=7)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylabel("sustained bias (K)\nmax |30-yr mean|, signed")
    ax.set_title(title + f" (sorted by |{key}|)")
    ax.legend(fontsize=8, ncol=len(names) + 1, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_grid(path, regions, years, curves, esm, floor, window, kind, title):
    nr, nc = region_grid(len(regions))
    fig, axs = plt.subplots(nr, nc, figsize=(2.3 * nc, 1.7 * nr), sharex=True)
    axs = axs.ravel()
    yr_rm = years[window - 1:] - (window - 1) / 2
    for j, r in enumerate(regions):
        ax = axs[j]
        if kind == "bias":
            ax.axhspan(-floor[j], floor[j], color="0.88", lw=0)
            ax.axhline(0, color="k", lw=0.5)
            for n, p in curves.items():
                ax.plot(yr_rm, running_mean(p[:, j:j + 1] - esm[:, j:j + 1], window)[:, 0],
                        **STYLE[n])
        else:
            ax.plot(years, esm[:, j], **STYLE["esm"])
            for n, p in curves.items():
                ax.plot(years, p[:, j], **STYLE[n])
        ax.set_title(r, fontsize=8, pad=2)
        ax.tick_params(labelsize=6)
    for ax in axs[len(regions):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], **STYLE[n]) for n in (["esm"] if kind != "bias" else []) + list(curves)]
    labels = (["ESM"] if kind != "bias" else []) + list(curves)
    fig.legend(handles, labels, loc="lower right", ncol=len(labels), fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def evaluate(args, data, regions, train, models, out):
    """Score `models` ({name: f(members, scenario) -> ensemble mean [Y, R]}) on the
    training and --test scenarios: sustained_bias.csv, predictions.npz,
    summary.txt and the plots for the test scenarios, in `out`."""
    rng = np.random.default_rng(0)
    # pseudo single members of the well-sampled scenarios, for the noise floor
    # of scenarios with fewer than --min_members members (as in classify_regions)
    devs = []
    for s, ms in data.items():
        if len(ms) >= args.min_members:
            d = pseudo_single_members(stack_members([m["tas"] for m in ms]))
            if s.startswith("ssp"):
                d = d[:, calendar(s, d.shape[1], START) >= args.from_year]
            devs += list(d)
    rows, preds, esm_mean, curves_test = [], {}, {}, {}
    for s in list(dict.fromkeys(train + args.test)):
        ms = data[s]
        e = ens_mean([m["tas"] for m in ms])
        esm_mean[s] = e
        memb = stack_members([m["tas"] for m in ms])
        if len(ms) >= args.min_members or not devs:
            floor = noise_floor(memb, s, args.window, args.from_year, START, args.n_splits,
                                args.noise_q, rng)
        else:
            L = len(e) if not s.startswith("ssp") else int(
                (calendar(s, len(e), START) >= args.from_year).sum())
            floor = pooled_floor(devs, len(ms), L, args.window, args.noise_q, rng)
        role = "test" if s in args.test else "train"
        pr = {n: f(ms, s) for n, f in models.items()}
        for n, v in pr.items():
            preds[f"{n}__{s}"] = v.astype(np.float32)
            sb = sustained_bias(v, e, s, args.window, args.from_year, START)
            rows += [dict(scenario=s, role=role, region=r, model=n, sustained_bias=sb[j],
                          noise_floor=floor[j], members=len(ms)) for j, r in enumerate(regions)]
        if role == "test":
            curves_test[s] = (pr, floor)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "sustained_bias.csv"), index=False)
    np.savez(os.path.join(out, "predictions.npz"), regions=np.array(regions), **preds,
             **{f"esm__{s}": v.astype(np.float32) for s, v in esm_mean.items()},
             **{f"esmm__{s}": stack_members([m["tas"] for m in data[s]]).astype(np.float32)
                for s in args.test},
             **{f"gsat__{s}": ens_mean([m["g"] for m in data[s]]) for s in esm_mean})

    df["abs"] = df.sustained_bias.abs()
    df["fails"] = df["abs"] > np.maximum(args.thr, df.noise_floor)
    lines = [f"train: {train}", f"test: {args.test}", f"models: {list(models)}",
             f"sustained bias = max |{args.window}-yr running mean of ensemble-mean bias| "
             f"(SSPs from {args.from_year}); a region fails if above max({args.thr} K, "
             f"q{args.noise_q} split-half noise floor)", ""]
    summ = df.groupby(["role", "scenario", "model"]).agg(
        median_abs=("abs", "median"), max_abs=("abs", "max"), n_fail=("fails", "sum"))
    lines.append(summ.unstack("model").round(3).to_string())
    for s in args.test:
        lines.append(f"\n{s}: failing regions per model (sustained bias K, noise floor K)")
        for n in models:
            d = df[(df.scenario == s) & (df.model == n) & df.fails].sort_values("abs", ascending=False)
            lines.append(f"  {n:9s} {len(d):2d}: " + ", ".join(
                f"{r.region} {r.sustained_bias:+.2f}" for r in d.itertuples()))
        piv = df[df.scenario == s].pivot(index="region", columns="model", values="sustained_bias")
        piv["noise_floor"] = df[df.scenario == s].groupby("region").noise_floor.first()
        lines.append(f"\n{s}: all regions (signed sustained bias K)\n" + piv.round(3).to_string())
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(" ".join(sys.argv) + "\n\n" + text + "\n")

    for s, (pr, floor) in curves_test.items():
        sb = {n: df[(df.scenario == s) & (df.model == n)].set_index("region")
              .loc[regions, "sustained_bias"].to_numpy() for n in pr}
        years = calendar(s, len(esm_mean[s]), START)
        title = f"{args.esm} {s} ({'in training' if s in train else 'held out'})"
        plot_bars(os.path.join(out, f"bias_bars_{s}.png"), regions, sb, floor, args.thr, title)
        plot_grid(os.path.join(out, f"bias_grid_{s}.png"), regions, years, pr, esm_mean[s],
                  floor, args.window, "bias",
                  title + f": {args.window}-yr running mean of model - ESM (K), grey = noise floor")
        plot_grid(os.path.join(out, f"regions_{s}.png"), regions, years, pr, esm_mean[s],
                  floor, args.window, "tas", title + ": tas anomaly (K), ensemble means")
    print(f"\n[out] {out}: sustained_bias.csv, summary.txt, predictions.npz, "
          f"bias_bars/bias_grid/regions_<test>.png")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data_root", default=DATA_ROOT)
    p.add_argument("--esm", default="ACCESS-ESM1-5")
    p.add_argument("--test", nargs="+", default=["ssp126"])
    p.add_argument("--add_data", nargs="+", default=[])
    p.add_argument("--rm_data", nargs="+", default=[])
    p.add_argument("--max_members", type=int, default=None,
                   help="at most this many members per training scenario (speed)")
    p.add_argument("--models", nargs="+", default=["linear", "prefilter", "mlp"],
                   choices=["linear", "prefilter"] + list(NN_MODELS))
    p.add_argument("--taus", nargs="+", type=float, default=list(DEFAULT_TAUS))
    p.add_argument("--ridge_lam", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--tf_steps", type=int, default=1500, help="steps for the transformers")
    p.add_argument("--tf_seeds", type=int, default=3, help="seeds for the transformers")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--log_every", type=int, default=250)
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--from_year", type=int, default=2015,
                   help="SSPs: sustained bias from this year (the historical part is shared)")
    p.add_argument("--thr", type=float, default=0.1)
    p.add_argument("--n_splits", type=int, default=50)
    p.add_argument("--min_members", type=int, default=4,
                   help="fewer members: noise floor pooled from the other scenarios' members")
    p.add_argument("--noise_q", type=float, default=0.9)
    p.add_argument("--cache_dir", default=os.path.join(HERE, "cache"))
    p.add_argument("--tag", default=None, help="results/<tag>; default from the test scenarios")
    args = p.parse_args()

    train = train_scenarios(args.add_data, args.rm_data)
    tag = args.tag or ("in_" if set(args.test) & set(train) else "ho_") + "_".join(args.test)
    out = os.path.join(HERE, "results", tag)
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(args.cache_dir, f"annual_{args.esm}.pkl")
    data, regions = load(os.path.join(args.data_root, args.esm),
                         list(dict.fromkeys(train + args.test)), cache)
    data = drop_nonfinite(data, regions)
    train = [s for s in train if s in data]
    print(f"[setup] train ({len(train)}): {train}\n[setup] test: {args.test}\n[out] {out}")
    fit_data = {s: data[s][:args.max_members] for s in train}
    for s, ms in data.items():
        print(f"[data] {s}: {len(ms)} members ({len(fit_data.get(s, ms))} used), "
              f"{len(ms[0]['g'])} yr")

    models = fit_models(args, fit_data)

    evaluate(args, data, regions, train, models, out)


if __name__ == "__main__":
    main()
