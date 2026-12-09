"""
Ensemble-mean bias of an `eval_elbo_dit_bias` run: averages every curve
(ESM, SSM emit, DiT free, DiT tf, ...) over the members (trajectories) of each
scenario and start year, and scores it like prefilter_mlp/FINDINGS.md.

Called at the end of eval_elbo_dit_bias; runs on its own on an existing output
directory (needs bias.npz and the region_bias_*.csv files next to it):

    python -m proto_scales.ssm_dit_model.ens_mean_bias --eval_dir <run>/eval_bias_latest

Per scenario, start year and variable it writes to the same directory:
    ensmean_<var>_<scen>_<S>.csv   per region and curve: sustained bias and
                                   mean bias over years 51+, plus the noise floor
    ensmean_<var>_<scen>_<S>_<target>.png   ensemble-mean curves and bias
    ensmean_summary.txt            failing regions per curve
Sustained bias = signed max |`window`-yr running mean of (ensemble mean model -
ensemble mean ESM)|, SSP years from --from_year. Noise floor = q`noise_q` of
the same statistic for the split-half difference of the ESM members (0 with
one member). A region fails if |sustained bias| > max(thr, floor); thr only for
tas (K), pr uses the floor alone.

The DiT/SSM curves of each member are conditioned on that member's own history
(z read from its context), so the ensemble mean averages over the members'
initial states as well as over the --n_samples.
"""

import argparse
import glob
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from proto_scales.ssm_dit_model.classify_regions import noise_floor, sustained_bias

UNITS = {"tas": "K", "pr": "pr units"}


def _running(d, w):
    w = min(w, len(d))
    k = np.ones(w) / w
    return np.convolve(d, k, mode="valid"), w


def _plot(years, curves, esm, window, title, ylab, path):
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(years, esm, "k", lw=1.5, label="ESM")
    for k, a in curves.items():
        ax[0].plot(years, a, lw=1, label=k)
        rm, w = _running(a - esm, window)
        ax[1].plot(years[w - 1:], rm, lw=1.2, label=k)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel(ylab)
    ax[1].set_ylabel(f"{window}-yr running mean, model - ESM")
    ax[0].legend(fontsize=8)
    ax[0].set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def group_members(saved):
    """{(scen, S): {"years": [Y], v: {curve: [M, Y, R]}}} from bias.npz keys
    `<i>_<scen>_<S>/<var>/<curve>` (sample arrays skipped)."""
    raw = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    years = {}
    for key in saved:
        parts = key.split("/")
        m = re.match(r"^\d+_(.+)_(\d+)$", parts[0])
        if not m:
            continue
        g = (m.group(1), int(m.group(2)))
        if parts[1] == "years":
            y = np.asarray(saved[key])
            years[g] = y if g not in years or len(y) < len(years[g]) else years[g]
        elif len(parts) == 3 and not parts[2].endswith("_samples"):
            raw[g][parts[1]][parts[2]].append(np.asarray(saved[key]))
    out = {}
    for g, vs in raw.items():
        L = len(years[g])
        out[g] = {"years": years[g]}
        for v, cs in vs.items():
            out[g][v] = {c: np.stack([a[:L] for a in arrs]) for c, arrs in cs.items()}
    return out


def ensemble_mean_bias(saved, regions, out_dir, window=30, from_year=2015, thr=0.1,
                       n_splits=50, noise_q=0.9, plot_regions=("SOO", "BOB"), top=15,
                       seed=0):
    regions = list(regions)
    rng = np.random.default_rng(seed)
    lines = [f"ensemble means over members; sustained bias = signed max |{window}-yr "
             f"running mean of the ensemble-mean bias| (SSPs from {from_year}); fails if "
             f"above max(thr, q{noise_q} split-half floor), thr {thr} K for tas, 0 for pr"]
    for (scen, S), g in sorted(group_members(saved).items()):
        years = g["years"]
        for v in UNITS:
            if v not in g or "esm" not in g[v]:
                continue
            memb = g[v]["esm"]                                    # [M, Y, R]
            M = memb.shape[0]
            esm = memb.mean(0)
            curves = {c: a.mean(0) for c, a in g[v].items() if c != "esm"}
            if not curves:
                continue
            floor = noise_floor(memb, scen, window, from_year, S, n_splits, noise_q, rng)
            t = thr if v == "tas" else 0.0
            late = slice(min(50, len(years) - 1), None)
            df = pd.DataFrame(index=pd.Index(regions, name="region"))
            for c, a in curves.items():
                df[f"{c} | sustained"] = sustained_bias(a, esm, scen, window, from_year, S)
                df[f"{c} | 51+"] = (a - esm)[late].mean(0)
            df["noise_floor"] = floor
            df.to_csv(os.path.join(out_dir, f"ensmean_{v}_{scen}_{S}.csv"))

            lines.append(f"\n=== {scen} start {S} | {v} [{UNITS[v]}] | {M} members, "
                         f"years {years[0]}-{years[-1]} ===")
            lines.append(f"{'curve':18s} {'median|sb|':>10s} {'max|sb|':>8s} {'n_fail':>6s}  "
                         "failing regions (sustained bias)")
            lim = np.maximum(t, floor)
            for c in curves:
                sb = df[f"{c} | sustained"].to_numpy()
                bad = np.argsort(-np.abs(sb))
                bad = [j for j in bad if abs(sb[j]) > lim[j]]
                lines.append(f"{c:18s} {np.median(np.abs(sb)):10.3f} {np.abs(sb).max():8.3f} "
                             f"{len(bad):6d}  " + ", ".join(f"{regions[j]} {sb[j]:+.2f}"
                                                           for j in bad[:top]))
            key = "DiT free | sustained"
            key = key if key in df else f"{next(iter(curves))} | sustained"
            show = df.reindex(df[key].abs().sort_values(ascending=False).index).head(top)
            lines.append(f"top {top} regions by |{key}|:\n"
                         + show.round(3).to_string())

            for tgt in ["mean"] + [r for r in plot_regions if r in regions]:
                sel = (lambda a: a.mean(-1)) if tgt == "mean" else (
                    lambda a, j=regions.index(tgt): a[:, j])
                _plot(years, {c: sel(a) for c, a in curves.items()}, sel(esm), window,
                      f"{scen} | {v} | start {S} | ensemble mean of {M} members | "
                      f"{'unweighted regional mean' if tgt == 'mean' else 'region ' + tgt}",
                      f"{v} [{UNITS[v]}]",
                      os.path.join(out_dir, f"ensmean_{v}_{scen}_{S}_{tgt}.png"))
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(out_dir, "ensmean_summary.txt"), "w") as f:
        f.write(text + "\n")
    print(f"\nwrote ensmean_summary.txt + ensmean_*.csv/png to {out_dir}")


def regions_from_csv(eval_dir):
    fs = sorted(glob.glob(os.path.join(eval_dir, "region_bias_*.csv")))
    if not fs:
        raise SystemExit(f"no regions in bias.npz and no region_bias_*.csv in {eval_dir}")
    return list(pd.read_csv(fs[0])["region"])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--eval_dir", required=True, help="eval_elbo_dit_bias output directory")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--from_year", type=int, default=2015)
    p.add_argument("--thr", type=float, default=0.1)
    p.add_argument("--n_splits", type=int, default=50)
    p.add_argument("--noise_q", type=float, default=0.9)
    p.add_argument("--regions", nargs="+", default=["SOO", "BOB"], help="regions to plot")
    p.add_argument("--top", type=int, default=15)
    args = p.parse_args()
    saved = dict(np.load(os.path.join(args.eval_dir, "bias.npz"), allow_pickle=False))
    regions = list(saved.pop("regions")) if "regions" in saved else regions_from_csv(args.eval_dir)
    ensemble_mean_bias(saved, regions, args.eval_dir, args.window, args.from_year, args.thr,
                       args.n_splits, args.noise_q, args.regions, args.top)


if __name__ == "__main__":
    main()
