"""
Which regions can a GSAT-only emulator get right in a held-out scenario?

Compares two `eval_linear_response` runs on the same data:
  --heldout   test scenario (e.g. ssp126) NOT in training
  --insample  the same test scenario added to training
both with the sequence model to judge (default: --nn transformer
--nn_clock_feats cum), and ideally --ssm_run in the held-out run.

Error measure, per region and scenario: the largest |30-yr running mean| of
(ensemble-mean prediction - ESM ensemble mean) over the trajectory (from
--from_year for SSPs). The running mean removes year-to-year noise and short
volcanic spikes; what remains is a sustained bias.

Noise floor: the ESM ensemble mean itself carries internal variability, and the
max over all 30-yr windows picks its extremes. Per region and scenario the floor
is the --noise_q quantile of the same statistic applied to split-half noise
((mean of half A - mean of half B)/2, rescaled to the variance of the full
ensemble mean) over --n_splits random splits of the ESM members (needs esmm__
arrays in predictions.npz, written by eval_linear_response since 2026-12-07).
Scenarios with fewer than --min_members members (e.g. flat10-*, one member)
get the floor from pseudo single members of the other scenarios (member minus
ensemble mean, rescaled), pooled, divided by sqrt(M).
A region/scenario "fits" if |bias| <= max(thr, floor).

Classes (threshold --thr, default 0.1 K):
  ok        the SSM (or, without --ssm_run, the judged model) is within thr
            on the held-out scenario
  ssm       the SSM misses it, but the judged GSAT-history model gets it
            held out: GSAT carries the information, the SSM does not use it
            (SOO before the forced readout)
  coverage  held out the judged model misses it, but in-sample it fits the
            test scenario AND still fits every training scenario it fitted in
            the held-out run: a scenario like the test one in training fixes it
  ceiling   in-sample it either still misses the test scenario, or fitting it
            breaks a scenario that the held-out run fitted (BOB: ssp126 in,
            ssp534-over 0.1-0.15 K too cold): GSAT history cannot tell the
            scenarios apart there; only another forcing input could help
Ceiling needs a clear miss: more than --margin above the threshold, and for a
broken scenario also more than --margin worse than in the held-out run.
Training scenarios the held-out run itself misses (underfit, not caused by the
test scenario) are reported (columns underfit_*) but do not decide the class.

Run (from the repo root), e.g.
    python -m proto_scales.ssm_dit_model.classify_regions \
        --heldout out_heldout --insample out_insample --test ssp126

Writes region_classes.csv and region_classes.png (map + sorted bars) to --out
(default: --heldout).
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from proto_scales.ssm_dit_model.eval_linear_response import calendar

COLORS = {"ok": "#9ecae1", "ssm": "#fdae6b", "coverage": "#fdd835", "ceiling": "#d62728"}
ORDER = ("ok", "ssm", "coverage", "ceiling")


def load_npz(d):
    path = os.path.join(d, "predictions.npz")
    if not os.path.exists(path):
        raise SystemExit(f"no predictions.npz in {d}")
    z = np.load(path, allow_pickle=False)
    regions = [str(r) for r in z["regions"]]
    preds, esm, memb = {}, {}, {}
    for k in z.files:
        if k.startswith("esm__"):
            esm[k[5:]] = z[k]
        elif k.startswith("esmm__"):
            memb[k[6:]] = z[k]
        elif "__" in k and not k.startswith("gsat__"):
            m, s = k.split("__", 1)
            preds.setdefault(m, {})[s] = z[k]
    return regions, preds, esm, memb


def pseudo_single_members(members):
    """[M, Y, R] deviations from the ensemble mean, rescaled to single-member
    variance: realisations of one member's internal variability."""
    M = members.shape[0]
    return (members - np.nanmean(members, 0)) * np.sqrt(M / (M - 1))


def pooled_floor(devs, n, length, window, q, rng, n_draws=200):
    """[R] q-quantile of |sustained bias| of the internal-variability noise of an
    n-member mean over `length` years, from pseudo single members `devs` (list
    of [Y, R], other scenarios). Longer series: random `length`-yr stretches."""
    vals = []
    for _ in range(n_draws):
        d = devs[rng.integers(len(devs))]
        d = d[~np.isnan(d).any(1)]
        if len(d) > length:
            i = rng.integers(len(d) - length + 1)
            d = d[i:i + length]
        w = min(window, len(d))
        k = np.ones(w) / w
        rm = np.stack([np.convolve(d[:, j], k, mode="valid") for j in range(d.shape[1])], 1)
        vals.append(np.abs(rm).max(0))
    return np.quantile(np.stack(vals), q, axis=0) / np.sqrt(n)


def noise_floor(members, scen, window, from_year, start, n_splits, q, rng):
    """[R] q-quantile of |sustained bias| of split-half noise of the ensemble mean."""
    M = members.shape[0]
    if M < 2:
        return np.zeros(members.shape[-1])
    a = M // 2
    scale = np.sqrt((1.0 / M) / (1.0 / a + 1.0 / (M - a)))
    zero = np.zeros(members.shape[1:])
    vals = []
    for _ in range(n_splits):
        p = rng.permutation(M)
        d = scale * (np.nanmean(members[p[:a]], 0) - np.nanmean(members[p[a:]], 0))
        vals.append(np.abs(sustained_bias(np.nan_to_num(d), zero, scen, window, from_year, start)))
    return np.quantile(np.stack(vals), q, axis=0)


NONSSP_FROM = 0                         # set from --nonssp_from in main


def sustained_bias(pred, esm, scen, window, from_year, start):
    """[R] max over time of |running mean of (pred - esm)| (signed value kept)."""
    d = pred - esm                                             # [Y, R]
    yrs = calendar(scen, len(d), start)
    if scen.startswith("ssp") and from_year is not None:
        d = d[yrs >= from_year]
    elif not scen.startswith("ssp"):
        d = d[NONSSP_FROM:]
    w = min(window, len(d))
    k = np.ones(w) / w
    rm = np.stack([np.convolve(d[:, j], k, mode="valid") for j in range(d.shape[1])], 1)
    i = np.abs(rm).argmax(0)
    return rm[i, np.arange(rm.shape[1])]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--heldout", required=True, help="eval_linear_response --out, test held out")
    p.add_argument("--insample", required=True, help="eval_linear_response --out, test in training")
    p.add_argument("--test", nargs="+", default=["ssp126"])
    p.add_argument("--model", default="transformer",
                   help="The GSAT-history model judged (a key in predictions.npz)")
    p.add_argument("--thr", type=float, default=0.1, help="K")
    p.add_argument("--window", type=int, default=30, help="Running mean, years")
    p.add_argument("--from_year", type=int, default=1850,
                   help="SSPs: only from this calendar year (e.g. 2015 to ignore the historical)")
    p.add_argument("--traj_start_year", type=int, default=1850)
    p.add_argument("--noise_q", type=float, default=0.9,
                   help="Quantile of the split-half noise statistic used as floor")
    p.add_argument("--n_splits", type=int, default=50)
    p.add_argument("--min_members", type=int, default=4,
                   help="Scenarios with fewer ESM members get the noise floor from the "
                        "member spread of the others (pooled, scaled by 1/sqrt(M))")
    p.add_argument("--nonssp_from", type=int, default=0,
                   help="Non-SSP scenarios: only from this many years after the start "
                        "(e.g. the branch point of flat10-cdr/-zec, where the shared "
                        "flat10 part is in-sample via the other branch)")
    p.add_argument("--margin", type=float, default=0.03,
                   help="K. Ceiling only if the in-sample miss exceeds the threshold by more "
                        "than this, and a broken scenario got worse by more than this "
                        "(the two runs are separate trainings: avoids flips at the threshold)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or args.heldout

    reg_h, pred_h, esm_h, mem_h = load_npz(args.heldout)
    reg_i, pred_i, esm_i, mem_i = load_npz(args.insample)
    if reg_h != reg_i:
        raise SystemExit("the two runs have different regions")
    regions = reg_h
    for name, pr in (("held-out", pred_h), ("in-sample", pred_i)):
        if args.model not in pr:
            raise SystemExit(f"{args.model!r} not in the {name} run; it has {sorted(pr)}")
    test = [s for s in args.test if s in esm_h and s in esm_i]
    if not test:
        raise SystemExit(f"test scenarios {args.test} not in both runs")
    has_ssm = "ssm" in pred_h

    def sb(pr, esm, s):
        return sustained_bias(pr[s], esm[s], s, args.window, args.from_year,
                              args.traj_start_year)

    global NONSSP_FROM
    NONSSP_FROM = args.nonssp_from
    rng = np.random.default_rng(0)
    floors = {}
    allm = {s: (mem_h.get(s, mem_i.get(s))) for s in sorted(set(esm_h) | set(esm_i))}
    devs = []                                                  # pseudo single members
    for s, mem in allm.items():
        if mem is not None and mem.shape[0] >= args.min_members:
            d = pseudo_single_members(mem.astype(float))
            if s.startswith("ssp"):
                d = d[:, calendar(s, d.shape[1], args.traj_start_year) >= args.from_year]
            devs += list(d)
    for s, mem in allm.items():
        if mem is None:
            floors[s] = np.zeros(len(regions))
        elif mem.shape[0] >= args.min_members or not devs:
            floors[s] = noise_floor(mem.astype(float), s, args.window, args.from_year,
                                    args.traj_start_year, args.n_splits, args.noise_q, rng)
        else:
            L = len(sustained_bias(np.zeros(mem.shape[1:]), np.zeros(mem.shape[1:]), s, 1,
                                   args.from_year, args.traj_start_year))
            floors[s] = pooled_floor(devs, mem.shape[0], L, args.window, args.noise_q, rng)
            print(f"[noise] {s}: {mem.shape[0]} member(s), floor from the spread of "
                  f"{len(devs)} members of other scenarios: median "
                  f"{np.median(floors[s]):.3f} K, max {floors[s].max():.3f} K")
    if not mem_h and not mem_i:
        print("[noise] no ESM members in predictions.npz (rerun eval_linear_response): "
              "floor 0, threshold thr only")

    def ratio(v, s):                                           # >1: misses
        return np.abs(v) / np.maximum(args.thr, floors[s])

    # held out: worst over the test scenarios
    def worst(vals):
        v = np.stack(vals)
        return v[np.abs(v).argmax(0), np.arange(v.shape[1])]
    def worst_ratio(pr, esm, scs):
        r = np.stack([ratio(sb(pr, esm, s), s) for s in scs])
        return r.max(0), [scs[j] for j in r.argmax(0)]
    ho = worst([sb(pred_h[args.model], esm_h, s) for s in test])
    ho_r, _ = worst_ratio(pred_h[args.model], esm_h, test)
    ssm = worst([sb(pred_h["ssm"], esm_h, s) for s in test]) if has_ssm else None
    ssm_r = worst_ratio(pred_h["ssm"], esm_h, test)[0] if has_ssm else None
    # in-sample: does adding the test scenario fit it, without breaking the
    # training scenarios the held-out run fitted?
    ins_scens = [s for s in pred_i[args.model] if s in esm_i]
    ins_test = worst([sb(pred_i[args.model], esm_i, s) for s in test])
    def ratio_m(v, s):                                         # >1: clearly misses
        return np.abs(v) / (np.maximum(args.thr, floors[s]) + args.margin)
    ins_test_r = np.stack([ratio_m(sb(pred_i[args.model], esm_i, s), s) for s in test]).max(0)
    floor_test = np.stack([floors[s] for s in test]).max(0)
    R = len(regions)
    shared = [s for s in ins_scens if s not in test and s in pred_h[args.model] and s in esm_h]
    if not shared:
        raise SystemExit("no training scenario in both runs: cannot check the trade-off")
    b_h = {s: sb(pred_h[args.model], esm_h, s) for s in shared}   # held-out run, own training
    b_i = {s: sb(pred_i[args.model], esm_i, s) for s in shared}   # in-sample run
    r_h = np.stack([ratio(b_h[s], s) for s in shared])
    r_i = np.stack([ratio(b_i[s], s) for s in shared])
    fitted = r_h <= 1
    # trade-off: worst in-sample miss among scenarios the held-out run fitted;
    # counts only if clearly over the threshold and clearly worse than before
    rm_i = np.stack([ratio_m(b_i[s], s) for s in shared])
    worse = np.stack([np.abs(b_i[s]) - np.abs(b_h[s]) > args.margin for s in shared])
    tr = np.where(fitted, np.where(worse, rm_i, np.minimum(rm_i, 1.0)), -np.inf)
    tj = tr.argmax(0)
    has_fit = fitted.any(0)
    trade_r = np.where(has_fit, tr[tj, np.arange(R)], 0.0)
    trade_scen = np.where(has_fit, np.array(shared)[tj], "")
    trade_bias = np.where(has_fit, np.stack([b_i[s] for s in shared])[tj, np.arange(R)], np.nan)
    trade_before = np.where(has_fit, np.stack([b_h[s] for s in shared])[tj, np.arange(R)], np.nan)
    # underfit: training scenarios the held-out run itself misses
    uj = r_h.argmax(0)
    underfit = ~fitted.all(0)
    under_scen = np.where(underfit, np.array(shared)[uj], "")
    under_bias = np.where(underfit, np.stack([b_h[s] for s in shared])[uj, np.arange(R)], np.nan)
    reason = np.where(ins_test_r > 1, "test missed in-sample",
                      np.where(trade_r > 1, np.char.add("breaks ", trade_scen.astype(str)), ""))

    first = ssm_r if has_ssm else ho_r
    cls = np.where(first <= 1, "ok",
                   np.where(ho_r <= 1, "ssm",
                            np.where((ins_test_r <= 1) & (trade_r <= 1), "coverage", "ceiling")))
    reason = np.where(cls == "ceiling", reason, "")
    if not has_ssm:
        cls = np.where(cls == "ssm", "ok", cls)

    df = pd.DataFrame(dict(region=regions, cls=cls,
                           ssm_heldout=ssm if has_ssm else np.nan,
                           model_heldout=ho, model_insample_test=ins_test,
                           ceiling_reason=reason,
                           tradeoff_scenario=trade_scen, tradeoff_before=trade_before,
                           tradeoff_after=trade_bias,
                           underfit_scenario=under_scen, underfit_bias=under_bias,
                           noise_floor_test=floor_test))
    df = df.sort_values(["cls", "model_heldout"], key=lambda c: c.map(
        {k: i for i, k in enumerate(ORDER)}) if c.name == "cls" else -c.abs())
    df.to_csv(os.path.join(out, "region_classes.csv"), index=False)

    print(f"[classes] {args.model} held out on {test}; trade-off checked on {shared}; "
          f"sustained bias = max |{args.window}-yr running mean|, thr max({args.thr} K, "
          f"q{args.noise_q:g} split-half noise floor); ceiling needs > threshold + {args.margin} K"
          f"{'' if has_ssm else ' (no ssm in the held-out run: class ssm not available)'}")
    for c in ORDER:
        sub = df[df.cls == c]
        print(f"  {c:9s} {len(sub):2d}: " + ", ".join(sub.region))
    n_u = int(underfit.sum())
    if n_u:
        print(f"  [warn] in {n_u} regions the held-out run misses one of its own training "
              f"scenarios (underfit_*): {dict(pd.Series(under_scen[underfit]).value_counts())}")
    print("\n" + df.round(3).to_string(index=False))

    # ---- plot: map + bars ---------------------------------------------------
    fig = plt.figure(figsize=(15, 9))
    ax = fig.add_axes([0.04, 0.42, 0.92, 0.55])
    try:
        import regionmask
        ar6 = regionmask.defined_regions.ar6.all
        lookup = dict(zip(df.region, df.cls))
        for ab in ar6.abbrevs:
            poly = ar6[ar6.map_keys(ab)].polygon
            geoms = getattr(poly, "geoms", [poly])
            c = COLORS.get(lookup.get(ab), "white")
            for gm in geoms:
                x, y = gm.exterior.xy
                ax.fill(x, y, color=c, ec="k", lw=0.4)
            cx, cy = poly.representative_point().coords[0]
            ax.text(cx, cy, ab, ha="center", va="center", fontsize=6)
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_aspect("equal")
    except Exception as e:                                     # no regionmask: bars only
        ax.text(0.5, 0.5, f"no map ({e})", ha="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    for c in ORDER:
        ax.fill([], [], color=COLORS[c], label=f"{c} ({int((df.cls == c).sum())})")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title(f"GSAT-only emulation of held-out {', '.join(test)}: region classes "
                 f"(sustained bias > max({args.thr} K, noise floor))", fontsize=11)

    bx = fig.add_axes([0.05, 0.07, 0.92, 0.28])
    d2 = df.sort_values("model_heldout", key=lambda c: -c.abs())
    xs = np.arange(len(d2))
    if has_ssm:
        bx.bar(xs - 0.3, d2.ssm_heldout, 0.3, color="tab:purple", label="SSM held out")
    bx.bar(xs, d2.model_heldout, 0.3, color=[COLORS[c] for c in d2.cls], ec="k", lw=0.3,
           label=f"{args.model} held out (colour = class)")
    bx.bar(xs + 0.3, d2.model_insample_test, 0.15, color="grey",
           label=f"{args.model} in-sample, {', '.join(test)}")
    bx.bar(xs + 0.45, d2.tradeoff_after, 0.15, color="dimgrey", hatch="///", ec="w", lw=0,
           label=f"{args.model} in-sample, worst previously-fitted scenario")
    for t in (args.thr, -args.thr):
        bx.axhline(t, color="k", lw=0.6, ls="--")
    thr_eff = np.maximum(args.thr, d2.noise_floor_test.values)
    bx.scatter(xs, thr_eff, marker="_", s=150, lw=2, color="k", zorder=3,
               label=f"threshold incl. noise floor ({', '.join(test)})")
    bx.scatter(xs, -thr_eff, marker="_", s=150, lw=2, color="k", zorder=3)
    bx.axhline(0, color="k", lw=0.6)
    bx.set_xticks(xs)
    bx.set_xticklabels(d2.region, rotation=90, fontsize=7)
    bx.set_ylabel("sustained bias [K]")
    bx.legend(fontsize=8, ncol=2)
    bx.grid(alpha=0.3, axis="y")
    path = os.path.join(out, "region_classes.png")
    fig.savefig(path, dpi=130)
    print(f"\n[out] {out}: region_classes.csv, region_classes.png")


if __name__ == "__main__":
    main()
