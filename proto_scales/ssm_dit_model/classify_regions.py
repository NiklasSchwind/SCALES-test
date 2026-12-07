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

Classes (threshold --thr, default 0.1 K):
  ok        the SSM (or, without --ssm_run, the judged model) is within thr
            on the held-out scenario
  ssm       the SSM misses it, but the judged GSAT-history model gets it
            held out: GSAT carries the information, the SSM does not use it
            (SOO before the forced readout)
  coverage  held out the judged model misses it, but in-sample one model fits
            ALL scenarios within thr: a scenario like the test one in
            training would fix it
  ceiling   even in-sample no single model fits all scenarios within thr:
            GSAT history cannot tell the scenarios apart there (BOB); only
            another forcing input could help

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
    preds, esm = {}, {}
    for k in z.files:
        if k.startswith("esm__"):
            esm[k[5:]] = z[k]
        elif "__" in k and not k.startswith("gsat__"):
            m, s = k.split("__", 1)
            preds.setdefault(m, {})[s] = z[k]
    return regions, preds, esm


def sustained_bias(pred, esm, scen, window, from_year, start):
    """[R] max over time of |running mean of (pred - esm)| (signed value kept)."""
    d = pred - esm                                             # [Y, R]
    yrs = calendar(scen, len(d), start)
    if scen.startswith("ssp") and from_year is not None:
        d = d[yrs >= from_year]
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
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or args.heldout

    reg_h, pred_h, esm_h = load_npz(args.heldout)
    reg_i, pred_i, esm_i = load_npz(args.insample)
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

    # held out: worst over the test scenarios
    def worst(vals):
        v = np.stack(vals)
        return v[np.abs(v).argmax(0), np.arange(v.shape[1])]
    ho = worst([sb(pred_h[args.model], esm_h, s) for s in test])
    ssm = worst([sb(pred_h["ssm"], esm_h, s) for s in test]) if has_ssm else None
    # in-sample: one model for all its scenarios; worst over all of them
    ins_scens = [s for s in pred_i[args.model] if s in esm_i]
    per_scen = {s: sb(pred_i[args.model], esm_i, s) for s in ins_scens}
    joint = worst(list(per_scen.values()))
    joint_where = [ins_scens[j] for j in np.abs(np.stack(list(per_scen.values()))).argmax(0)]
    ins_test = worst([per_scen[s] for s in test])

    first = np.abs(ssm) if has_ssm else np.abs(ho)
    cls = np.where(first <= args.thr, "ok",
                   np.where(np.abs(ho) <= args.thr, "ssm",
                            np.where(np.abs(joint) <= args.thr, "coverage", "ceiling")))
    if not has_ssm:
        cls = np.where(cls == "ssm", "ok", cls)

    df = pd.DataFrame(dict(region=regions, cls=cls,
                           ssm_heldout=ssm if has_ssm else np.nan,
                           model_heldout=ho, model_insample_test=ins_test,
                           model_insample_worst=joint, worst_scenario=joint_where))
    df = df.sort_values(["cls", "model_insample_worst"], key=lambda c: c.map(
        {k: i for i, k in enumerate(ORDER)}) if c.name == "cls" else -c.abs())
    df.to_csv(os.path.join(out, "region_classes.csv"), index=False)

    print(f"[classes] {args.model} held out on {test}; in-sample over {len(ins_scens)} scenarios; "
          f"sustained bias = max |{args.window}-yr running mean|, thr {args.thr} K"
          f"{'' if has_ssm else ' (no ssm in the held-out run: class ssm not available)'}")
    for c in ORDER:
        sub = df[df.cls == c]
        print(f"  {c:9s} {len(sub):2d}: " + ", ".join(sub.region))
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
                 f"(sustained bias > {args.thr} K)", fontsize=11)

    bx = fig.add_axes([0.05, 0.07, 0.92, 0.28])
    d2 = df.sort_values("model_heldout", key=lambda c: -c.abs())
    xs = np.arange(len(d2))
    if has_ssm:
        bx.bar(xs - 0.3, d2.ssm_heldout, 0.3, color="tab:purple", label="SSM held out")
    bx.bar(xs, d2.model_heldout, 0.3, color=[COLORS[c] for c in d2.cls], ec="k", lw=0.3,
           label=f"{args.model} held out (colour = class)")
    bx.bar(xs + 0.3, d2.model_insample_worst, 0.3, color="grey",
           label=f"{args.model} in-sample, worst scenario")
    for t in (args.thr, -args.thr):
        bx.axhline(t, color="k", lw=0.6, ls="--")
    bx.axhline(0, color="k", lw=0.6)
    bx.set_xticks(xs)
    bx.set_xticklabels(d2.region, rotation=90, fontsize=7)
    bx.set_ylabel("sustained bias [K]")
    bx.legend(fontsize=8, ncol=3)
    bx.grid(alpha=0.3, axis="y")
    path = os.path.join(out, "region_classes.png")
    fig.savefig(path, dpi=130)
    print(f"\n[out] {out}: region_classes.csv, region_classes.png")


if __name__ == "__main__":
    main()
