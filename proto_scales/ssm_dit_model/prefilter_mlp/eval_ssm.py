"""
The forced response of a trained SSM (from an annual_elbo_dit run), scored
with the same metrics as run_prefilter_mlp, next to the GSAT-only models of a
run_prefilter_mlp result with the same training scenarios.

SSM curves (`eval_linear_response.ssm_forced`), each member driven by its own
GSAT from the start of its trajectory:
    ssm      mean over --ssm_samples free-running z (the SSM's own forced
             ensemble mean without ESM context)
    ssm_z0   z = 0 throughout
Reference models (`--ref`, e.g. results/ho_ssp126_tf): their stored
predictions for the same scenarios, `--ref_models`.

Run from the repo root:

    python -m proto_scales.ssm_dit_model.prefilter_mlp.eval_ssm \
        --ssm_run /Users/vkain/data_models/models/annual_elbo_dit_20261204_161623_forced_readout \
        --test ssp126 --ref results/ho_ssp126_tf --tag ssm_ho_ssp126

Outputs as run_prefilter_mlp, in results/<tag>/.
"""

import argparse
import os

import numpy as np

from proto_scales.ssm_dit_model.eval_linear_response import drop_nonfinite, load, ssm_forced
from proto_scales.ssm_dit_model.prefilter_mlp.run_prefilter_mlp import DATA_ROOT, HERE, evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ssm_run", required=True)
    p.add_argument("--ssm_checkpoint", default="model_out")
    p.add_argument("--ssm_samples", type=int, default=32)
    p.add_argument("--test", nargs="+", default=["ssp126"])
    p.add_argument("--ref", default=None, help="a run_prefilter_mlp result dir (or results/<tag>)")
    p.add_argument("--ref_models", nargs="+", default=["mlp", "transformer"])
    p.add_argument("--data_root", default=DATA_ROOT)
    p.add_argument("--esm", default="ACCESS-ESM1-5")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--from_year", type=int, default=2015)
    p.add_argument("--thr", type=float, default=0.1)
    p.add_argument("--n_splits", type=int, default=50)
    p.add_argument("--min_members", type=int, default=4)
    p.add_argument("--noise_q", type=float, default=0.9)
    p.add_argument("--cache_dir", default=os.path.join(HERE, "cache"))
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    args.region = "SOO"                      # only for the reservoir print in ssm_forced

    with open(os.path.join(args.ssm_run, "train_scenarios.txt")) as f:
        train = [l.strip() for l in f if l.strip()]
    out = os.path.join(HERE, "results", args.tag)
    os.makedirs(out, exist_ok=True)
    data, regions = load(os.path.join(args.data_root, args.esm),
                         list(dict.fromkeys(train + args.test)),
                         os.path.join(args.cache_dir, f"annual_{args.esm}.pkl"))
    data = drop_nonfinite(data, regions)
    missing = [s for s in train if s not in data]
    if missing:
        print(f"[warn] training scenarios without local data, not scored: {missing}")
    train = [s for s in train if s in data]
    scens = list(dict.fromkeys(train + args.test))
    print(f"[setup] SSM trained on {train}\n[setup] test: {args.test}\n[out] {out}")

    curves = ssm_forced(args, data, scens, regions, regions.index(args.region))
    models = {n: (lambda ms, s, n=n: curves[n][s]) for n in ("ssm", "ssm_z0")}
    if args.ref:
        ref = args.ref if os.path.isabs(args.ref) else os.path.join(HERE, args.ref)
        z = np.load(os.path.join(ref, "predictions.npz"))
        if [str(r) for r in z["regions"]] != list(regions):
            raise SystemExit(f"{ref}: other regions than the data")
        for n in args.ref_models:
            absent = [s for s in scens if f"{n}__{s}" not in z.files]
            if absent:
                raise SystemExit(f"{ref}: no {n} predictions for {absent}")
            models[n] = lambda ms, s, n=n: z[f"{n}__{s}"]
        print(f"[ref] {ref}: {args.ref_models}")
    evaluate(args, data, regions, train, models, out)


if __name__ == "__main__":
    main()
