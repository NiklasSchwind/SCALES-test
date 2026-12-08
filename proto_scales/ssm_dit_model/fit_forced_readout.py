"""
Post-hoc nonlinear forced readout for a trained annual ELBO SSM(+DiT).

Why: `eval_linear_response --ssm_run ... --nn mlp --nn_feats ssm` showed that
the trained SSM's own forcing features [u, h_u, reservoirs] already hold what
is needed for held-out SSP126 SOO (an MLP on them fits it), but the trained
emission does not use it: the ELBO lets the posterior z absorb slow forced
errors within a training window. This script keeps the whole model frozen,
adds the zero-initialised `forced_readout` (MLP on [u, h_u, s, w], no z; w =
leaky GSAT integrators) and fits only that readout, with the objective that
worked in the study:

  - target: each member's annual tas minus the SSM's forced emission (z = 0)
    from 1850, over the whole trajectory (the pathway runs from the
    trajectory start in equilibrium, as in training with forcing history);
  - MSE in K over all regions, every scenario the same total weight, one
    held-out member per scenario for early stopping.

Only the tas part is fitted: the cache holds no pr, so the readout's pr rows
stay zero and the pr head is unchanged.

The result is a new run directory with `model_out` (the full model: old SSM
and DiT + the readout), the old scalers, config.txt (+ the readout settings)
and train_scenarios.txt. The loaders detect the readout from the weights, so

    python -m proto_scales.ssm_dit_model.eval_linear_response \
        --cache <ssm_run>/annual_ACCESS-ESM1-5.pkl --ssm_run <out> --test_scenarios ssp126

shows the new forced response, and a DiT fine-tune on the new baseline is

    python -m proto_scales.train_annual_elbo_dit ... <same architecture flags> \
        --forced_readout_hidden 64 --warming_taus 1000 \
        --weights_file <out>/model_out --ssm_weights <out>/model_out \
        --scaler_run_dir <out> --freeze_ssm

Runs on CPU in minutes. Data: the annual cache (--cache, the same format as
eval_linear_response's); without one, or for scenarios it lacks, the ESM files
are read on the cluster (--cluster, --esm) and the cache is written/extended
(default <ssm_run>/annual_<esm>.pkl), so the first run needs file access.
"""

import argparse
import copy
import os
import shutil
import time

import numpy as np
import torch
import torch.nn as nn

from proto_scales.ssm_dit_model.annual_elbo_dit import (
    build_model, load_elbo_dit_annual, load_matching, model_kwargs_from_config,
    read_run_config, ssm_kwargs_from_state_dict)
from proto_scales.ssm_dit_model.eval_linear_response import (
    MODEL_PATHS, PERIODS, calendar, drop_nonfinite, ens_mean, load)


def build_with_readout(run, R, checkpoint, hidden, warming_taus, reinit=False):
    """The trained model, and the same model + a zero-initialised forced readout.
    If the run already has a readout (trained jointly), the model is reused: its
    readout is refitted from its trained weights; with `reinit` from a fresh init
    with a zero last layer, and with a new architecture if --hidden /
    --warming_taus differ from the run's (otherwise they are ignored)."""
    old, tas_sc, _, u_sc = load_elbo_dit_annual(run, R, 1, device="cpu", checkpoint=checkpoint)
    sd = old.state_dict()
    has = any("forced_readout" in k for k in sd)
    if has and reinit:
        ssm0 = old.ssm_encoder.ssm
        h0, t0 = ssm0.forced_readout[0].out_features, tuple(float(t) for t in ssm0.warming_taus)
        if (h0, t0) != (hidden, tuple(map(float, warming_taus))):
            print(f"[setup] replacing the run's readout MLP({h0}), integrators {t0} yr by "
                  f"MLP({hidden}), integrators {tuple(warming_taus)} yr (fresh init)", flush=True)
            sd = {k: v for k, v in sd.items() if "forced_readout" not in k and "warming_taus" not in k}
            has = False
    if has:
        new = copy.deepcopy(old).eval()
        ssm = new.ssm_encoder.ssm
        h = ssm.forced_readout[0].out_features
        taus = tuple(float(t) for t in ssm.warming_taus)
        print(f"[setup] {run} already has a forced readout (MLP({h}), integrators {taus} yr): "
              f"refitting it {'from a fresh init' if reinit else 'from its trained weights'}"
              + ("" if (h, taus) == (hidden, tuple(map(float, warming_taus)))
                 else " (its own architecture; --hidden/--warming_taus ignored)"), flush=True)
        if reinit:
            for m in ssm.forced_readout:
                if isinstance(m, nn.Linear):
                    m.reset_parameters()
            nn.init.zeros_(ssm.forced_readout[-1].weight)
            nn.init.zeros_(ssm.forced_readout[-1].bias)
        return old.eval(), new, tas_sc, u_sc, h, taus
    kw = model_kwargs_from_config(read_run_config(run))
    kw.update(ssm_kwargs_from_state_dict(sd, R, 1))
    kw["cond_baseline"] = "cond_builder.base_proj.weight" in sd
    if kw["cond_baseline"]:
        kw["baseline_rank"] = int(sd["cond_builder.base_proj.weight"].shape[0])
    kw.update(forced_readout_hidden=hidden, warming_taus=tuple(warming_taus))
    new = build_model(R, 1, **kw).eval()
    _, missing, unexpected, mismatched = load_matching(new, sd, tag="readout model")
    if unexpected or mismatched or not all("forced_readout" in k or "warming_taus" in k
                                           for k in missing):
        raise SystemExit("could not rebuild the trained model with a readout")
    return old.eval(), new, tas_sc, u_sc, hidden, tuple(map(float, warming_taus))


@torch.no_grad()
def member_arrays(ssm, data, um, us, tm, ts, old_ssm=None):
    """Per member: X = [u, f] (the readout's input), the forced emission at z = 0
    without the readout (base) and with the current one (old), and tas; all
    normalised."""
    out = {}
    for s, members in data.items():
        rows = []
        for m in members:
            u = torch.tensor((m["g"] - um) / us, dtype=torch.float32).reshape(1, -1, 1)
            f = ssm.forcing_features(u)
            z0 = torch.zeros(1, u.shape[1], ssm.z_dim)
            cur = ssm.emit_mean(z0, u, f)[0]
            base = cur - ssm.forced_nonlinear(u, f)[0] if ssm.forced_readout is not None else cur
            old = cur if old_ssm is None else old_ssm.emit_mean(z0, u, old_ssm.forcing_features(u))[0]
            rows.append(dict(X=torch.cat([u, f], -1)[0], base=base, old=old,
                             tas=torch.tensor((m["tas"] - tm) / ts, dtype=torch.float32)))
        out[s] = rows
    return out


def _pad(ts, Y):
    out = torch.zeros((len(ts), Y) + tuple(ts[0].shape[1:]))
    for i, t in enumerate(ts):
        out[i, :len(t)] = t
    return out


def fit_readout(readout, arrs, R, ts, steps, lr, batch, val_every, seed):
    """Fit `readout` (tas rows) to tas - base, MSE in K, scenario-balanced."""
    tr, va, w = [], [], []
    for s, rows in arrs.items():
        hold = len(rows) - 1 if len(rows) > 1 else None
        n_tr = len(rows) - (hold is not None)
        for i, r in enumerate(rows):
            (va if i == hold else tr).append(r)
            if i != hold:
                w.append(1.0 / (len(arrs) * n_tr))
    Y = max(len(r["X"]) for r in tr + va)

    def stack(rows):
        X = _pad([r["X"] for r in rows], Y)
        T = _pad([r["tas"] - r["base"] for r in rows], Y)
        M = _pad([torch.ones(len(r["X"])) for r in rows], Y)
        return X, T, M
    Xt, Tt, Mt = stack(tr)
    Xv, Tv, Mv = stack(va) if va else (None, None, None)
    ts_t = torch.tensor(ts, dtype=torch.float32)

    def loss_fn(X, T, M):
        r2 = (((readout(X)[..., :R] - T) * ts_t) ** 2).mean(-1)     # K^2
        return (r2 * M).sum() / M.sum()

    p = torch.as_tensor(np.asarray(w) / np.sum(w), dtype=torch.double)
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    params = [q for q in readout.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with torch.no_grad():
        v0 = float(loss_fn(Xv, Tv, Mv)) if Xv is not None else float("nan")
    print(f"[fit] {len(arrs)} scenarios, {len(tr)} train / {len(va)} held-out members, "
          f"{Xt.shape[-1]} inputs, {Y} yr; held-out RMSE before {np.sqrt(v0):.3f} K", flush=True)
    best, best_state, t0, run = float("inf"), None, time.time(), []
    for step in range(1, steps + 1):
        idx = torch.multinomial(p, batch, replacement=True, generator=g)
        loss = loss_fn(Xt[idx], Tt[idx], Mt[idx])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        run.append(loss.item())
        if Xv is not None and (step % val_every == 0 or step == steps):
            with torch.no_grad():
                v = float(loss_fn(Xv, Tv, Mv))
            if v < best:
                best, best_state = v, {k: x.clone() for k, x in readout.state_dict().items()}
            if step % (val_every * 4) == 0 or step == steps:
                el = time.time() - t0
                print(f"[fit] step {step}/{steps}: train RMSE {np.sqrt(np.mean(run)):.3f} K, "
                      f"held-out {np.sqrt(v):.3f} K (best {np.sqrt(best):.3f}) | "
                      f"{el / 60:.1f} min, ~{el / step * (steps - step) / 60:.0f} min left",
                      flush=True)
                run = []
    if best_state is not None:
        readout.load_state_dict(best_state)


@torch.no_grad()
def bias_table(arrs, readout, R, ts, scens, ri, region, start):
    for s in scens:
        rows = arrs[s]
        esm = ens_mean([r["tas"].numpy() * ts for r in rows])
        base = ens_mean([r["old"].numpy() * ts for r in rows])
        lin = ens_mean([r["base"].numpy() * ts for r in rows])
        new = ens_mean([(r["base"] + readout(r["X"])[..., :R]).numpy() * ts for r in rows])
        yrs = calendar(s, len(esm), start)
        cells = []
        for name, (lo, hi) in PERIODS.items():
            sel = np.ones_like(yrs, bool)
            if lo is not None:
                sel &= yrs >= lo
            if hi is not None:
                sel &= yrs < hi
            if sel.any():
                b0 = np.mean((base - esm)[sel, ri])
                b1 = np.mean((new - esm)[sel, ri])
                bl = np.mean((lin - esm)[sel, ri])
                cells.append(f"{name} {b0:+.3f} -> {b1:+.3f} (lin {bl:+.3f})")
        rm0 = np.sqrt(np.mean((base - esm) ** 2, 0))
        rm1 = np.sqrt(np.mean((new - esm) ** 2, 0))
        print(f"  {s:32s} {region} bias (K, old -> new (lin = without readout)): " + " | ".join(cells)
              + f" || RMSE median over regions {np.median(rm0):.3f} -> {np.median(rm1):.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ssm_run", required=True, help="Trained annual_elbo_dit run directory")
    p.add_argument("--ssm_checkpoint", default=None,
                   help="Epoch number or model_out (default: latest epoch, else model_out)")
    p.add_argument("--cache", default=None,
                   help="Annual-data cache (members' GSAT and tas), shared with "
                        "eval_linear_response. Missing scenarios are read from the ESM "
                        "files (--cluster, --esm) and added. Default <ssm_run>/annual_<esm>.pkl")
    p.add_argument("--cluster", default="IIASA", choices=list(MODEL_PATHS))
    p.add_argument("--esm", default="ACCESS-ESM1-5")
    p.add_argument("--train_scenarios", nargs="+", default=None,
                   help="Default: the run's train_scenarios.txt")
    p.add_argument("--test_scenarios", nargs="+", default=["ssp126"],
                   help="Reported only, never fitted")
    p.add_argument("--region", default="SOO")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--warming_taus", nargs="+", type=float, default=[1000.0])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--val_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--traj_start_year", type=int, default=1850)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--reinit", action="store_true",
                   help="Run with a jointly trained readout: refit it from a fresh init "
                        "instead of from its trained weights; with --hidden/--warming_taus "
                        "different from the run's, the readout is replaced by that one")
    p.add_argument("--out", default=None, help="Default: <ssm_run>_forced_readout")
    args = p.parse_args()
    threads = args.threads or os.environ.get("SLURM_CPUS_PER_TASK")
    if threads:
        torch.set_num_threads(int(threads))

    run = args.ssm_run.rstrip("/")
    out = args.out or f"{run}_forced_readout"
    if args.train_scenarios is not None:
        train = args.train_scenarios
    else:
        with open(os.path.join(run, "train_scenarios.txt")) as f:
            train = [l.strip() for l in f if l.strip()]
    leak = sorted(set(train) & set(args.test_scenarios))
    if leak:
        print(f"[warn] test scenarios also in training: {leak}", flush=True)
    cache = args.cache or os.path.join(run, f"annual_{args.esm}.pkl")
    data, regions = load(MODEL_PATHS[args.cluster].format(model=args.esm),
                         list(dict.fromkeys(train + args.test_scenarios)), cache)
    data = drop_nonfinite(data, regions)
    train = [s for s in train if s in data]
    if args.region not in regions:
        raise SystemExit(f"region {args.region!r} not in the cache")
    R, ri = len(regions), regions.index(args.region)

    old, model, tas_sc, u_sc, hidden, taus = build_with_readout(
        run, R, args.ssm_checkpoint, args.hidden, args.warming_taus, args.reinit)
    ssm = model.ssm_encoder.ssm
    um, us = float(np.ravel(u_sc.mean_)[0]), float(np.ravel(u_sc.std_)[0])
    tm = np.asarray(tas_sc.mean_, dtype=np.float32).reshape(-1)
    ts = np.asarray(tas_sc.std_, dtype=np.float32).reshape(-1)
    if tm.size != R:
        raise SystemExit(f"the run has {tm.size} regions, the cache {R}")
    print(f"[setup] train {train} | test {args.test_scenarios} | readout MLP({hidden}), "
          f"warming integrators {taus} yr", flush=True)

    arrs = member_arrays(ssm, data, um, us, tm, ts, old_ssm=old.ssm_encoder.ssm)
    for q in model.parameters():
        q.requires_grad_(False)
    for q in ssm.forced_readout.parameters():
        q.requires_grad_(True)
    fit_readout(ssm.forced_readout, {s: arrs[s] for s in train}, R, ts, args.steps, args.lr,
                args.batch, args.val_every, args.seed)
    for q in ssm.forced_readout.parameters():
        q.requires_grad_(False)

    print(f"\n[result] ensemble-mean forced response (z = 0) minus ESM, by period")
    print(" training scenarios:")
    bias_table(arrs, ssm.forced_readout, R, ts, train, ri, args.region, args.traj_start_year)
    print(" test scenarios:")
    bias_table(arrs, ssm.forced_readout, R, ts, [s for s in args.test_scenarios if s in arrs],
               ri, args.region, args.traj_start_year)

    os.makedirs(out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out, "model_out"))
    for name in ("y_scaler.out", "pr_scaler.out", "u_scaler.out"):
        shutil.copy(os.path.join(run, name), os.path.join(out, name))
    cfg_in = os.path.join(run, "config.txt")
    lines = open(cfg_in).read().splitlines() if os.path.exists(cfg_in) else []
    lines = [l for l in lines if not l.startswith(("forced_readout_hidden=", "warming_taus="))]
    lines += [f"forced_readout_hidden={hidden}",
              f"warming_taus={list(taus)}",
              f"forced_readout_fitted_from={run}"]
    open(os.path.join(out, "config.txt"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(out, "train_scenarios.txt"), "w") as f:
        f.write("\n".join(train) + "\n")
    print(f"\n[out] {out}: model_out (old model + forced readout), scalers, config.txt, "
          f"train_scenarios.txt")


if __name__ == "__main__":
    main()
