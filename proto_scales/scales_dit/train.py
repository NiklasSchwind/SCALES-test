"""
Train scales_dit: stage 1 pre-trains the GSAT Transformer (the baseline),
stage 2 trains the DiT on the residual around it.

    # defaults (config.py), IIASA data
    torchrun --nproc_per_node=1 -m proto_scales.scales_dit.train
    # a config file, plus overrides
    torchrun --nproc_per_node=1 -m proto_scales.scales_dit.train \
        --config proto_scales/scales_dit/configs/default.yaml \
        --set data.cluster=ASC --set train.tag=ho_ssp126
    # without torchrun (single process, CPU or one GPU)
    python -m proto_scales.scales_dit.train --set data.cluster=LOCAL

All hyperparameters are in the config; the command line only takes the file
and `--set section.key=value` overrides (YAML syntax for values: numbers,
true/false, null, [a, b]). The resolved config is written to the run
directory and is what `load_scales_dit` rebuilds the model from.

Run directory (<train.out_root>/scales_dit_<time>[_<tag>]):
    config.yaml, train_scenarios.txt, regions.txt, y_scaler.out, pr_scaler.out,
    encoder.pt (stage 1), model_out (best EMA), checkpoints/.
To reuse a pre-trained encoder (skip stage 1): --set encoder.weights=<run>/encoder.pt.
Its outputs are in that run's normalised units: keep the same data, scenarios
and split (the scalers are refit and compared with the ones next to it).
"""

import argparse
import math
import os
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, WeightedRandomSampler

from proto_scales.scales_dit.config import load_config
from proto_scales.scales_dit.data import (WindowDataset, fit_scalers, load_members, prepare,
                                          split_members)
from proto_scales.scales_dit.gsat_encoder import GSATEncoder, pretrain
from proto_scales.scales_dit.model import build_model
from proto_scales.ssm_dit_model.annual_dit_training import ModelEMA


def setup_dist():
    """DDP under torchrun, a single process otherwise."""
    use_cuda = torch.cuda.is_available()
    rank = int(os.environ.get("LOCAL_RANK", 0))
    distributed = "WORLD_SIZE" in os.environ
    if distributed:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    if use_cuda:
        torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}" if use_cuda else "cpu")
    return distributed, rank, device


def barrier(distributed):
    if distributed:
        dist.barrier()


def run_dir_for(cfg):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"scales_dit_{stamp}" + (f"_{cfg.train.tag}" if cfg.train.tag else "")
    return os.path.join(cfg.train.out_root, name)


def check_scalers(src_dir, run_dir):
    """Warn if a reused encoder was trained in other normalised units."""
    from proto_scales.ssm_model.scales_ssm import StandardScaler
    for f in ("y_scaler.out", "pr_scaler.out"):
        a, b = os.path.join(src_dir, f), os.path.join(run_dir, f)
        if not os.path.exists(a):
            print(f"[warn] no {f} next to the encoder weights: cannot check its units")
            continue
        sa, sb = StandardScaler.from_file(a), StandardScaler.from_file(b)
        if not (np.allclose(sa.mean_, sb.mean_) and np.allclose(sa.std_, sb.std_)):
            print(f"[warn] {f} differs from the encoder run's: its baseline is in other "
                  "normalised units (different data, scenarios or split)")


def stage1(cfg, tr_items, va_items, n_channels, run_dir, device, is_main, distributed):
    """Pre-train (main rank) or load the GSAT encoder; every rank returns it."""
    path = cfg.encoder.weights or os.path.join(run_dir, "encoder.pt")
    if cfg.encoder.weights is None and is_main:
        enc = pretrain(cfg.encoder, tr_items, va_items, n_channels, device=device)
        torch.save(enc.state_dict(), path)
        print(f"[encoder] saved {path}")
    barrier(distributed)
    enc = GSATEncoder.from_config(cfg.encoder, n_channels)
    enc.load_state_dict(torch.load(path, map_location="cpu"))
    if cfg.encoder.weights is not None and is_main:
        print(f"[encoder] loaded {path} (stage 1 skipped)")
        check_scalers(os.path.dirname(os.path.abspath(path)), run_dir)
    return enc.to(device).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default=None, help="YAML file overriding the defaults")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="KEY=VALUE", help="e.g. --set dit.dropout=0.2 (repeatable)")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    tc, dc = cfg.train, cfg.dit

    distributed, rank, device = setup_dist()
    is_main = rank == 0
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)

    # ---- run directory -----------------------------------------------------
    run_dir = run_dir_for(cfg) if is_main else None
    if distributed:
        box = [run_dir]
        dist.broadcast_object_list(box, src=0)
        run_dir = box[0]
    if is_main:
        os.makedirs(run_dir, exist_ok=True)
        cfg.save(os.path.join(run_dir, "config.yaml"))
        print(f"[run] {run_dir}")

    # ---- data --------------------------------------------------------------
    members, regions = load_members(cfg.data)
    train_m, val_m = split_members(members)
    tas_sc, pr_sc, u_sc = fit_scalers(train_m)
    tr_items, va_items = prepare(train_m, tas_sc, pr_sc), prepare(val_m, tas_sc, pr_sc)
    R = len(regions)
    if is_main:
        with open(os.path.join(run_dir, "train_scenarios.txt"), "w") as f:
            f.write("\n".join(members))
        with open(os.path.join(run_dir, "regions.txt"), "w") as f:
            f.write("\n".join(regions))
        tas_sc.save(os.path.join(run_dir, "y_scaler.out"))
        pr_sc.save(os.path.join(run_dir, "pr_scaler.out"))
        u_sc.save(os.path.join(run_dir, "u_scaler.out"))
        print(f"[data] {cfg.data.data_path()} | {R} regions | " + ", ".join(
            f"{s} {len(train_m[s])}+{len(val_m.get(s, []))}" for s in members)
            + " (train + held-out members)")

    # ---- stage 1: GSAT encoder ---------------------------------------------
    encoder = stage1(cfg, tr_items, va_items, 2 * R, run_dir, device, is_main, distributed)

    # ---- stage 2: DiT ------------------------------------------------------
    train_ds = WindowDataset(tr_items, dc.context_len, tc.horizon, tc.stride)
    val_ds = WindowDataset(va_items, dc.context_len, tc.horizon, tc.stride * 5) if va_items else None
    if len(train_ds) == 0:
        raise SystemExit(f"no training windows: every trajectory is shorter than "
                         f"{dc.context_len + tc.horizon} months")
    g = torch.Generator().manual_seed(tc.seed + rank)
    if tc.scenario_balance:
        sampler = WeightedRandomSampler(torch.as_tensor(train_ds.weights), len(train_ds),
                                        replacement=True, generator=g)
        train_dl = DataLoader(train_ds, batch_size=tc.batch_size, sampler=sampler, drop_last=True)
    else:
        train_dl = DataLoader(train_ds, batch_size=tc.batch_size, shuffle=True,
                              drop_last=True, generator=g)
    val_dl = DataLoader(val_ds, batch_size=tc.batch_size) if val_ds and len(val_ds) else None

    raw = build_model(cfg, R, encoder).to(device)
    raw.set_u_scaler(u_sc)
    stats = raw.set_residual_scale(tr_items)
    if is_main and stats is not None:
        mean, sd = (x.cpu().numpy() for x in stats)
        print(f"[model] residual scaled per channel and calendar month: std (normalised "
              f"units) tas median {np.median(sd[:, :R]):.3f} [{sd[:, :R].min():.3f}, "
              f"{sd[:, :R].max():.3f}], pr median {np.median(sd[:, R:]):.3f}; mean |residual| "
              f"median {np.median(np.abs(mean)):.3f} (should be ~0 with a monthly baseline)")
    if tc.weights:
        sd = torch.load(tc.weights, map_location="cpu")
        if isinstance(sd, dict) and "ema" in sd:          # an epoch checkpoint
            sd = sd["ema"]
        raw.load_state_dict(sd)
        if is_main:
            print(f"[model] warm start from {tc.weights}")
    n_blocks = raw.n_blocks(tc.horizon)
    bps = max(1, min(tc.blocks_per_step, n_blocks))
    if is_main:
        n_par = sum(p.numel() for p in raw.parameters())
        n_tr = sum(p.numel() for p in raw.parameters() if p.requires_grad)
        print(f"[data] train windows {len(train_ds)} | val windows "
              f"{len(val_ds) if val_ds else 0} | window {dc.context_len + tc.horizon} months, "
              f"stride {tc.stride} | sampling "
              f"{'scenario-balanced' if tc.scenario_balance else 'uniform over windows'}")
        if train_ds.too_short:
            print(f"[data] {len(train_ds.too_short)} trajectories shorter than a window: "
                  f"{sorted({n.split(':')[0] for n in train_ds.too_short})}")
        print(f"[model] encoder {'frozen' if cfg.encoder.freeze else 'fine-tuned'} | DiT "
              f"{'residual around the baseline' if dc.residual else 'full field'} | "
              f"conditioning {dc.cond} + field memory + month | hidden {dc.hidden}, depth "
              f"{dc.depth}, heads {dc.heads}, dropout {dc.dropout}, ctx_offset_std "
              f"{dc.ctx_offset_std} | {n_blocks} blocks per window, {bps} per step")
        cl = raw.context_lengths
        print(f"[model] baseline {'per calendar month' if cfg.encoder.monthly else 'annual'} | "
              f"training context {cl[0] // 12}-{cl[-1] // 12} yr ({len(cl)} lengths), none "
              f"with p {dc.p_no_context}; validation and sampling {dc.context_len // 12} yr")
        print(f"[model] params {n_par:,} | trainable {n_tr:,}")

    # find_unused_parameters: some parameters get no gradient in some steps
    # (the field memory when a step draws no context, p_no_context; the
    # encoder's baseline head with finetune_weight 0), which DDP otherwise
    # rejects at the next step
    model = DDP(raw, find_unused_parameters=True,
                **({"device_ids": [rank], "output_device": rank}
                   if device.type == "cuda" else {})) if distributed else raw
    ema = ModelEMA(raw, decay=tc.ema_decay)
    params = [p for p in raw.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc.lr, weight_decay=tc.weight_decay)
    total = max(1, tc.epochs * len(train_dl))

    def lr_at(step):
        if step < tc.warmup_steps:
            return step / max(1, tc.warmup_steps)
        prog = (step - tc.warmup_steps) / max(1, total - tc.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    rng = np.random.default_rng(tc.seed + rank)
    val_blocks = sorted({0, n_blocks - 1})
    best, best_state, step, n_skip = float("inf"), None, 0, 0

    for epoch in range(1, tc.epochs + 1):
        model.train()
        losses = []
        for field, gg, st in train_dl:
            field, gg, st = field.to(device), gg.to(device), st.to(device)
            blocks = rng.choice(n_blocks, size=bps, replace=False).tolist()
            loss, parts = model(field, gg, st, block_idx=blocks, return_parts=True)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                n_skip += 1
                step += 1
                continue
            loss.backward()
            gn = nn.utils.clip_grad_norm_(params, tc.grad_clip)
            if not torch.isfinite(gn):
                n_skip += 1
                opt.zero_grad(set_to_none=True)
                step += 1
                continue
            opt.step()
            sched.step()
            ema.update(raw)
            losses.append(loss.item())
            step += 1
            if is_main and tc.log_every and step % tc.log_every == 0:
                extra = "".join(f" | {k} {float(v):.4f}" for k, v in parts.items()
                                if not k.startswith("flow_blk"))
                print(f"step {step} | loss {np.mean(losses[-tc.log_every:]):.4f}{extra} | "
                      f"lr {sched.get_last_lr()[0]:.2e}", flush=True)
        if not losses:
            raise RuntimeError(f"epoch {epoch}: every step was non-finite; lower train.lr")

        # validation on the EMA weights, first and last block, stratified t
        va, per = float("nan"), {}
        if val_dl is not None:
            shadow = ema.shadow
            shadow.eval()
            vals, per = [], {f"flow_blk{b}": [] for b in val_blocks}
            per["no_ctx"] = []
            with torch.no_grad():
                for field, gg, st in val_dl:
                    field, gg, st = field.to(device), gg.to(device), st.to(device)
                    t = torch.linspace(0.0, 1.0, field.shape[0], device=device)
                    v, pp = shadow.loss(field, gg, st, block_idx=val_blocks, t=t,
                                        return_parts=True)
                    vals.append(v.item())
                    for b in val_blocks:
                        per[f"flow_blk{b}"].append(float(pp[f"flow_blk{b}"]))
                    if dc.p_no_context > 0:
                        # first block generated from the baseline alone (not used for selection)
                        per["no_ctx"].append(float(shadow.loss(field, gg, st, block_idx=[0], t=t,
                                                               n_ctx=0)))
            va = float(np.mean(vals))
        if is_main:
            blk = "".join(f" | {k} {np.mean(v):.4f}" for k, v in per.items() if v)
            print(f"epoch {epoch:03d} | train {np.mean(losses):.4f} | val {va:.4f}{blk}"
                  f"{f' | skipped {n_skip}' if n_skip else ''}", flush=True)
        if val_dl is None or va < best - 1e-5:
            best = va if val_dl is not None else best
            best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        if is_main and epoch % tc.ckpt_every == 0:
            os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
            torch.save({"model": raw.state_dict(), "ema": ema.state_dict()},
                       os.path.join(run_dir, "checkpoints", f"scales_dit_epoch{epoch:04d}.pt"))

    if is_main:
        torch.save(best_state, os.path.join(run_dir, "model_out"))
        print(f"[done] best val {best:.4f} | saved {run_dir}/model_out")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
