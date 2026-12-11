"""
Train scales_dit: the MISCH-MASCH training loop
(misch_masch/train.py, commit 8235e89) with the flow-matching loss, on our
data (scales_dit_archive's loader).

    python -m proto_scales.scales_dit.train --set data.cluster=IIASA
    python -m proto_scales.scales_dit.train \
        --config proto_scales/scales_dit/configs/default.yaml \
        --set data.cluster=ASC --set train.tag=ho_ssp126

Single process, one GPU (as theirs). The strategy is theirs: crops at every
month start, AdamW (betas 0.9/0.99) with warm-up and a cosine to 5% of the
LR over train.max_steps, bf16 autocast on CUDA, gradient clipping, steps
with a non-finite gradient norm skipped, EMA of the weights; every val_every
steps the RAW model's loss on a fixed random subset of validation crops (same
crops, contexts, flow times and noise every time) decides: best.pt on
improvement, stop after early_stop_patience validations without one, abort
when it exceeds the best by spike_abort_ratio. Inference uses the EMA
weights of best.pt.

Run directory (<train.out_root>/scales_dit_<time>[_<tag>]):
    config.yaml, regions.txt, train_scenarios.txt, split.txt,
    y_scaler.out, pr_scaler.out, u_scaler.out (our StandardScalers, for the
    inference API), best.pt, last.pt (model, ema, normalizer, config, step).
"""

import argparse
import math
import os
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from proto_scales.scales_dit.config import load_config
from proto_scales.scales_dit.data import (CNPPool, CropDataset, Normalizer, collate,
                                                   group_split, member_split,
                                                   sims_from_members)
from proto_scales.scales_dit.model import build_model


class EMA:
    """Exponential moving average of the state dict (MISCH-MASCH)."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)
            else:
                s.copy_(v)

    def state_dict(self):
        return self.shadow


def lr_at(step, cfg):
    t = cfg.train
    if step < t.warmup_steps:
        return t.lr * (step + 1) / max(t.warmup_steps, 1)
    prog = (step - t.warmup_steps) / max(t.max_steps - t.warmup_steps, 1)
    return t.lr * (0.5 * (1 + math.cos(math.pi * min(prog, 1.0))) * 0.95 + 0.05)


def _to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def save_checkpoint(path, model, ema, normalizer, cfg, step, extra=None):
    tmp = f"{path}.tmp"
    torch.save(dict(step=step, model=model.state_dict(),
                    ema=ema.state_dict() if ema is not None else None,
                    normalizer=normalizer.state_dict(), config=cfg.to_dict(),
                    extra=extra or {}), tmp)
    os.replace(tmp, path)            # a killed job never leaves a half-written file


def make_val_loader(ds_va, cfg):
    """A FIXED random subset spread over every validation simulation."""
    n = len(ds_va)
    k = min(n, cfg.train.val_batches * cfg.train.batch_size)
    rng = np.random.default_rng(cfg.crop.seed + 777)
    idx = rng.permutation(n)[:k].tolist()
    return DataLoader(Subset(ds_va, idx), batch_size=cfg.train.batch_size, shuffle=False,
                      num_workers=0, collate_fn=collate, drop_last=False)


@torch.no_grad()
def validate(model, loader, device, stats=None):
    """Deterministic: same crops, same flow times and noise, every call
    (multi-ESM: z_cnp = posterior mean, no KL). stats (a dict, multi-ESM):
    filled with the between/within-ESM spread of the z_cnp means."""
    model.eval()
    tot, n = 0.0, 0
    mus, ids = [], []
    g = torch.Generator(device=device).manual_seed(0)
    for batch in loader:
        batch = _to_device(batch, device)
        tot += model.flow_loss(batch, generator=g).item()
        n += 1
        if getattr(model, "z_dim", 0):
            mus.append(model._last_mu.float().cpu())
            ids.append(batch["esm_id"].cpu())
    model.train()
    if stats is not None and mus:
        stats.update(cnp_spread(torch.cat(mus), torch.cat(ids)))
    return tot / max(n, 1)


def cnp_spread(mu, esm_id):
    """Between-ESM variance of the per-ESM mean z_cnp and mean within-ESM
    variance (both averaged over z dims), and their ratio: z_cnp separates the
    ESMs when the ratio is well above 1."""
    groups = [mu[esm_id == e] for e in torch.unique(esm_id)]
    means = torch.stack([gr.mean(0) for gr in groups])
    between = means.var(0, unbiased=False).mean().item() if len(groups) > 1 else 0.0
    within = torch.stack([gr.var(0, unbiased=False).mean() for gr in groups]).mean().item()
    return dict(between=between, within=within, ratio=between / max(within, 1e-12),
                n_esm=len(groups))


def split_sims(sims, cfg):
    groups = [s["group"] for s in sims]
    if cfg.crop.split == "group":
        if cfg.crop.val_scenarios:
            # several ESMs: groups are "ESM/scenario"; a bare scenario name
            # holds out that scenario of every ESM
            va = set(cfg.crop.val_scenarios)
            hit = lambda g: g in va or g.split("/")[-1] in va
            found = {v for v in va for g in groups if g == v or g.split("/")[-1] == v}
            missing = va - found
            if missing:
                raise ValueError(f"crop.val_scenarios not in the loaded data: {sorted(missing)}")
            return ([i for i, g in enumerate(groups) if not hit(g)],
                    [i for i, g in enumerate(groups) if hit(g)])
        return group_split(len(sims), groups, cfg.crop.val_fraction, cfg.crop.seed)
    return member_split(groups)


def train_from_sims(sims, cfg, run_dir, tr_idx, va_idx, api_scalers=None, verbose=True):
    """The MISCH-MASCH loop on a list of sims (data.sims_from_members).
    api_scalers: (tas, pr, u) StandardScalers stored in the model for the
    inference API. Returns dict(best_path, path, best_val, best_step,
    stop_reason)."""
    tc = cfg.train
    device = torch.device(tc.device if (torch.cuda.is_available() or tc.device == "cpu")
                          else "cpu")
    if verbose:
        print(f"[device] {device}" + (" -- REQUESTED CUDA BUT RUNNING ON CPU"
                                      if tc.device.startswith("cuda") and device.type != "cuda"
                                      else ""))
    n_tas = n_pr = sims[0]["y"].shape[0] // 2
    # fitted on ALL sims, train and validation, as MISCH-MASCH does
    normalizer = Normalizer.fit([s["y"] for s in sims], [s["gmt"] for s in sims], n_tas, n_pr,
                                cfg.crop.pr_transform, per_month=cfg.crop.norm == "monthly")
    ds_tr = CropDataset(sims, normalizer, cfg, tr_idx, train=True)
    pool = None
    if cfg.cnp.z_dim:
        # z_cnp contexts from the training trajectories, for both datasets
        pool = CNPPool(ds_tr, cfg.cnp.context_len)
        ds_tr.cnp_pool = pool
        lonely = sorted(e for e, js in pool.by_esm.items() if len(js) < 2)
        names = cfg.data.esm_list()
        if verbose:
            print(f"[cnp] z_dim {cfg.cnp.z_dim}; context sets of {cfg.cnp.context_len} months "
                  f"from another training run of the same ESM; training runs per ESM: "
                  + ", ".join(f"{names[e] if e < len(names) else e}: {len(js)}"
                              for e, js in sorted(pool.by_esm.items()))
                  + (f"  [ESM(s) {lonely}: only one run, its own run is used]" if lonely else ""))
    ds_va = CropDataset(sims, normalizer, cfg, va_idx, train=False, cnp_pool=pool) if va_idx else None
    if verbose:
        n_eff = sum(sims[i]["y"].shape[1] for i in tr_idx) // cfg.crop.window
        print(f"[split] {len(tr_idx)} train sims / {len(va_idx)} val sims")
        print(f"[data] {len(ds_tr)} train crops" + (f" / {len(ds_va)} val crops" if ds_va else ""))
        print(f"[data] crops overlap heavily; effective independent samples ~= "
              f"sum(T)/window = {n_eff}")
    dl_tr = DataLoader(ds_tr, batch_size=tc.batch_size, shuffle=True, drop_last=True,
                       num_workers=tc.num_workers, collate_fn=collate,
                       pin_memory=device.type == "cuda",
                       persistent_workers=tc.num_workers > 0)
    dl_va = make_val_loader(ds_va, cfg) if ds_va else None

    model = build_model(cfg, n_tas, n_pr)
    model.set_normalizer(normalizer)
    if api_scalers is not None:
        model.set_api_scalers(*api_scalers)
    model.to(device)
    if verbose:
        print(f"[model] {model.net.n_params() / 1e6:.2f} M parameters")
    ema = EMA(model, tc.ema_decay)
    opt = torch.optim.AdamW(model.net.parameters(), lr=tc.lr, betas=tuple(tc.betas),
                            weight_decay=tc.weight_decay)
    use_amp = tc.amp and device.type == "cuda"

    last_path = os.path.join(run_dir, "last.pt")
    best_path = os.path.join(run_dir, "best.pt")
    best_val, best_step, n_since_best, n_skipped = float("inf"), -1, 0, 0
    step, t0, running, gnorms = 0, time.time(), [], []
    stop_reason = None
    model.train()
    while step < tc.max_steps and stop_reason is None:
        for batch in dl_tr:
            if step >= tc.max_steps or stop_reason is not None:
                break
            batch = _to_device(batch, device)
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step, cfg)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = model.flow_loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.net.parameters(), tc.grad_clip)
            if tc.skip_nonfinite_grads and not torch.isfinite(gn):
                n_skipped += 1
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
                ema.update(model)
                gnorms.append(gn.item())
            running.append(loss.detach().item())
            step += 1

            if verbose and step % tc.log_every == 0:
                dt = time.time() - t0
                print(f"step {step:>7d}  loss {np.mean(running):.4f}  lr {lr_at(step, cfg):.2e}  "
                      f"|g| mean {np.mean(gnorms or [0]):.2f} max {np.max(gnorms or [0]):.2f}  "
                      f"{tc.log_every / dt:.1f} it/s"
                      + (f"  [{n_skipped} skipped]" if n_skipped else ""), flush=True)
                running, gnorms, t0 = [], [], time.time()

            if dl_va is not None and step % tc.val_every == 0:
                cstats = {}
                vl = validate(model, dl_va, device, cstats)
                improved = vl < best_val - 1e-5
                if improved:
                    best_val, best_step, n_since_best = vl, step, 0
                    if tc.save_best:
                        save_checkpoint(best_path, model, ema, normalizer, cfg, step,
                                        extra=dict(val_loss=vl))
                else:
                    n_since_best += 1
                if verbose:
                    print(f"step {step:>7d}  VAL loss {vl:.4f}   best {best_val:.4f} @ {best_step}"
                          + ("  *" if improved else f"  ({n_since_best} since best)")
                          + (f"   [cnp] between/within {cstats['between']:.3g}/{cstats['within']:.3g}"
                             f" = {cstats['ratio']:.2f} ({cstats['n_esm']} ESMs)" if cstats else ""),
                          flush=True)
                if tc.spike_abort_ratio and vl > best_val * tc.spike_abort_ratio:
                    stop_reason = (f"validation loss {vl:.4f} exceeded {tc.spike_abort_ratio:g}x "
                                   f"the best ({best_val:.4f} @ step {best_step}) -- training has "
                                   f"collapsed, aborting")
                elif tc.early_stop_patience and n_since_best >= tc.early_stop_patience:
                    stop_reason = (f"no improvement for {n_since_best} validations "
                                   f"({n_since_best * tc.val_every} steps); best {best_val:.4f} "
                                   f"@ step {best_step}")
                t0 = time.time()

            if step % tc.ckpt_every == 0:
                save_checkpoint(last_path, model, ema, normalizer, cfg, step)

    save_checkpoint(last_path, model, ema, normalizer, cfg, step)
    have_best = tc.save_best and os.path.exists(best_path)
    if verbose:
        if stop_reason:
            print(f"[stop] {stop_reason}")
        if n_skipped:
            print(f"[warn] skipped {n_skipped} step(s) with non-finite gradients")
        print(f"[done] last -> {last_path}  (step {step})")
        if have_best:
            print(f"[done] best -> {best_path}  (step {best_step}, val {best_val:.4f})")
            if best_step < 0.5 * step:
                print(f"[note] the best model is from step {best_step} of {step}; consider "
                      f"train.max_steps ~= {int(best_step * 1.5)}")
        else:
            print("[note] no validation set, so no best.pt -- last.pt is all you have")
    return dict(path=last_path, best_path=best_path if have_best else last_path,
                best_val=best_val if have_best else None,
                best_step=best_step if have_best else step, stop_reason=stop_reason)


def main():
    from proto_scales.scales_dit_archive.data import fit_scalers, load_members

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default=None, help="YAML file overriding the defaults")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="KEY=VALUE", help="e.g. --set train.max_steps=50000 (repeatable)")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    torch.manual_seed(cfg.crop.seed)
    np.random.seed(cfg.crop.seed)

    esms = cfg.data.esm_list()
    cfg.model.n_esm = len(esms)
    cfg.finalize()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(cfg.train.out_root, f"scales_dit_{stamp}"
                           + (f"_{cfg.train.tag}" if cfg.train.tag else ""))
    os.makedirs(run_dir, exist_ok=True)
    cfg.save(os.path.join(run_dir, "config.yaml"))
    print(f"[run] {run_dir}")

    members, regions = load_members(cfg.data)
    sims = sims_from_members(members, {e: i for i, e in enumerate(esms)})
    short = [s["name"] for s in sims if s["y"].shape[1] < cfg.crop.window]
    if short:
        print(f"[data] {len(short)} trajectories shorter than a window ({cfg.crop.window} "
              f"months) skipped")
    sims = [s for s in sims if s["y"].shape[1] >= cfg.crop.window]
    if sims[0]["y"].shape[0] != 2 * len(regions):
        raise RuntimeError("channels != 2 x regions")
    tr_idx, va_idx = split_sims(sims, cfg)
    # our StandardScalers (training sims), for the inference API
    R = len(regions)
    tr_members = {"train": [dict(tas=sims[i]["y"][:R].T, pr=sims[i]["y"][R:].T,
                                 u=sims[i]["u"]) for i in tr_idx]}
    tas_sc, pr_sc, u_sc = fit_scalers(tr_members)
    for name, sc in (("y_scaler.out", tas_sc), ("pr_scaler.out", pr_sc), ("u_scaler.out", u_sc)):
        sc.save(os.path.join(run_dir, name))
    with open(os.path.join(run_dir, "regions.txt"), "w") as f:
        f.write("\n".join(regions))
    with open(os.path.join(run_dir, "train_scenarios.txt"), "w") as f:
        f.write("\n".join(members))
    with open(os.path.join(run_dir, "split.txt"), "w") as f:
        f.write("\n".join([f"train {sims[i]['name']}" for i in tr_idx]
                          + [f"val {sims[i]['name']}" for i in va_idx]))
    print(cfg.summary())
    val_groups = sorted({sims[i]["group"] for i in va_idx})
    print(f"[data] {len(sims)} trajectories, {len(regions)} regions; validation: "
          f"{', '.join(val_groups) if cfg.crop.split == 'group' else 'last member per scenario'}")
    train_from_sims(sims, cfg, run_dir, tr_idx, va_idx, (tas_sc, pr_sc, u_sc))


if __name__ == "__main__":
    main()
