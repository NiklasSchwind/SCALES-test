"""
Training loop for `multi_esm_elbo_dit.MultiESMELBODiT`.

Follows `ssm_dit_model.annual_elbo_dit_training.run_train` (EMA, LR schedule,
KL warm-up, non-finite guards, checkpoints, random encoder read length).
Differences:
  - data come per ESM ({name: arrays}); scalers and the frozen pattern
    scaling are fitted on the pooled training chunks of all ESMs. The
    ESM-specific part of the pattern is the model's dP(z_cnp);
  - each item carries a CNP context set: by default a window of the same
    length from another run (trajectory) of the same ESM (`cnp_context=
    "other_traj"`), see `MultiESMWindowDataset`;
  - ESMs are sampled with equal total weight per epoch (or `esm_weights`),
    whatever their number of chunks, and the sampler differs per rank;
  - validation is per ESM, with the CNP reading the window's own context
    (the inference setting); the reported val loss is the mean over ESMs,
    and the separation of the ESMs in z_cnp is printed each epoch;
  - the calendar month of a window includes its chunk's offset in the
    trajectory, and every item gets its own (as in the single-ESM loop
    with forcing history).
"""

import math
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

import proto_scales.ssm_model.scales_ssm as scales_ssm
from proto_scales.multi_esm_model.multi_esm_elbo_dit import (
    CKPT_PREFIX, MultiESMELBODiT, MultiESMForcedAnnualELBO)
from proto_scales.ssm_dit_model.annual_dit_training import LongHorizonWindowDataset, ModelEMA
from proto_scales.ssm_dit_model.annual_elbo_dit import (
    fit_pattern_scaling, load_matching, ssm_state_from_file)
from proto_scales.ssm_dit_model.annual_elbo_dit_training import ForcingHistoryWindowDataset
from proto_scales.ssm_dit_model.memory_kernel import MONTHS_PER_YEAR

_PS_KEYS = ("ps_weight", "ps_bias", "ps_fitted", "ps_pr_weight", "ps_pr_bias", "ps_pr_fitted")


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
class MultiESMWindowDataset(Dataset):
    """
    Super-windows from several ESMs. `esm_arrays`: list (one per ESM) of
    dicts with tas, pr, u [N, T, D] (normalised), offsets [N] (chunk start in
    its trajectory, months), traj [N] (trajectory id within the ESM) and,
    with `use_history`, u_pre [N, P, Du] (same P for all ESMs).

    Items are dicts: tas_c, pr_c, u_c, tas_f, pr_f, u_f, sm (calendar month
    of the window start, chunk offset included), esm (index), u_pre (with
    history), and the CNP context set cnp_tas, cnp_pr, cnp_u, cnp_sm.

    `cnp_context`:
      "other_traj"  a random `context_len` window from a chunk of another
                    trajectory of the same ESM (another chunk of the same one
                    if the ESM has a single trajectory);
      "same"        the item's own context (the inference setting; used for
                    validation).
    """

    def __init__(self, esm_arrays, context_len, horizon, stride=7, data_start_month=0,
                 trunc_frac=0.0, cnp_context="other_traj", use_history=True, seed=0):
        if cnp_context not in ("other_traj", "same"):
            raise ValueError(f"cnp_context must be 'other_traj' or 'same', got {cnp_context}")
        self.cnp_context = cnp_context
        self.use_history = bool(use_history)
        self.L = int(context_len)
        self.dsm = int(data_start_month) % MONTHS_PER_YEAR
        self.rng = np.random.default_rng(seed)
        self.subs, self.offsets, self.cands = [], [], []
        for e, a in enumerate(esm_arrays):
            kw = dict(context_len=context_len, horizon=horizon, stride=stride,
                      data_start_month=0)
            if self.use_history:
                ds = ForcingHistoryWindowDataset(a["tas"], a["pr"], a["u"], a["u_pre"],
                                                 a["offsets"], trunc_frac=trunc_frac,
                                                 seed=seed + 1000 * e, **kw)
            else:
                ds = LongHorizonWindowDataset(a["tas"], a["pr"], a["u"], **kw)
            self.subs.append(ds)
            self.offsets.append(np.asarray(a["offsets"], dtype=np.int64))
            traj = np.asarray(a["traj"])
            n = len(traj)
            cands = []
            for s in range(n):
                c = np.flatnonzero(traj != traj[s])
                if len(c) == 0:
                    c = np.flatnonzero(np.arange(n) != s)
                cands.append(c if len(c) else np.array([s]))
            self.cands.append(cands)
        self.cum = np.cumsum([0] + [len(d) for d in self.subs])
        self.n_items = np.diff(self.cum)

    def __len__(self):
        return int(self.cum[-1])

    def esm_indices(self, e):
        return range(int(self.cum[e]), int(self.cum[e + 1]))

    def _phase(self, e, s, st):
        return int((self.offsets[e][s] + st + self.dsm) % MONTHS_PER_YEAR)

    def __getitem__(self, idx):
        e = int(np.searchsorted(self.cum, idx, side="right") - 1)
        ds = self.subs[e]
        j = idx - int(self.cum[e])
        item = ds[j]
        s, st = ds.index[j]
        sm = self._phase(e, s, st)
        out = {"tas_c": item[0], "pr_c": item[1], "u_c": item[2],
               "tas_f": item[3], "pr_f": item[4], "u_f": item[5],
               "sm": np.int64(sm), "esm": np.int64(e)}
        if self.use_history:
            out["u_pre"] = item[7]
        if self.cnp_context == "same":
            out.update(cnp_tas=item[0], cnp_pr=item[1], cnp_u=item[2], cnp_sm=np.int64(sm))
        else:
            s2 = int(self.rng.choice(self.cands[e][s]))
            st2 = int(self.rng.integers(0, ds.T - self.L + 1))
            w = slice(st2, st2 + self.L)
            out.update(cnp_tas=ds.tas[s2][w], cnp_pr=ds.pr[s2][w], cnp_u=ds.u[s2][w],
                       cnp_sm=np.int64(self._phase(e, s2, st2)))
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
def _split(n, rng, frac=0.8):
    idx = rng.permutation(n)
    n_tr = max(1, int(frac * n))
    tr, va = idx[:n_tr], idx[n_tr:]
    return tr, (va if len(va) else tr[-1:])


def _pad_history(u_pre, P):
    """Left-pad [N, p, Du] to [N, P, Du] with its first value (= an earlier start)."""
    if u_pre.shape[1] == P:
        return u_pre
    return np.concatenate([np.repeat(u_pre[:, :1], P - u_pre.shape[1], axis=1), u_pre], axis=1)


def run_train(
    esm_data,
    esm_weights=None,
    use_history=True,
    hist_trunc_frac=0.0,
    context_len=120,
    enc_context_len=None,
    enc_context_min=None,
    horizon=1200,
    block_len=120,
    blocks_per_step=2,
    batch_size=8,
    epochs=200,
    lr=1e-4,
    weight_decay=1e-4,
    warmup_steps=500,
    # CNP / multi-ESM
    z_cnp_dim=4,
    cnp_r_dim=128,
    cnp_hidden=256,
    cnp_kl_weight=None,
    esm_cond_drop=0.0,
    cnp_context="other_traj",
    keep_ckpt_pattern=False,
    # ELBO latent process
    ssm_weights=None,
    scaler_run_dir=None,
    freeze_ssm=False,
    z_dim=16,
    rnn_hidden=64,
    trans_hidden=0,
    decay_efold_range=(1.0, 50.0),
    gated_decay=False,
    gate_hidden=32,
    monthly_encoder=True,
    enc_window_years=0,
    encoder_reads_pr=False,
    emission_hidden=0,
    pr_emission=False,
    pr_emission_hidden=64,
    reservoir_k=0,
    u_rnn_hidden=32,
    reservoir_tau_range=(2.0, 1000.0),
    z_forced=True,
    forced_readout_hidden=0,
    warming_taus=(1000.0,),
    cond_baseline=False,
    baseline_rank=32,
    pr_weight=1.0,
    pr_detach_z=True,
    dit_residual=False,
    rollout_obs_var=False,
    ssm_only=False,
    ctx_offset_std=0.0,
    nll_weight=1.0,
    kl_weight=5.0,
    kl_warmup_epochs=5,
    kl_free_bits=0.0,
    rollout_weight=1.0,
    detach_latents=True,
    pattern_ridge=1e-3,
    # DiT
    cond_dim=256,
    hidden=384,
    depth=8,
    heads=6,
    n_flow_steps=50,
    timescales_years=(1.0, 5.0, 20.0),
    learnable_timescales=True,
    field_memory_rank=32,
    # misc
    ema_decay=0.999,
    stride=7,
    data_start_month=0,
    grad_clip=1.0,
    run_dir=None,
    weights_file=None,
    weights_key="model",
    ckpt_every=10,
    seed=0,
):
    """
    `esm_data`: {esm_name: dict(tas, pr, u [N, T, D] raw; offsets [N];
    traj [N]; u_pre [N, P, Du] raw, needed with `use_history`)}.
    `esm_weights`: {esm_name: float}, relative sampling weight per ESM
    (default equal). Other arguments as `annual_elbo_dit_training.run_train`.

    Returns (ema_model, tas_scaler, pr_scaler, u_scaler, esm_names).
    """
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    use_cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if use_cuda else "gloo")
    world = dist.get_world_size()
    if use_cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}") if use_cuda else torch.device("cpu")
    is_main = local_rank == 0

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_split = np.random.default_rng(seed)

    names = list(esm_data)
    w_esm = np.array([float((esm_weights or {}).get(n, 1.0)) for n in names])
    dims = {(d["tas"].shape[-1], d["u"].shape[-1]) for d in esm_data.values()}
    if len(dims) != 1:
        raise ValueError(f"ESMs disagree on (regions, forcing dims): {dims}")
    Dy, Du = dims.pop()

    # ---- split (per ESM) ----------------------------------------------------
    splits = {n: _split(esm_data[n]["tas"].shape[0], rng_split) for n in names}

    # ---- scalers: pooled training chunks of all ESMs -------------------------
    if scaler_run_dir is not None:
        S = scales_ssm.StandardScaler
        tas_scaler, pr_scaler, u_scaler = (
            S.from_file(os.path.join(scaler_run_dir, f))
            for f in ("y_scaler.out", "pr_scaler.out", "u_scaler.out"))
        if is_main:
            print(f"[scalers] reusing scalers from {scaler_run_dir}")
    else:
        pool = lambda k: np.concatenate([esm_data[n][k][splits[n][0]] for n in names])
        tas_scaler = scales_ssm.StandardScaler().fit(pool("tas"))
        pr_scaler = scales_ssm.StandardScaler().fit(pool("pr"))
        u_scaler = scales_ssm.StandardScaler().fit(pool("u"))
    if run_dir is not None and is_main:
        tas_scaler.save(os.path.join(run_dir, "y_scaler.out"))
        pr_scaler.save(os.path.join(run_dir, "pr_scaler.out"))
        u_scaler.save(os.path.join(run_dir, "u_scaler.out"))
        with open(os.path.join(run_dir, "esms.txt"), "w") as f:
            f.write("\n".join(names))

    if use_history:
        P = max(esm_data[n]["u_pre"].shape[1] for n in names)
    elif hist_trunc_frac > 0:
        raise ValueError("hist_trunc_frac needs the forcing history (use_history)")

    def arrays(n, sel):
        d = esm_data[n]
        a = {"tas": tas_scaler.transform(d["tas"][sel]),
             "pr": pr_scaler.transform(d["pr"][sel]),
             "u": u_scaler.transform(d["u"][sel]),
             "offsets": d["offsets"][sel], "traj": d["traj"][sel]}
        if use_history:
            a["u_pre"] = u_scaler.transform(_pad_history(d["u_pre"][sel], P))
        return a

    tr_arrays = [arrays(n, splits[n][0]) for n in names]
    va_arrays = [arrays(n, splits[n][1]) for n in names]

    enc_context_len = context_len if enc_context_len is None else int(enc_context_len)
    enc_context_min = enc_context_len if enc_context_min is None else int(enc_context_min)
    if (enc_context_min % MONTHS_PER_YEAR or enc_context_min < context_len
            or enc_context_min > enc_context_len):
        raise ValueError(f"enc_context_min must be whole years in [context_len, "
                         f"enc_context_len] = [{context_len}, {enc_context_len}]")

    # ---- data ---------------------------------------------------------------
    ds_kw = dict(context_len=enc_context_len, horizon=horizon, stride=stride,
                 data_start_month=data_start_month, use_history=use_history)
    train_ds = MultiESMWindowDataset(tr_arrays, trunc_frac=hist_trunc_frac,
                                     cnp_context=cnp_context, seed=seed + 17 * local_rank,
                                     **ds_kw)
    val_ds = MultiESMWindowDataset(va_arrays, cnp_context="same", seed=seed, **ds_kw)
    item_w = np.concatenate([np.full(k, w / max(k, 1)) for k, w in zip(train_ds.n_items, w_esm)])
    gen = torch.Generator().manual_seed(seed + 101 * local_rank)
    n_per_epoch = max(batch_size, len(train_ds) // world)
    sampler = WeightedRandomSampler(torch.as_tensor(item_w, dtype=torch.double),
                                    num_samples=n_per_epoch, replacement=True, generator=gen)
    train_dl = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, drop_last=True)
    val_dls = [DataLoader(Subset(val_ds, val_ds.esm_indices(e)), batch_size=batch_size,
                          shuffle=False) for e in range(len(names))]
    if is_main:
        for e, n in enumerate(names):
            d = esm_data[n]
            print(f"[data] {n}: {len(np.unique(d['traj']))} runs, {d['tas'].shape[0]} chunks "
                  f"| train windows {train_ds.n_items[e]} | val windows {len(val_dls[e].dataset)} "
                  f"| sampling weight {w_esm[e] / w_esm.sum():.2f}")
        print(f"[data] {n_per_epoch} items per epoch and rank; super-window "
              f"{(enc_context_len + horizon) // MONTHS_PER_YEAR} yr (encoder context "
              f"{enc_context_len // MONTHS_PER_YEAR} yr, DiT context "
              f"{context_len // MONTHS_PER_YEAR} yr)")
        print(f"[data] CNP context in training: "
              f"{'a window from another run of the same ESM' if cnp_context == 'other_traj' else 'the window own context'}; "
              f"validation and inference: the window's own context")
        if not use_history:
            print("[data] no forcing history: the forcing pathway starts in equilibrium "
                  "at each window's context start")

    # ---- model --------------------------------------------------------------
    ssm = MultiESMForcedAnnualELBO(
        y_dim=Dy, u_dim=Du, z_cnp_dim=z_cnp_dim, cnp_r_dim=cnp_r_dim, cnp_hidden=cnp_hidden,
        z_dim=z_dim, rnn_hidden=rnn_hidden,
        trans_hidden=trans_hidden, decay_efold_range=decay_efold_range,
        gated_decay=gated_decay, gate_hidden=gate_hidden,
        monthly_encoder=monthly_encoder, enc_window_years=enc_window_years,
        encoder_reads_pr=encoder_reads_pr, emission_hidden=emission_hidden,
        pr_emission=pr_emission, pr_emission_hidden=pr_emission_hidden,
        reservoir_k=reservoir_k, u_rnn_hidden=u_rnn_hidden,
        reservoir_tau_range=tuple(reservoir_tau_range), z_forced=z_forced,
        forced_readout_hidden=forced_readout_hidden, warming_taus=tuple(warming_taus),
    )
    # Pooled pattern scaling (the shared part; dP(z_cnp) adds the ESM's own).
    tas_tr = np.concatenate([a["tas"] for a in tr_arrays])
    pr_tr = np.concatenate([a["pr"] for a in tr_arrays])
    u_tr = np.concatenate([a["u"] for a in tr_arrays])
    W_ps, b_ps, r2_ps = fit_pattern_scaling(tas_tr, u_tr, ridge=pattern_ridge)
    ssm.set_pattern_scaling(W_ps, b_ps)
    if pr_emission:
        W_pr, b_pr, _ = fit_pattern_scaling(pr_tr, u_tr, ridge=pattern_ridge)
        ssm.set_pr_pattern_scaling(W_pr, b_pr)
    if is_main:
        print(f"[pattern] pooled annual tas ~ u, {len(u_tr)} chunks: R^2 median "
              f"{np.median(r2_ps):.2f}")
        # How much an ESM's own pattern would gain over the pooled one: the
        # headroom dP(z_cnp) has to close.
        for n, a in zip(names, tr_arrays):
            _, _, r2_own = fit_pattern_scaling(a["tas"], a["u"], ridge=pattern_ridge)
            Y = a["tas"].shape[1] // MONTHS_PER_YEAR
            ann = lambda x: x[:, :Y * MONTHS_PER_YEAR].reshape(
                x.shape[0], Y, MONTHS_PER_YEAR, -1).mean(2).reshape(-1, x.shape[-1])
            t_a, u_a = ann(a["tas"]), ann(a["u"])
            res = t_a - (u_a @ W_ps.numpy().T + b_ps.numpy())
            r2_pool = 1.0 - res.var(0) / t_a.var(0).clip(1e-12)
            print(f"[pattern]   {n}: R^2 median pooled {np.median(r2_pool):.2f} "
                  f"vs own fit {np.median(r2_own):.2f}")

    def warm_state(sd, prefix=""):
        # Pattern buffers in a checkpoint belong to its own scalers and data;
        # keep the pooled fit unless asked otherwise.
        if keep_ckpt_pattern:
            return sd
        drop = {prefix + k for k in _PS_KEYS}
        return {k: v for k, v in sd.items() if k not in drop}

    if ssm_weights is not None:
        sd = warm_state(ssm_state_from_file(ssm_weights))
        if is_main:
            load_matching(ssm, sd, tag=f"ssm {ssm_weights}")
        else:
            own = ssm.state_dict()
            ssm.load_state_dict({k: v for k, v in sd.items()
                                 if k in own and own[k].shape == v.shape}, strict=False)
        if is_main and scaler_run_dir is None:
            print("[warn] --ssm_weights without --scaler_run_dir: the checkpoint was "
                  "trained in another run's normalised units")

    raw_model = MultiESMELBODiT(
        ssm=ssm, y_dim=Dy, u_dim=Du,
        cnp_kl_weight=cnp_kl_weight, esm_cond_drop=esm_cond_drop,
        context_len=context_len, block_len=block_len, freeze_ssm=freeze_ssm,
        cond_dim=cond_dim, hidden=hidden, depth=depth, heads=heads,
        n_flow_steps=n_flow_steps, timescales_years=timescales_years,
        learnable_timescales=learnable_timescales, field_memory_rank=field_memory_rank,
        nll_weight=nll_weight, kl_weight=kl_weight, kl_free_bits=kl_free_bits,
        rollout_weight=rollout_weight, detach_latents=detach_latents,
        dit_residual=dit_residual, pr_weight=pr_weight, pr_detach_z=pr_detach_z,
        enc_context_len=enc_context_len, rollout_obs_var=rollout_obs_var,
        ssm_only=ssm_only, ctx_offset_std=ctx_offset_std,
        cond_baseline=cond_baseline, baseline_rank=baseline_rank,
    ).to(device)

    if weights_file is not None:
        ckpt = torch.load(weights_file, map_location=device)
        if isinstance(ckpt, dict) and ("model" in ckpt or "ema" in ckpt):
            ckpt = ckpt[weights_key]
        loaded, *_ = load_matching(raw_model, warm_state(ckpt, prefix="ssm_encoder.ssm."),
                                   tag=f"warm start {weights_file}")
        if not loaded:
            raise RuntimeError(f"warm start from {weights_file} matched no model keys")

    n_blocks = raw_model.n_blocks(horizon)
    blocks_per_step = max(1, min(int(blocks_per_step), n_blocks))
    if is_main:
        print(f"[model] z_cnp dim {z_cnp_dim} (CNP r {cnp_r_dim}, hidden {cnp_hidden}); "
              f"KL to N(0, I) with beta {raw_model.cnp_kl_weight} per (years x regions)")
        print("[model] z_cnp -> pattern scaling dP(z_cnp) u + dc(z_cnp) and FiLM on the "
              "residual emission (tas" + (", pr" if pr_emission else "") + "); "
              "-> DiT adaLN via t_embed + esm_embed(z_cnp)"
              + (f", null-embedding dropout {esm_cond_drop}" if esm_cond_drop > 0 else ""))
        if ssm_only:
            print("[model] SSM-ONLY: latent process + CNP alone; DiT frozen and never run")
        if freeze_ssm:
            print("[model] latent process frozen, CNP encoder included; DiT reads mean z_cnp")
        n_par = sum(p.numel() for p in raw_model.parameters())
        n_tr = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        print(f"[model] params {n_par:,} | trainable {n_tr:,}")

    ddp_kw = {"device_ids": [local_rank], "output_device": local_rank} if use_cuda else {}
    model = DDP(raw_model, **ddp_kw)   # call model(...), not raw_model.loss(...)
    ema = ModelEMA(raw_model, decay=ema_decay)
    params = [p for p in raw_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_dl))

    def lr_at(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    def unpack(b):
        g = lambda k: b[k].to(device)
        main = (g("tas_c"), g("pr_c"), g("u_c"), g("tas_f"), g("pr_f"), g("u_f"))
        u_h = g("u_pre") if "u_pre" in b else None
        cnp = [g("cnp_tas"), g("cnp_pr"), g("cnp_u"), g("cnp_sm")]
        return main, b["sm"], u_h, cnp

    rng = np.random.default_rng(seed + local_rank)
    val_blocks = sorted({0, n_blocks - 1})
    best_val, best_state, global_step, n_skipped = float("inf"), None, 0, 0

    def beta_scale(epoch):
        return 1.0 if kl_warmup_epochs <= 0 else min(1.0, epoch / float(kl_warmup_epochs))

    for epoch in range(1, epochs + 1):
        raw_model.set_kl_beta_scale(beta_scale(epoch))
        model.train()
        tr_losses = []
        for batch in train_dl:
            (tas_c, pr_c, u_c, tas_f, pr_f, u_f), sm, u_h, cnp = unpack(batch)
            start_month = sm.to(device)     # one calendar phase per item
            blocks = rng.choice(n_blocks, size=blocks_per_step, replace=False).tolist()
            if enc_context_min < enc_context_len:
                L = int(rng.integers(enc_context_min // MONTHS_PER_YEAR,
                                     enc_context_len // MONTHS_PER_YEAR + 1)) * MONTHS_PER_YEAR
                if u_h is not None:
                    u_h = torch.cat([u_h, u_c[:, :-L]], dim=1)
                tas_c, pr_c, u_c = tas_c[:, -L:], pr_c[:, -L:], u_c[:, -L:]
                # The CNP reads as much as the encoder (whole years dropped
                # from the front keep the phase).
                cnp[:3] = [x[:, -L:] for x in cnp[:3]]

            loss, parts = model(tas_c, pr_c, u_c, tas_f, pr_f, u_f,
                                block_idx=blocks, start_month=start_month,
                                return_parts=True, u_pre=u_h, cnp_ctx=tuple(cnp))
            if not torch.isfinite(loss):
                n_skipped += 1
                if is_main and n_skipped <= 10:
                    bad = [k for k, v in parts.items() if not torch.isfinite(v)]
                    print(f"[warn] step {global_step}: non-finite loss, skipping ({bad or 'total'})")
                opt.zero_grad(set_to_none=True)
                global_step += 1
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = nn.utils.clip_grad_norm_(params, grad_clip)
            if not torch.isfinite(gnorm):
                n_skipped += 1
                if is_main and n_skipped <= 10:
                    print(f"[warn] step {global_step}: non-finite grad norm, skipping")
                opt.zero_grad(set_to_none=True)
                global_step += 1
                continue
            opt.step()
            sched.step()
            ema.update(raw_model)
            tr_losses.append(loss.item())
            global_step += 1
            if is_main and global_step % 100 == 0:
                extra = "".join(f" | {k} {float(v):.4f}" for k, v in parts.items())
                print(f"step {global_step} | loss {np.mean(tr_losses[-100:]):.4f}{extra} "
                      f"| lr {sched.get_last_lr()[0]:.2e}")

        # ---- validation: per ESM, CNP on the window's own context ------------
        model.eval()
        raw_model.set_kl_beta_scale(1.0)
        va_esm, mus = [], []
        with torch.no_grad():
            for e, dl in enumerate(val_dls):
                losses, mu_e = [], []
                for batch in dl:
                    (tas_c, pr_c, u_c, tas_f, pr_f, u_f), sm, u_h, cnp = unpack(batch)
                    B = tas_c.shape[0]
                    v = raw_model.loss(tas_c, pr_c, u_c, tas_f, pr_f, u_f,
                                       block_idx=val_blocks, start_month=sm.to(device),
                                       t=torch.linspace(0.0, 1.0, B, device=device),
                                       u_pre=u_h, cnp_ctx=tuple(cnp))
                    losses.append(v.item())
                    mu_e.append(raw_model.esm_latent(*cnp, sample=False)[1].cpu())
                va_esm.append(float(np.mean(losses)) if losses else float("nan"))
                mus.append(torch.cat(mu_e) if mu_e else torch.zeros(0, z_cnp_dim))

        if not tr_losses:
            raise RuntimeError(f"epoch {epoch}: every step was non-finite; the model diverged")
        tr_mean = float(np.mean(tr_losses))
        va_mean = float(np.nanmean(va_esm))
        if is_main:
            per = " ".join(f"{n} {v:.4f}" for n, v in zip(names, va_esm))
            skip = f" | skipped {n_skipped}" if n_skipped else ""
            print(f"epoch {epoch:03d} | train {tr_mean:.4f} | val {va_mean:.4f} ({per}){skip}")
            # Separation of the ESMs in z_cnp: between-ESM variance of the
            # means over the mean within-ESM variance (summed over dims).
            means = torch.stack([m.mean(0) for m in mus if len(m)])
            within = torch.stack([m.var(0, unbiased=False).sum() for m in mus if len(m)]).mean()
            between = means.var(0, unbiased=False).sum()
            print(f"[z_cnp] between/within {float(between / within.clamp(min=1e-12)):.1f} | "
                  + " | ".join(f"{n} " + ",".join(f"{x:+.2f}" for x in m.mean(0).tolist())
                               for n, m in zip(names, mus) if len(m)))

        if va_mean < best_val - 1e-5:
            best_val = va_mean
            best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        if run_dir is not None and is_main and epoch % ckpt_every == 0:
            ckpt_dir = os.path.join(run_dir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save({"model": raw_model.state_dict(), "ema": ema.state_dict()},
                       os.path.join(ckpt_dir, f"{CKPT_PREFIX}{epoch:04d}.pt"))

    if best_state is not None:
        ema.shadow.load_state_dict(best_state)
    if is_main:
        print(f"[done] best val {best_val:.4f}")
    return ema.shadow, tas_scaler, pr_scaler, u_scaler, names
