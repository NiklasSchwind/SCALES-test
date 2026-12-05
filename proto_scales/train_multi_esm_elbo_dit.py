"""
Train the multi-ESM ELBO-latent outpainting DiT (`multi_esm_model.multi_esm_elbo_dit`).

Same arguments as `train_annual_elbo_dit.py` (the parser is shared), plus the
ESM list and the CNP options below. Data loading per ESM is that script's
`load_data`, on `<data_root>/<ESM>`; each ESM uses whichever of the training
scenarios it has.

Suggested sequence (see the module docstring of multi_esm_elbo_dit):

  1. latent process + CNP alone, warm-started from the single-ESM SSM
     torchrun --nproc_per_node=1 -m proto_scales.train_multi_esm_elbo_dit --cluster IIASA \\
         --ssm_only --ssm_weights <single-ESM run>/model_out --pr_emission --dit_residual \\
         --enc_context_len 600 ...
  2. DiT on the frozen latent process, warm-started from the single-ESM DiT
     ... --freeze_ssm --ssm_weights <run 1>/model_out --scaler_run_dir <run 1> \\
         --weights_file <single-ESM run>/model_out ...
  3. leave-one-ESM-out: the same with --esms listing four of the five.
"""

import faulthandler
import os
import traceback
from datetime import datetime

import numpy as np
import torch

import proto_scales.multi_esm_model.multi_esm_elbo_dit_training as training
from proto_scales.train_annual_elbo_dit import TRAIN_SCENARIOS, build_arg_parser, load_data

ESMS = ['CanESM5', 'ACCESS-ESM1-5', 'MPI-ESM1-2-LR', 'MIROC6', 'IPSL-CM6A-LR']
DATA_ROOT = {"IIASA": "/projects/icigroup/CMIP6/cmip6-ng-inc-oceans",
             "ASC": "/gpfs/data/fs73093/kain/CMIP6/cmip6-ng-inc-oceans"}


def add_multi_esm_args(p):
    g = p.add_argument_group("multi-ESM / CNP")
    g.add_argument("--esms", nargs="+", default=ESMS,
                   help="ESMs to train on (leave one out for a held-out test)")
    g.add_argument("--esm_weights", nargs="+", type=float, default=None,
                   help="Relative sampling weight per ESM, in --esms order (default: equal, "
                        "whatever the number of chunks)")
    g.add_argument("--data_root", type=str, default=None,
                   help="Directory with one sub-directory per ESM (default: by --cluster)")
    g.add_argument("--z_cnp_dim", type=int, default=4, help="Dimension of the CNP latent")
    g.add_argument("--cnp_r_dim", type=int, default=128,
                   help="Width of the aggregated CNP representation")
    g.add_argument("--cnp_hidden", type=int, default=256, help="Hidden width of the CNP MLPs")
    g.add_argument("--cnp_kl_weight", type=float, default=None,
                   help="beta for KL(q(z_cnp) || N(0, I)), per (years x regions) like the "
                        "ELBO (default: --kl_weight)")
    g.add_argument("--esm_cond_drop", type=float, default=0.0,
                   help="Probability of replacing the DiT's ESM embedding by a learned null "
                        "vector in training; > 0 enables sample_blocks(esm_free=True) to "
                        "measure what z_cnp adds in the DiT")
    g.add_argument("--cnp_context", choices=["other_traj", "same"], default="other_traj",
                   help="CNP context set in training: a window from another run of the same "
                        "ESM (default), or the window's own context as at inference")
    g.add_argument("--keep_ckpt_pattern", action="store_true",
                   help="With --ssm_weights / --weights_file, keep the checkpoint's pattern "
                        "scaling instead of the pooled multi-ESM fit")
    return p


def load_esm(path, scenarios, n, n_skip):
    tas, pr, u, u_pre, offsets, traj = load_data(path, scenarios, n=n, n_skip=n_skip,
                                                 with_history=True, return_traj=True)
    return dict(tas=tas, pr=pr, u=u, u_pre=u_pre, offsets=offsets, traj=traj)


if __name__ == "__main__":
    faulthandler.enable()
    _local_rank = int(os.environ.get("LOCAL_RANK", 0))
    p = add_multi_esm_args(build_arg_parser())
    p.description = "Multi-ESM ELBO-latent outpainting DiT with a CNP latent per ESM"
    args = p.parse_args()
    if args.ssm_only and args.freeze_ssm:
        p.error("--ssm_only with --freeze_ssm leaves nothing to train")
    if args.dit_residual and not args.pr_emission:
        p.error("--dit_residual needs --pr_emission")
    if args.esm_weights is not None and len(args.esm_weights) != len(args.esms):
        p.error("--esm_weights needs one value per --esms entry")
    enc_ctx = args.enc_context_len or args.context_len
    if args.chunk_len < enc_ctx + args.horizon:
        p.error(f"--chunk_len {args.chunk_len} < encoder context + horizon "
                f"({enc_ctx + args.horizon})")

    root = args.data_root or DATA_ROOT.get(args.cluster)
    if root is None:
        p.error("give --cluster IIASA|ASC or --data_root")
    scenarios = [s for s in TRAIN_SCENARIOS + args.add_data if s not in args.rm_data]

    esm_data = {}
    for esm in args.esms:
        path = os.path.join(root, esm)
        print(f"[data] loading {esm} from {path}")
        esm_data[esm] = load_esm(path, scenarios, args.chunk_len, args.chunk_skip)
        d = esm_data[esm]
        print(f"[data]   tas {d['tas'].shape} | runs {len(np.unique(d['traj']))}")

    run_dir = os.path.join("outputs_ssm_scales",
                           "multi_esm_elbo_dit_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "train_scenarios.txt"), "w") as f:
        f.write("\n".join(scenarios))
    with open(os.path.join(run_dir, "config.txt"), "w") as f:
        for k, v in sorted(vars(args).items()):
            f.write(f"{k}={v}\n")

    try:
        model, tas_scaler, pr_scaler, u_scaler, names = training.run_train(
            esm_data,
            esm_weights=(dict(zip(args.esms, args.esm_weights))
                         if args.esm_weights is not None else None),
            use_history=args.forcing_history,
            hist_trunc_frac=args.hist_trunc_frac if args.forcing_history else 0.0,
            context_len=args.context_len, enc_context_len=args.enc_context_len,
            enc_context_min=args.enc_context_min, horizon=args.horizon,
            block_len=args.block_len, blocks_per_step=args.blocks_per_step,
            batch_size=args.batch_size, epochs=args.epochs, lr=args.lr,
            weight_decay=args.weight_decay, warmup_steps=args.warmup_steps,
            z_cnp_dim=args.z_cnp_dim, cnp_r_dim=args.cnp_r_dim, cnp_hidden=args.cnp_hidden,
            cnp_kl_weight=args.cnp_kl_weight, esm_cond_drop=args.esm_cond_drop,
            cnp_context=args.cnp_context, keep_ckpt_pattern=args.keep_ckpt_pattern,
            ssm_weights=args.ssm_weights, scaler_run_dir=args.scaler_run_dir,
            freeze_ssm=args.freeze_ssm,
            z_dim=args.z_dim, rnn_hidden=args.rnn_hidden, trans_hidden=args.trans_hidden,
            decay_efold_range=tuple(args.decay_efold),
            gated_decay=args.gated_decay, gate_hidden=args.gate_hidden,
            monthly_encoder=args.monthly_encoder, enc_window_years=args.enc_window_years,
            encoder_reads_pr=args.encoder_reads_pr, emission_hidden=args.emission_hidden,
            pr_emission=args.pr_emission, pr_emission_hidden=args.pr_emission_hidden,
            reservoir_k=args.reservoir_k, u_rnn_hidden=args.u_rnn_hidden,
            reservoir_tau_range=tuple(args.reservoir_tau), z_forced=args.z_forced,
            forced_readout_hidden=args.forced_readout_hidden,
            warming_taus=tuple(args.warming_taus),
            cond_baseline=args.cond_baseline, baseline_rank=args.baseline_rank,
            pr_weight=args.pr_weight, pr_detach_z=args.pr_detach_z,
            dit_residual=args.dit_residual, rollout_obs_var=args.rollout_obs_var,
            ssm_only=args.ssm_only, ctx_offset_std=args.ctx_offset_std,
            nll_weight=args.nll_weight, kl_weight=args.kl_weight,
            kl_warmup_epochs=args.kl_warmup_epochs, kl_free_bits=args.kl_free_bits,
            rollout_weight=args.rollout_weight, detach_latents=args.detach_latents,
            pattern_ridge=args.pattern_ridge,
            cond_dim=args.cond_dim, hidden=args.hidden, depth=args.depth, heads=args.heads,
            n_flow_steps=args.n_flow_steps, timescales_years=tuple(args.timescales),
            learnable_timescales=not args.fixed_timescales,
            field_memory_rank=args.field_memory_rank,
            ema_decay=args.ema_decay, stride=args.stride,
            data_start_month=args.data_start_month,
            run_dir=run_dir, weights_file=args.weights_file, weights_key=args.weights_key,
            ckpt_every=args.ckpt_every,
        )
    except Exception:
        print(f"[Rank {_local_rank}] run_train failed:", flush=True)
        traceback.print_exc()
        raise

    torch.save(model.state_dict(), os.path.join(run_dir, "model_out"))
    print("saved to", run_dir)
