"""
`cond_u=False`: the DiT conditioning without the instantaneous GSAT.

  - default (cond_u=True) is unchanged: old state dicts load strictly;
  - without u the model trains and samples, and the DiT output does not
    depend on u_fut except through the baseline;
  - the loader detects it from the weights, without config.txt.

Run: pytest proto_scales/ssm_dit_model/test_cond_u.py
"""

import numpy as np
import torch

from proto_scales.ssm_dit_model.annual_elbo_dit import build_model, load_elbo_dit_annual
from proto_scales.ssm_model.scales_ssm import StandardScaler

B, R, U = 2, 3, 1
CTX, ENC, BLK, FUT = 24, 36, 12, 24
KW = dict(z_dim=4, rnn_hidden=8, reservoir_k=2, u_rnn_hidden=4, z_forced=False,
          pr_emission=True, pr_emission_hidden=8, dit_residual=False, cond_baseline=True,
          baseline_rank=4, context_len=CTX, block_len=BLK, enc_context_len=ENC,
          cond_dim=16, hidden=32, depth=2, heads=2, field_memory_rank=4, n_flow_steps=2)


def _data(seed=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    return (r(B, ENC, R), r(B, ENC, R), r(B, ENC, U), r(B, FUT, R), r(B, FUT, R), r(B, FUT, U))


def test_default_unchanged():
    torch.manual_seed(0)
    a = build_model(R, U, **KW)
    b = build_model(R, U, **KW, cond_u=True)
    b.load_state_dict(a.state_dict(), strict=True)
    w = a.state_dict()["cond_builder.proj.0.weight"]
    w2 = build_model(R, U, **KW, cond_u=False).state_dict()["cond_builder.proj.0.weight"]
    assert w.shape[1] == w2.shape[1] + U


def test_trains_and_samples_without_u():
    torch.manual_seed(0)
    m = build_model(R, U, **KW, cond_u=False)
    with torch.no_grad():                 # the DiT's zero-initialised heads block gradients
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    tc, pc, uc, tf, pf, uf = _data()
    loss = m.loss(tc, pc, uc, tf, pf, uf, block_idx=[0, 1], t=torch.full((B,), 0.3))
    loss.backward()
    assert m.cond_builder.proj[0].weight.grad.abs().sum() > 0
    m.eval()
    out = m.sample_blocks(tc, pc, uc, uf, generator=torch.Generator().manual_seed(2))
    assert all(torch.isfinite(o).all() for o in out if o is not None)


def test_loader_detects_from_weights(tmp_path):
    torch.manual_seed(0)
    m = build_model(R, U, **KW, cond_u=False)
    torch.save(m.state_dict(), tmp_path / "model_out")
    cfg = {k: v for k, v in KW.items() if k not in ("reservoir_k", "u_rnn_hidden", "z_forced",
                                                   "pr_emission", "pr_emission_hidden",
                                                   "cond_baseline")}
    (tmp_path / "config.txt").write_text("\n".join(f"{k}={v}" for k, v in cfg.items()))
    x = np.random.randn(1, 50, R)
    for name, arr in (("y_scaler.out", x), ("pr_scaler.out", x),
                      ("u_scaler.out", np.random.randn(1, 50, U))):
        StandardScaler().fit(arr).save(str(tmp_path / name))
    loaded, *_ = load_elbo_dit_annual(str(tmp_path), R, U, device="cpu")
    assert loaded.cond_builder.cond_u is False
