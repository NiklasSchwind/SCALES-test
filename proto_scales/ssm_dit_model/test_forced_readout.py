"""
Nonlinear forced readout (`forced_readout_hidden`) of `ForcedAnnualELBO`.

  - off by default: old state dicts load strictly and are detected as such;
  - warm-started from a model without it, the output is unchanged (zero init);
  - the warming integrators are equilibrium-started EMAs of u;
  - the readout gets gradients, and the loader detects it from the weights.

Run: pytest proto_scales/ssm_dit_model/test_forced_readout.py
"""

import numpy as np
import torch

from proto_scales.ssm_dit_model.annual_elbo_dit import (
    _PFX, build_model, load_matching, ssm_kwargs_from_state_dict)

B, R, U = 2, 3, 1
CTX, ENC, BLK, FUT = 24, 36, 12, 24
KW = dict(z_dim=4, rnn_hidden=8, reservoir_k=2, u_rnn_hidden=4, z_forced=False,
          pr_emission=True, pr_emission_hidden=8, dit_residual=True, cond_baseline=True,
          baseline_rank=4, context_len=CTX, block_len=BLK, enc_context_len=ENC,
          cond_dim=16, hidden=32, depth=2, heads=2, field_memory_rank=4, n_flow_steps=2)
NEW = dict(forced_readout_hidden=8, warming_taus=(50.0, 1000.0))


def _data(seed=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    return (r(B, ENC, R), r(B, ENC, R), r(B, ENC, U), r(B, FUT, R), r(B, FUT, R), r(B, FUT, U))


def _old():
    torch.manual_seed(0)
    m = build_model(R, U, **KW).eval()
    with torch.no_grad():                 # make the DiT and residual heads non-trivial
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return m


def test_old_state_dict_unchanged_and_detected():
    m = _old()
    sd = m.state_dict()
    assert not any("forced_readout" in k or "warming_taus" in k for k in sd)
    assert ssm_kwargs_from_state_dict(sd, R, U)["forced_readout_hidden"] == 0
    build_model(R, U, **KW).load_state_dict(sd, strict=True)


def test_warm_start_from_old_is_identical():
    old = _old()
    new = build_model(R, U, **KW, **NEW).eval()
    _, missing, unexpected, mismatched = load_matching(new, old.state_dict())
    assert not unexpected and not mismatched
    assert all("forced_readout" in k or "warming_taus" in k for k in missing)
    tc, pc, uc, _, _, uf = _data()
    a = old.sample_blocks(tc, pc, uc, uf, generator=torch.Generator().manual_seed(2))
    b = new.sample_blocks(tc, pc, uc, uf, generator=torch.Generator().manual_seed(2))
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-6)
    ssm_o, ssm_n = old.ssm_encoder.ssm, new.ssm_encoder.ssm
    u = torch.randn(B, 30, U)
    fo, fn = ssm_o.forcing_features(u), ssm_n.forcing_features(u)
    assert fn.shape[-1] == fo.shape[-1] + 2 and torch.allclose(fo, fn[..., :fo.shape[-1]])
    z = torch.randn(B, 30, KW["z_dim"])
    assert torch.allclose(ssm_o.emit_mean_field(z, u, fo), ssm_n.emit_mean_field(z, u, fn),
                          atol=1e-6)


def test_warming_integrator_is_equilibrium_ema():
    ssm = build_model(R, U, **KW, **NEW).ssm_encoder.ssm
    n = ssm.feat_dim
    const = ssm.forcing_features(torch.full((1, 40, U), 1.7))[..., n:]
    assert torch.allclose(const, torch.full_like(const, 1.7), atol=1e-5)
    g = np.r_[np.zeros(10), np.ones(200)]
    w = ssm.forcing_features(torch.tensor(g, dtype=torch.float32).reshape(1, -1, 1))[0, :, n:]
    for j, tau in enumerate(NEW["warming_taus"]):
        ref, s = [], 0.0
        a = 1 - np.exp(-1 / tau)
        for x in g:
            s = s + a * (x - s)
            ref.append(s)
        assert np.allclose(w[:, j].detach().numpy(), ref, atol=1e-5)
    # u_pre: the prefix shifts the integrator state, output stays aligned with u
    f_pre = ssm.forcing_features(torch.ones(1, 5, 1), torch.full((1, 50, 1), 3.0))
    assert f_pre.shape[1] == 5 and float(f_pre[0, 0, n + 1]) > 2.9


def test_readout_trains_and_is_detected():
    torch.manual_seed(0)
    m = build_model(R, U, **KW, **NEW)
    tc, pc, uc, tf, pf, uf = _data()
    loss = m.loss(tc, pc, uc, tf, pf, uf, block_idx=[0, 1], t=torch.full((B,), 0.3))
    loss = loss + m.ssm_aux_loss(tc, pc, uc, tf, pf, uf)[0]
    loss.backward()
    last = m.ssm_encoder.ssm.forced_readout[-1]
    assert last.weight.grad is not None and last.weight.grad.abs().sum() > 0
    kw = ssm_kwargs_from_state_dict(m.state_dict(), R, U)
    assert kw["forced_readout_hidden"] == 8 and kw["warming_taus"] == (50.0, 1000.0)
    m2 = build_model(R, U, **{**KW, **kw})
    m2.load_state_dict(m.state_dict(), strict=True)
