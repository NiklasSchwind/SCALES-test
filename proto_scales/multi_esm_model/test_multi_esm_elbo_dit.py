"""
Tests for the multi-ESM ELBO DiT.

  - identity at init: every z_cnp layer is zero-initialised, so a multi-ESM
    model loaded from a single-ESM state dict must reproduce it exactly (the
    warm starts rely on this);
  - z_cnp must actually reach the emission and the DiT once those layers
    are non-zero;
  - every new parameter must get a gradient in each training mode (full,
    ssm_only, frozen latent process); one that does not breaks DDP;
  - the CNP context set in training comes from another run of the same ESM.

Run: pytest proto_scales/multi_esm_model/test_multi_esm_elbo_dit.py
"""

import numpy as np
import pytest
import torch

from proto_scales.multi_esm_model.multi_esm_elbo_dit import build_model
from proto_scales.multi_esm_model.multi_esm_elbo_dit_training import MultiESMWindowDataset
from proto_scales.ssm_dit_model.annual_elbo_dit import build_model as build_single
from proto_scales.ssm_dit_model.annual_elbo_dit import load_matching

B, R, U = 2, 3, 1
CTX, ENC, BLK, FUT = 24, 36, 12, 24
KW = dict(z_dim=4, rnn_hidden=8, reservoir_k=2, u_rnn_hidden=4, z_forced=False,
          pr_emission=True, pr_emission_hidden=8, dit_residual=True, cond_baseline=True,
          baseline_rank=4, context_len=CTX, block_len=BLK, enc_context_len=ENC,
          cond_dim=16, hidden=32, depth=2, heads=2, field_memory_rank=4, n_flow_steps=2)
CNP = dict(z_cnp_dim=4, cnp_r_dim=8, cnp_hidden=16)
NEW = ("ssm_encoder.ssm.cnp.", "ssm_encoder.ssm.ps_delta", "ssm_encoder.ssm.film",
       "ssm_encoder.ssm.ps_pr_delta", "dit.esm_embed", "dit.esm_null")


def _data(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    return (r(B, ENC, R), r(B, ENC, R), r(B, ENC, U),
            r(B, FUT, R), r(B, FUT, R), r(B, FUT, U))


def _perturb_new(model, scale=0.5):
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k.startswith(NEW):
                p.add_(scale * torch.randn_like(p))


def test_identity_at_init():
    torch.manual_seed(0)
    single = build_single(R, U, **KW).eval()
    multi = build_model(R, U, **KW, **CNP).eval()
    load_matching(multi, single.state_dict())
    tc, pc, uc, _, _, uf = _data()
    z = torch.randn(B, CNP["z_cnp_dim"]) * 3.0
    t_s, p_s = single.ssm_mean(tc, pc, uc, uf)
    t_m, p_m = multi.ssm_mean(tc, pc, uc, uf, z_cnp=z)
    assert torch.allclose(t_s, t_m) and torch.allclose(p_s, p_m)
    out_s = single.sample_blocks(tc, pc, uc, uf, generator=torch.Generator().manual_seed(1))
    out_m = multi.sample_blocks(tc, pc, uc, uf, z_cnp=z,
                                generator=torch.Generator().manual_seed(1))
    for a, b in zip(out_s, out_m):
        assert torch.allclose(a, b, atol=1e-6)


def test_z_cnp_reaches_emission_and_dit():
    torch.manual_seed(0)
    m = build_model(R, U, **KW, **CNP).eval()
    _perturb_new(m)
    tc, pc, uc, _, _, uf = _data()
    z1, z2 = torch.zeros(B, 4), torch.ones(B, 4)
    assert not torch.allclose(m.ssm_mean(tc, pc, uc, uf, z_cnp=z1)[0],
                              m.ssm_mean(tc, pc, uc, uf, z_cnp=z2)[0])
    # DiT alone: the same baseline, different adaLN vector. An untrained
    # adaLN-Zero DiT outputs 0 whatever its conditioning, so perturb it all.
    with torch.no_grad():
        for p in m.dit.parameters():
            p.add_(0.1 * torch.randn_like(p))
    x = torch.randn(B, CTX + BLK, 2 * R)
    t = torch.full((B,), 0.5)
    cond = torch.randn(B, CTX + BLK, KW["cond_dim"])
    mask = torch.zeros(B, CTX + BLK, 1)
    m.dit.esm_vec = z1
    a = m.dit(x, t, cond, mask)
    m.dit.esm_vec = z2
    b = m.dit(x, t, cond, mask)
    m.dit.esm_vec = None
    assert not torch.allclose(a, b)


def test_emission_outside_condition_raises():
    m = build_model(R, U, **KW, **CNP)
    ssm = m.ssm_encoder.ssm
    with pytest.raises(RuntimeError):
        ssm.emit_mean(torch.zeros(B, 2, 4), torch.zeros(B, 2, U),
                      ssm.forcing_features(torch.zeros(B, 2, U)))


@pytest.mark.parametrize("mode", ["full", "ssm_only", "frozen"])
def test_new_parameters_get_gradients(mode):
    torch.manual_seed(0)
    kw = dict(KW, **CNP, esm_cond_drop=0.5)
    if mode == "ssm_only":
        kw["ssm_only"] = True
    if mode == "frozen":
        kw["freeze_ssm"] = True
    m = build_model(R, U, **kw).train()
    _perturb_new(m)       # zero-init last layers would hide missing paths
    tc, pc, uc, tf, pf, uf = _data()
    cnp_ctx = (tc, pc, uc, torch.tensor([0, 5]))
    loss, parts = m.loss(tc, pc, uc, tf, pf, uf, block_idx=[0, 1], return_parts=True,
                         cnp_ctx=cnp_ctx)
    assert torch.isfinite(loss)
    loss.backward()
    trainable = {k for k, p in m.named_parameters() if p.requires_grad}
    no_grad = [k for k, p in m.named_parameters()
               if k.startswith(NEW) and p.requires_grad and p.grad is None]
    assert not no_grad, no_grad
    if mode == "frozen":
        assert not any(k.startswith("ssm_encoder.") for k in trainable)
        assert "cnp_kl" not in parts
    else:
        assert any(k.startswith("ssm_encoder.ssm.cnp.") for k in trainable)
        assert "cnp_kl" in parts
    if mode == "ssm_only":
        assert not any(k.startswith("dit.") for k in trainable)


def test_esm_free_sampling():
    m = build_model(R, U, **KW, **CNP, esm_cond_drop=0.1).eval()
    tc, pc, uc, _, _, uf = _data()
    tas, pr = m.sample_blocks(tc, pc, uc, uf, start_month=3, esm_free=True)
    assert tas.shape == (B, FUT, R) and pr.shape == (B, FUT, R)
    assert m.dit.esm_vec is None and not m.dit.esm_off


def test_dataset_cnp_context_from_other_run():
    T, n_chunks = ENC + FUT + 30, 6
    arrays = []
    for e in range(2):
        traj = np.array([0, 0, 1, 1, 2, 2])
        offsets = np.array([0, 450, 0, 450, 0, 450])
        # Every value of a chunk encodes (ESM, run).
        tas = np.repeat((100 * e + traj)[:, None, None], T, 1).repeat(R, 2).astype(np.float32)
        arrays.append(dict(tas=tas, pr=tas.copy(), u=tas[..., :1].copy(),
                           u_pre=np.zeros((n_chunks, 24, 1), np.float32),
                           offsets=offsets, traj=traj))
    ds = MultiESMWindowDataset(arrays, context_len=ENC, horizon=FUT, stride=7)
    for i in range(len(ds)):
        it = ds[i]
        own = it["tas_c"][0, 0]
        other = it["cnp_tas"][0, 0]
        assert it["cnp_tas"].shape == (ENC, R)
        assert int(own) // 100 == int(other) // 100 == it["esm"]
        assert own != other
    # Chunk offsets enter the calendar phase (450 = 37 yr + 6 months).
    e0 = ds.subs[0]
    j = next(k for k, (s, st) in enumerate(e0.index) if s == 1 and st == 0)
    assert ds[j]["sm"] == 6
    same = MultiESMWindowDataset(arrays, context_len=ENC, horizon=FUT, cnp_context="same")
    it = same[0]
    assert np.array_equal(it["cnp_tas"], it["tas_c"]) and it["cnp_sm"] == it["sm"]


@pytest.mark.parametrize("mode", ["full", "ssm_only"])
def test_forced_readout_identity_and_gradients(mode):
    """The nonlinear forced readout works in the multi-ESM model too: zero at
    init (same output as without it), and every one of its parameters gets a
    gradient (DDP needs that)."""
    torch.manual_seed(0)
    base = build_model(R, U, **KW, **CNP).eval()
    kw = dict(KW, **CNP, forced_readout_hidden=8, warming_taus=(100.0, 1000.0))
    m = build_model(R, U, **kw).eval()
    m.load_state_dict(base.state_dict(), strict=False)
    ssm_b, ssm_m = base.ssm_encoder.ssm, m.ssm_encoder.ssm
    u, z = torch.randn(B, 20, U), torch.randn(B, 20, KW["z_dim"])
    c = torch.randn(B, CNP["z_cnp_dim"])
    with ssm_b.esm_condition(c, c), ssm_m.esm_condition(c, c):
        assert torch.allclose(ssm_b.emit_mean_field(z, u, ssm_b.forcing_features(u)),
                              ssm_m.emit_mean_field(z, u, ssm_m.forcing_features(u)), atol=1e-6)
    if mode == "ssm_only":
        kw["ssm_only"] = True
    m = build_model(R, U, **kw).train()
    tc, pc, uc, tf, pf, uf = _data()
    loss = m.loss(tc, pc, uc, tf, pf, uf, block_idx=[0, 1],
                  cnp_ctx=(tc, pc, uc, torch.tensor([0, 5])))
    loss.backward()
    ro = {k: p for k, p in m.named_parameters() if "forced_readout" in k}
    assert ro and all(p.grad is not None for p in ro.values())
