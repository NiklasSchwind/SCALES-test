"""
Per-item calendar phase in the DiT conditioning.

Windows in a training batch start in different calendar months. The month
embedding used to take one phase for the whole batch (the first item's), so
most items were conditioned on the wrong month; `start_month` may now be a
[B] tensor. These tests pin down that
  - an int and an all-equal tensor give identical results (old callers and
    checkpoints are unaffected: no parameter changed);
  - per-item phases equal running each item alone with its own int;
  - the forcing-history dataset counts the month from the trajectory start
    (chunk offset included).

Run: pytest proto_scales/ssm_dit_model/test_month_phase.py
"""

import numpy as np
import torch

from proto_scales.ssm_dit_model.annual_elbo_dit import build_model
from proto_scales.ssm_dit_model.annual_elbo_dit_training import ForcingHistoryWindowDataset
from proto_scales.ssm_dit_model.conditioning import month_index

B, R, U = 3, 3, 1
CTX, ENC, BLK, FUT = 24, 36, 12, 24
KW = dict(z_dim=4, rnn_hidden=8, reservoir_k=2, u_rnn_hidden=4, z_forced=False,
          pr_emission=True, pr_emission_hidden=8, dit_residual=True, cond_baseline=True,
          baseline_rank=4, context_len=CTX, block_len=BLK, enc_context_len=ENC,
          cond_dim=16, hidden=32, depth=2, heads=2, field_memory_rank=4, n_flow_steps=2)


def _model():
    torch.manual_seed(0)
    m = build_model(R, U, **KW).eval()
    with torch.no_grad():                 # adaLN-Zero outputs 0 until trained
        for p in m.dit.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return m


def _data():
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g)
    return (r(B, ENC, R), r(B, ENC, R), r(B, ENC, U), r(B, FUT, R), r(B, FUT, R), r(B, FUT, U))


def test_month_index():
    assert month_index(11, 3, "cpu").tolist() == [[11, 0, 1]]
    assert month_index(torch.tensor([0, 6]), 2, "cpu").tolist() == [[0, 1], [6, 7]]
    assert month_index(torch.tensor([5]), 2, "cpu").tolist() == [[5, 6]]


def test_int_and_equal_tensor_agree():
    m = _model()
    d = _data()
    t = torch.full((B,), 0.3)
    torch.manual_seed(3)                  # the flow-matching noise
    a = m.loss(*d, block_idx=[0, 1], start_month=4, t=t)
    torch.manual_seed(3)
    b = m.loss(*d, block_idx=[0, 1], start_month=torch.full((B,), 4), t=t)
    assert torch.equal(a, b)


def test_per_item_phase_equals_items_alone():
    m = _model()
    tc, pc, uc, _, _, uf = _data()
    sm = torch.tensor([0, 5, 9])
    tas, _ = m.sample_blocks(tc, pc, uc, uf, start_month=sm,
                             generator=torch.Generator().manual_seed(2))
    for i in range(B):
        # Same noise for item i: the batch draws noise for all items at once,
        # so rerun the full batch with item i's phase everywhere.
        tas_i, _ = m.sample_blocks(tc, pc, uc, uf, start_month=int(sm[i]),
                                   generator=torch.Generator().manual_seed(2))
        assert torch.allclose(tas[i], tas_i[i], atol=1e-6)
    tas_0, _ = m.sample_blocks(tc, pc, uc, uf, start_month=0,
                               generator=torch.Generator().manual_seed(2))
    assert not torch.allclose(tas[1], tas_0[1])     # the phase does reach the DiT


def test_state_dict_unchanged():
    m = _model()
    m2 = build_model(R, U, **KW)
    m2.load_state_dict(m.state_dict(), strict=True)


def test_history_dataset_phase_includes_chunk_offset():
    N, T = 2, ENC + FUT + 10
    z = np.zeros((N, T, R), np.float32)
    ds = ForcingHistoryWindowDataset(z, z, z[..., :1], np.zeros((N, 24, 1), np.float32),
                                     offsets=[0, 450], context_len=ENC, horizon=FUT,
                                     stride=7, data_start_month=2)
    for j, (s, st) in enumerate(ds.index):
        assert ds[j][6] == ([0, 450][s] + st + 2) % 12
