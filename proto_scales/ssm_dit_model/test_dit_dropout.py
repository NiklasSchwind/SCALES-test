"""
`dit_dropout`: dropout in the DiT blocks (attention weights, MLP hidden layer).

  - no parameters: state dicts are identical with and without it, old ones
    load strictly;
  - eval mode: deterministic and equal to the model without dropout;
  - training mode: the DiT output is stochastic with dropout, deterministic
    without, and gradients flow;
  - the loader accepts dit_dropout from config.txt.

Run: pytest proto_scales/ssm_dit_model/test_dit_dropout.py
"""

import torch

from proto_scales.ssm_dit_model.annual_elbo_dit import build_model, model_kwargs_from_config
from proto_scales.ssm_dit_model.dit import DiT1D

B, R, U = 2, 3, 1
CTX, ENC, BLK, FUT = 24, 36, 12, 24
KW = dict(z_dim=4, rnn_hidden=8, reservoir_k=2, u_rnn_hidden=4, z_forced=False,
          pr_emission=True, pr_emission_hidden=8, dit_residual=True, cond_baseline=True,
          cond_u=False, baseline_rank=4, context_len=CTX, block_len=BLK,
          enc_context_len=ENC, cond_dim=16, hidden=32, depth=2, heads=2,
          field_memory_rank=4, n_flow_steps=2)


def _data(seed=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    return (r(B, ENC, R), r(B, ENC, R), r(B, ENC, U), r(B, FUT, R), r(B, FUT, R), r(B, FUT, U))


def _pair(p=0.3):
    torch.manual_seed(0)
    a = build_model(R, U, **KW)
    with torch.no_grad():                 # the zero-initialised adaLN heads hide the blocks
        for q in a.parameters():
            q.add_(0.05 * torch.randn_like(q))
    b = build_model(R, U, **KW, dit_dropout=p)
    b.load_state_dict(a.state_dict(), strict=True)
    return a, b


def test_state_dict_unchanged():
    a, b = _pair()
    assert list(a.state_dict()) == list(b.state_dict())
    assert all(blk.dropout == 0.3 for blk in b.dit.blocks)
    assert all(blk.dropout == 0.0 for blk in a.dit.blocks)


def test_eval_is_deterministic_and_equal():
    a, b = _pair()
    a.eval(), b.eval()
    x = torch.randn(B, CTX + BLK, a.in_channels)
    t = torch.full((B,), 0.4)
    cond = torch.randn(B, CTX + BLK, b.dit.cond_embed.in_features)
    mask = torch.zeros(B, CTX + BLK, 1)
    with torch.no_grad():
        ya, yb1, yb2 = a.dit(x, t, cond, mask), b.dit(x, t, cond, mask), b.dit(x, t, cond, mask)
    assert torch.equal(yb1, yb2) and torch.allclose(ya, yb1, atol=1e-6)


def test_training_mode_is_stochastic_only_with_dropout():
    # on the backbone: the model's loss is random anyway (flow noise, z samples)
    a, b = _pair()
    a.train(), b.train()
    x = torch.randn(B, CTX + BLK, a.in_channels)
    t = torch.full((B,), 0.4)
    cond = torch.randn(B, CTX + BLK, b.dit.cond_embed.in_features)
    mask = torch.zeros(B, CTX + BLK, 1)
    assert torch.equal(a.dit(x, t, cond, mask), a.dit(x, t, cond, mask))
    torch.manual_seed(1)
    y1 = b.dit(x, t, cond, mask)
    torch.manual_seed(2)
    y2 = b.dit(x, t, cond, mask)
    assert not torch.allclose(y1, y2)
    # gradients still flow through the dropped-out blocks of the full model
    tc, pc, uc, tf, pf, uf = _data()
    b.zero_grad()
    b.loss(tc, pc, uc, tf, pf, uf, block_idx=[0, 1], t=torch.full((B,), 0.3)).backward()
    assert b.dit.blocks[0].mlp[0].weight.grad.abs().sum() > 0


def test_backbone_default_and_config():
    d = DiT1D(in_channels=4, cond_dim=3, max_len=8, hidden=16, depth=1, heads=2)
    assert d.blocks[0].dropout == 0.0 and d.blocks[0].attn.dropout == 0.0
    kw = model_kwargs_from_config({"dit_dropout": 0.1, "hidden": 32})
    assert kw["dit_dropout"] == 0.1
