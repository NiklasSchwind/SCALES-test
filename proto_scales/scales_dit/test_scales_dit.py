"""Tests for scales_dit: python -m pytest proto_scales/scales_dit/test_scales_dit.py"""

import numpy as np
import pytest
import torch

from proto_scales.scales_dit.config import Config, load_config
from proto_scales.scales_dit.data import WindowDataset, annual
from proto_scales.scales_dit.gsat_encoder import GSATEncoder, pretrain, summary_features
from proto_scales.scales_dit.model import build_model, monthly
from proto_scales.ssm_dit_model.gsat_history_nn import summary_features as np_summary

R = 3


def small_cfg(**dit):
    cfg = Config()
    cfg.encoder.seeds, cfg.encoder.steps, cfg.encoder.val_every = 2, 20, 5
    cfg.encoder.log_every = 0
    cfg.dit.hidden, cfg.dit.depth, cfg.dit.heads, cfg.dit.cond_dim = 24, 1, 2, 16
    cfg.dit.context_len, cfg.dit.block_len, cfg.dit.n_flow_steps = 24, 24, 3
    for k, v in dit.items():
        setattr(cfg.dit, k, v)
    return cfg


def gsat(Y, seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(0.02 + 0.05 * rng.standard_normal(Y))


def test_features_match_study():
    g = gsat(120)
    for clock in ((), ("t", "cum", "mean"), ("cum",)):
        a = summary_features(torch.tensor(g)[None], clock)[0].numpy()
        b = np_summary(g, clock if clock else False)
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)


def test_encoder_is_causal():
    enc = GSATEncoder(2 * R, hidden=16, heads=4, seeds=2).eval()
    g = torch.tensor(np.stack([gsat(80), gsat(80, 1)]), dtype=torch.float32)
    g2 = g.clone()
    g2[:, 50:] += 1.0
    with torch.no_grad():
        a, ha = enc(g)
        b, hb = enc(g2)
    assert torch.allclose(a[:, :50], b[:, :50], atol=1e-5)
    assert torch.allclose(ha[:, :50], hb[:, :50], atol=1e-5)
    assert not torch.allclose(a[:, 50:], b[:, 50:])
    assert ha.shape[-1] == enc.h_dim == 32


def test_monthly_mapping():
    x = torch.arange(10.0).view(1, 10, 1).expand(2, -1, -1)
    st = torch.tensor([0, 17])
    m = monthly(x, st, 30)[..., 0]
    assert m[0, :12].eq(0).all() and m[0, 12:24].eq(1).all()
    assert m[1, 0] == 1 and m[1, 6] == 1 and m[1, 7] == 2      # month 24 starts year 2


def items(n=4, Y=20):
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        g = gsat(Y, i)
        f = (np.repeat(g, 12)[:, None] * np.ones(2 * R) +
             0.3 * rng.standard_normal((12 * Y, 2 * R))).astype(np.float32)
        out.append(dict(scenario=f"s{i % 2}", name=f"s{i % 2}:{i}", field=f, g=g))
    return out


def test_pretrain_and_windows():
    cfg = small_cfg()
    it = items()
    enc = pretrain(cfg.encoder, it[:3], it[3:], 2 * R, verbose=False)
    assert not enc.training
    base, _ = enc(torch.tensor(it[3]["g"], dtype=torch.float32)[None])
    assert base.shape == (1, 20, 2 * R)
    ds = WindowDataset(it, 24, 48, stride=7)
    f, g, st = ds[5]
    assert f.shape == (72, 2 * R) and g.shape == (20,)
    k, s0 = ds.index[5]
    assert torch.equal(f, torch.from_numpy(it[k]["field"][s0:s0 + 72])) and int(st) == s0
    np.testing.assert_allclose(ds.weights.reshape(-1).sum(), 1.0)


@pytest.mark.parametrize("cond", [["baseline"], ["baseline", "hidden"]])
def test_loss_and_frozen_encoder(cond):
    cfg = small_cfg(cond=cond)
    model = build_model(cfg, R)
    model.train()
    assert not model.encoder.training
    ds = WindowDataset(items(), 24, 48, stride=7)
    field = torch.stack([ds[i][0] for i in range(4)])
    g = torch.stack([ds[i][1] for i in range(4)])
    st = torch.stack([ds[i][2] for i in range(4)])
    loss, parts = model(field, g, st, block_idx=[0, 1], return_parts=True)
    loss.backward()
    assert torch.isfinite(loss) and "flow_blk1" in parts
    assert all(p.grad is None for p in model.encoder.parameters())
    assert model.dit.blocks[0].adaLN[-1].weight.grad is not None


def test_finetune_encoder_gets_gradient():
    cfg = small_cfg()
    cfg.encoder.freeze = False
    model = build_model(cfg, R).train()
    ds = WindowDataset(items(), 24, 48, stride=7)
    field, g, st = (torch.stack(x) for x in zip(*[ds[i] for i in range(2)]))
    loss, parts = model(field, g, st, return_parts=True)
    loss.backward()
    assert "encoder_mse" in parts
    assert model.encoder.nets[0].head.weight.grad is not None


def test_sample_shapes_and_baseline():
    cfg = small_cfg()
    model = build_model(cfg, R).eval()
    it = items(2, Y=20)
    g = torch.tensor(np.stack([t["g"] for t in it]), dtype=torch.float32)
    ctx = torch.from_numpy(np.stack([t["field"][:36] for t in it]))
    gen = torch.Generator().manual_seed(0)
    out, base = model.sample(ctx, g, 0, 50, generator=gen, return_baseline=True)
    assert out.shape == (2, 50, 2 * R) and base.shape == (2, 50, 2 * R)
    # the baseline of the forecast months 36..85 is the annual forced response of years 3..7
    ann = model.forced(g)
    assert torch.allclose(base[:, 0], ann[:, 3]) and torch.allclose(base[:, 49], ann[:, 7])
    # only the last context_len months of the context matter
    ctx2 = ctx.clone()
    ctx2[:, :12] += 5.0
    out2 = model.sample(ctx2, g, 0, 50, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(out, out2)
    with pytest.raises(ValueError):
        model.sample(ctx, g[:, :5], 0, 50)


def test_annual():
    x = np.arange(30.0)
    np.testing.assert_allclose(annual(x), [5.5, 17.5])


def test_config_roundtrip(tmp_path):
    cfg = load_config(None, ["dit.dropout=0.3", "encoder.clock=[cum]", "train.tag=x"])
    p = tmp_path / "c.yaml"
    cfg.save(p)
    assert load_config(p) == cfg
    with pytest.raises(KeyError):
        load_config(None, ["dit.dropuot=0.3"])
