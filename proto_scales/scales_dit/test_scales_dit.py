"""Tests for scales_dit: python -m pytest proto_scales/scales_dit/test_scales_dit.py"""

import numpy as np
import pytest
import torch

from proto_scales.scales_dit.config import Config, load_config
from proto_scales.scales_dit.data import WindowDataset, annual
from proto_scales.scales_dit.gsat_encoder import GSATEncoder, pretrain, summary_features
from proto_scales.scales_dit.model import baseline_months, build_model, context_choices, monthly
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
    assert base.shape == (1, 20, 12, 2 * R)            # monthly baseline (default)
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
    # forecast months 36..85: month 36 is January of year 3, month 85 February of year 7
    mon = model.forced(g, annual=False)
    assert torch.allclose(base[:, 0], mon[:, 3, 0]) and torch.allclose(base[:, 49], mon[:, 7, 1])
    assert torch.allclose(model.forced(g), mon.mean(2))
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


def test_baseline_months_mapping():
    B, Y, C = 2, 4, 3
    base = torch.arange(B * Y * 12 * C, dtype=torch.float32).view(B, Y, 12, C)
    st = torch.tensor([0, 17])
    m = baseline_months(base, st, 30)
    for b in range(B):
        for k in range(30):
            mo = int(st[b]) + k
            assert torch.equal(m[b, k], base[b, mo // 12, mo % 12])
    ann = base.mean(2, keepdim=True)                       # P = 1: one value per year
    a = baseline_months(ann, st, 30)
    assert torch.equal(a[1, 0], ann[1, 1, 0]) and torch.equal(a[1, 7], ann[1, 2, 0])


def test_pretrain_learns_seasonal_pattern():
    """The monthly targets and the encoder output share the (month, channel) layout."""
    cfg = small_cfg()
    cfg.encoder.steps, cfg.encoder.seeds = 300, 1
    rng = np.random.default_rng(0)
    pat = np.arange(12)[:, None] * (np.arange(2 * R)[None] + 1) / 10.0      # [12, C]
    it = [dict(scenario=f"s{i % 2}", name=str(i), g=gsat(20, i),
               field=(np.tile(pat, (20, 1)) + 0.05 * rng.standard_normal((240, 2 * R))
                      ).astype(np.float32)) for i in range(4)]
    enc = pretrain(cfg.encoder, it[:3], it[3:], 2 * R, verbose=False)
    with torch.no_grad():
        base = enc(torch.tensor(it[3]["g"], dtype=torch.float32)[None])[0][0]   # [Y, 12, C]
    got = base.mean(0).numpy()
    # right layout: close to the pattern; a transposed (channel, month) layout
    # would correlate far worse
    assert np.corrcoef(got.ravel(), pat.ravel())[0, 1] > 0.97
    assert np.corrcoef(got.ravel(), pat.T.reshape(12, -1).ravel())[0, 1] < 0.9


def test_annual_encoder_option():
    cfg = small_cfg()
    cfg.encoder.monthly = False
    model = build_model(cfg, R).eval()
    g = torch.tensor(np.stack([gsat(20)]), dtype=torch.float32)
    assert model.encoder(g)[0].shape == (1, 20, 1, 2 * R)
    base, _ = model.encode(g, torch.tensor([5]), 30)
    assert torch.equal(base[0, 0], base[0, 6])           # months 5 and 11 share year 0
    assert not torch.equal(base[0, 6], base[0, 7])       # month 12 is year 1


def test_context_choices_and_draws():
    cfg = small_cfg()
    assert context_choices(cfg.dit) == [12, 24]
    cfg.dit.context_lengths = [36]
    with pytest.raises(ValueError):
        context_choices(cfg.dit)
    cfg.dit.context_lengths = []
    model = build_model(cfg, R).train()
    torch.manual_seed(0)
    draws = [model.draw_context() for _ in range(2000)]
    assert set(draws) == {0, 12, 24}
    assert abs(draws.count(0) / 2000 - cfg.dit.p_no_context) < 0.04


@pytest.mark.parametrize("n_ctx", [0, 7, 12, 24])
def test_loss_with_any_context(n_ctx):
    cfg = small_cfg()
    model = build_model(cfg, R).train()
    ds = WindowDataset(items(), 24, 48, stride=7)
    field, g, st = (torch.stack(x) for x in zip(*[ds[i] for i in range(3)]))
    loss = model(field, g, st, block_idx=[0, 1], n_ctx=n_ctx)
    loss.backward()
    assert torch.isfinite(loss)


def test_sample_without_context():
    cfg = small_cfg()
    model = build_model(cfg, R).eval()
    it = items(2, Y=20)
    g = torch.tensor(np.stack([t["g"] for t in it]), dtype=torch.float32)
    gen = torch.Generator().manual_seed(0)
    # 100 months from month 30: one window of 48 from the baseline alone, then blocks of 24
    out, base = model.sample(None, g, 30, 100, generator=gen, return_baseline=True)
    assert out.shape == (2, 100, 2 * R) and torch.isfinite(out).all()
    mon = model.forced(g, annual=False)
    assert torch.allclose(base[:, 0], mon[:, 2, 6])     # month 30 = July of year 2
    # a context shorter than context_len is used as it is
    ctx = torch.from_numpy(np.stack([t["field"][:7] for t in it]))
    assert model.sample(ctx, g, 0, 30).shape == (2, 30, 2 * R)


def test_residual_scale_and_roundtrip():
    cfg = small_cfg()
    model = build_model(cfg, R).eval()
    it = items(3, Y=20)                                  # noise std 0.3 around a GSAT ramp
    mean, sd = model.set_residual_scale(it)
    assert sd.shape == (12, 2 * R) and torch.equal(model.res_sd, sd)
    assert ((sd > 0.2) & (sd < 1.0)).all()               # residual of an untrained encoder
    field = torch.from_numpy(np.stack([t["field"][:60] for t in it]))
    g = torch.tensor(np.stack([t["g"] for t in it]), dtype=torch.float32)
    st = torch.tensor([0, 5, 13])
    base, _ = model.encode(g, st, 60)
    x = model.to_dit(field, base, st)
    assert torch.allclose(model.from_dit(x, base, st), field, atol=1e-5)
    # month 13 of the third trajectory is February: scaled by the February sd
    assert torch.allclose(x[2, 0], (field[2, 0] - base[2, 0]) / sd[1])
    cfg.dit.residual_norm = False
    m2 = build_model(cfg, R)
    assert m2.set_residual_scale(it) is None and torch.equal(m2.res_sd, torch.ones(12, 2 * R))


def _traj_model():
    from proto_scales.ssm_model.scales_ssm import StandardScaler
    cfg = small_cfg()
    model = build_model(cfg, R).eval()
    it = items(1, Y=20)[0]
    u_k = np.repeat(it["g"], 12)[:, None].astype(np.float32)          # monthly GSAT, K
    u_sc = StandardScaler().fit(u_k[None])
    model.set_u_scaler(u_sc)
    u_n = torch.tensor(u_sc.transform(u_k[None]), dtype=torch.float32)   # [1, T, 1]
    return model, it, u_n


def test_gsat_path_recovers_annual_gsat():
    model, it, u = _traj_model()
    g, st = model.gsat_path(u[:, :60], u[:, 60:96], u[:, 96:], start_month=0)
    np.testing.assert_allclose(g[0].numpy(), it["g"], rtol=1e-4, atol=1e-4)
    assert int(st[0]) == 60
    # no u_pre, history starting in July: padded to January, st = 6
    g2, st2 = model.gsat_path(None, u[:, 66:96], u[:, 96:], start_month=6)
    assert int(st2[0]) == 6 and g2.shape[1] == (6 + 240 - 66) // 12


def test_sample_blocks_matches_sample():
    model, it, u = _traj_model()
    f = torch.from_numpy(it["field"])[None]
    m0, m1, H = 36, 72, 60
    tas, pr = f[..., :R], f[..., R:]
    a_t, a_p, b_t, b_p = model.sample_blocks(
        tas[:, m0:m1], pr[:, m0:m1], u[:, m0:m1], u[:, m1:m1 + H], start_month=0,
        generator=torch.Generator().manual_seed(1), return_baseline=True, u_pre=u[:, :m0])
    g = torch.tensor(it["g"], dtype=torch.float32)[None]
    ref, base = model.sample(f[:, m0:m1], g, m0, H, generator=torch.Generator().manual_seed(1),
                             return_baseline=True)
    assert torch.allclose(torch.cat([a_t, a_p], -1), ref, atol=1e-4)
    assert torch.allclose(torch.cat([b_t, b_p], -1), base, atol=1e-4)
    # teacher forcing and ssm_mean
    t_t, t_p = model.sample_blocks(tas[:, m0:m1], pr[:, m0:m1], u[:, m0:m1], u[:, m1:m1 + H],
                                   u_pre=u[:, :m0], tas_fut_true=tas[:, m1:m1 + H],
                                   pr_fut_true=pr[:, m1:m1 + H])
    assert t_t.shape == (1, H, R) and torch.isfinite(t_t).all()
    s_t, s_p = model.ssm_mean(tas[:, m0:m1], pr[:, m0:m1], u[:, m0:m1], u[:, m1:m1 + H],
                              u_pre=u[:, :m0])
    assert s_t.shape == (1, H // 12, R)
    assert torch.allclose(s_t[0, 0], b_t[0, :12].mean(0), atol=1e-5)


def test_teacher_forcing_uses_true_context():
    """With a non-zero output layer (an untrained DiT outputs exactly 0 and
    ignores every context) the teacher-forced blocks read the true future."""
    model, it, u = _traj_model()
    torch.manual_seed(0)
    for prm in list(model.dit.final.parameters()) + [p for b in model.dit.blocks
                                                     for p in b.adaLN.parameters()]:
        torch.nn.init.normal_(prm, std=0.05)
    f = torch.from_numpy(it["field"])[None]
    tas, pr = f[..., :R], f[..., R:]
    m0, m1, H = 36, 72, 60
    args = (tas[:, m0:m1], pr[:, m0:m1], u[:, m0:m1], u[:, m1:m1 + H])
    kw = dict(u_pre=u[:, :m0])
    free = model.sample_blocks(*args, generator=torch.Generator().manual_seed(1), **kw)[0]
    tf = model.sample_blocks(*args, generator=torch.Generator().manual_seed(1), **kw,
                             tas_fut_true=tas[:, m1:m1 + H], pr_fut_true=pr[:, m1:m1 + H])[0]
    tf2 = model.sample_blocks(*args, generator=torch.Generator().manual_seed(1), **kw,
                              tas_fut_true=tas[:, m1:m1 + H] + 1.0, pr_fut_true=pr[:, m1:m1 + H])[0]
    nb = model.block_len
    assert torch.allclose(free[:, :nb], tf[:, :nb])          # block 0: same (true) context
    assert not torch.allclose(free[:, nb:], tf[:, nb:])      # later blocks: true vs generated
    assert not torch.allclose(tf[:, nb:], tf2[:, nb:])       # and they read the true future
    assert torch.allclose(tf[:, :nb], tf2[:, :nb])


def test_legacy_run_config(tmp_path):
    """A config.yaml from before encoder.monthly / dit.residual_norm / random
    context is rebuilt the way that run was trained."""
    import yaml
    from proto_scales.scales_dit.config import load_run_config
    d = Config().to_dict()
    for sec, key in (("encoder", "monthly"), ("dit", "residual_norm"), ("dit", "p_no_context"),
                     ("dit", "context_lengths")):
        del d[sec][key]
    d["dit"]["timescales_years"] = list(d["dit"]["timescales_years"])
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(d))
    cfg = load_run_config(tmp_path, verbose=False)
    assert not cfg.encoder.monthly and not cfg.dit.residual_norm and cfg.dit.p_no_context == 0
    assert cfg.dit.context_lengths == [cfg.dit.context_len]
    Config().save(tmp_path / "config.yaml")                   # a current run: today's values
    cfg = load_run_config(tmp_path, verbose=False)
    assert cfg.encoder.monthly and cfg.dit.residual_norm and cfg.dit.p_no_context == 0.2
