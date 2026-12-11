"""Tests for scales_dit: python -m pytest proto_scales/scales_dit_archive/test_scales_dit.py"""

import numpy as np
import pytest
import torch

from proto_scales.scales_dit_archive.config import Config, load_config
from proto_scales.scales_dit_archive.data import WindowDataset, annual
from proto_scales.scales_dit_archive.gsat_encoder import GSATEncoder, pretrain, summary_features
from proto_scales.scales_dit_archive.model import baseline_months, build_model, context_choices, monthly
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
    cfg = small_cfg(residual=True)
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
    from proto_scales.scales_dit_archive.config import load_run_config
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


# ─────────────────────────────── multi-ESM ───────────────────────────────────
def esm_items(n_per=6, Y=30, slopes=(1.0, -1.0)):
    """Two synthetic ESMs that differ only in the pattern per degree (slope),
    with the SAME GSAT paths: only z_cnp can tell them apart (with ESM-specific
    paths the Transformer recognises the ESM from the path and ignores z)."""
    rng = np.random.default_rng(1)
    out = []
    for e, a in enumerate(slopes):
        for i in range(n_per):
            g = gsat(Y, i)
            f = (a * np.repeat(g, 12)[:, None] * np.ones(2 * R)
                 + 0.1 * rng.standard_normal((12 * Y, 2 * R))).astype(np.float32)
            out.append(dict(scenario=f"E{e}/s{i % 2}", esm=f"E{e}", name=f"E{e}/s{i % 2}:{i}",
                            field=f, g=g))
    return out


def multi_cfg(**dit):
    cfg = small_cfg(**dit)
    cfg.cnp.z_dim, cfg.cnp.context_len, cfg.cnp.r_dim, cfg.cnp.hidden = 2, 60, 16, 32
    cfg.encoder.hidden, cfg.encoder.heads, cfg.encoder.steps = 16, 4, 300
    cfg.encoder.lr = 3e-3
    return cfg


def test_group_weights_balance_esms():
    from proto_scales.scales_dit_archive.data import group_weights
    esm = ["A"] * 6 + ["B"] * 2
    scen = ["a1"] * 4 + ["a2"] * 2 + ["b1"] * 2
    w = group_weights(esm, scen)
    assert np.isclose(w.sum(), 1.0)
    assert np.isclose(w[:6].sum(), 0.5) and np.isclose(w[6:].sum(), 0.5)
    assert np.isclose(w[:4].sum(), 0.25) and np.isclose(w[4:6].sum(), 0.25)
    # one ESM: the old per-scenario weights
    w1 = group_weights([""] * 6, scen[:6])
    assert np.isclose(w1[:4].sum(), 0.5)


def test_cnp_sampler_other_trajectory_same_esm():
    from proto_scales.scales_dit_archive.data import CNPContextSampler
    it = esm_items()
    smp = CNPContextSampler(it, 60, seed=0)
    for t in it:
        for _ in range(5):
            f, g, st = smp.draw(t["esm"], t["name"])
            src = [s for s in it if np.array_equal(s["g"], g)
                   and np.array_equal(s["field"][st:st + 60], f)]
            assert len(src) == 1 and src[0]["esm"] == t["esm"] and src[0]["name"] != t["name"]
            assert f.shape == (60, 2 * R) and np.array_equal(f, src[0]["field"][st:st + 60])


def test_multi_pretrain_separates_esms():
    from proto_scales.scales_dit_archive.data import CNPContextSampler
    from proto_scales.scales_dit_archive.gsat_encoder import z_separation
    cfg = multi_cfg()
    it = esm_items()
    smp = CNPContextSampler(it, cfg.cnp.context_len, seed=0)
    torch.manual_seed(0)
    enc = pretrain(cfg.encoder, it, [], 2 * R, verbose=False, cc=cfg.cnp, sampler=smp)
    sep, _ = z_separation(enc, it, smp)
    assert min(sep.values()) > 1.5, sep
    # the same GSAT path, conditioned on each ESM: the baseline follows its slope
    g = torch.tensor(gsat(30, 2), dtype=torch.float32)[None]          # a path of both ESMs
    with torch.no_grad():
        outs = []
        for e in ("E0", "E1"):
            ctx = smp.batch([t for t in it if t["esm"] == e][:1], fixed_seed=3)
            outs.append(enc(g, enc.posterior(*ctx)[0])[0].mean((2, 3))[0, -10:].mean())
    late = float(g[0, -10:].mean())
    # opposite signs, each a sizeable part of +-late (short training)
    assert outs[0] > 0.3 * late and outs[1] < -0.3 * late, (outs, late)


def _multi_model():
    from proto_scales.scales_dit_archive.data import CNPContextSampler
    cfg = multi_cfg()
    cfg.encoder.steps = 20
    it = esm_items()
    smp = CNPContextSampler(it, cfg.cnp.context_len, seed=0)
    enc = pretrain(cfg.encoder, it, [], 2 * R, verbose=False, cc=cfg.cnp, sampler=smp)
    model = build_model(cfg, R, enc)
    model.set_residual_scale(it, sampler=smp)
    return model, it, smp


def test_multi_loss_and_window_items():
    model, it, smp = _multi_model()
    ds = WindowDataset(it, 24, 48, stride=7, cnp_sampler=smp)
    from torch.utils.data import DataLoader
    batch = next(iter(DataLoader(ds, batch_size=4)))
    assert len(batch) == 6 and batch[3].shape == (4, 60, 2 * R)
    from proto_scales.scales_dit_archive.train import unpack
    field, g, st, ckw = unpack(batch, "cpu")
    model.train()
    for prm in list(model.dit.final.parameters()) + [p for b in model.dit.blocks
                                                     for p in b.adaLN.parameters()]:
        torch.nn.init.normal_(prm, std=0.05)          # adaLN-Zero: no gradient to c at init
    for prm in model.dit.esm_embed[-1].parameters():
        torch.nn.init.normal_(prm, std=0.05)
    model.zero_grad(set_to_none=True)                 # stage-1 gradients left on the encoder
    loss = model(field, g, st, block_idx=[0, 1], **ckw)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.dit.esm_embed[0].weight.grad.abs().sum() > 0         # z_cnp reaches the DiT
    assert all(p.grad is None for p in model.encoder.parameters())   # frozen
    with pytest.raises(ValueError):
        model(field, g, st, block_idx=[0])                           # no context set


def test_multi_sample_blocks_reads_the_history():
    """The same GSAT path with an E0 or an E1 history: the baseline (and so
    the sample) follows the ESM of the history."""
    model, it, _ = _multi_model()
    model.eval()
    T = 12 * 30
    u = torch.tensor(np.repeat(gsat(30, 99), 12)[:T], dtype=torch.float32).view(1, T, 1)
    m0, m1 = 72, 72 + 60                                        # 60-month history
    out = {}
    for e in ("E0", "E1"):
        f = torch.from_numpy([t for t in it if t["esm"] == e][0]["field"][:T])[None]
        out[e] = model.sample_blocks(f[:, m0:m1, :R], f[:, m0:m1, R:], u[:, m0:m1], u[:, m1:],
                                     u_pre=u[:, :m0], generator=torch.Generator().manual_seed(0),
                                     return_baseline=True)
        assert out[e][0].shape == (1, T - m1, R)
    assert not torch.allclose(out["E0"][2], out["E1"][2])
    assert model.history_len == 60
    with pytest.raises(ValueError):
        model.sample(None, torch.zeros(1, 30), 0, 24)          # no history, no z


def test_esm_batches_never_mix_esms():
    it = esm_items()
    ds = WindowDataset(it, 24, 48, stride=7)
    batches = ds.esm_batches(5)
    assert sorted(i for _, b in batches for i in b) == list(range(len(ds)))
    for e, b in batches:
        assert 0 < len(b) <= 5 and {it[ds.index[i][0]]["esm"] for i in b} == {e}
    # one ESM: the batches of a sequential loader
    one = WindowDataset(items(), 24, 48, stride=7)
    assert [b for _, b in one.esm_batches(4)] == [list(range(i, min(i + 4, len(one))))
                                                   for i in range(0, len(one), 4)]


# ─────────────── end-to-end climate representation, QK-norm ──────────────────
def _batch(n=4):
    ds = WindowDataset(items(), 24, 48, stride=7)
    return (torch.stack(x) for x in zip(*[ds[i] for i in range(n)]))


def test_qk_norm_attention():
    from proto_scales.ssm_dit_model.dit import Attention, DiT1D
    a = Attention(16, 2, qk_norm=True)
    assert "q_norm.weight" in a.state_dict() and "k_norm.weight" in a.state_dict()
    assert "q_norm.weight" not in Attention(16, 2).state_dict()
    # causal: the past does not see the future
    c = Attention(16, 2, qk_norm=True, causal=True).eval()
    x = torch.randn(2, 10, 16)
    x2 = x.clone()
    x2[:, 6:] += 3.0
    assert torch.allclose(c(x)[:, :6], c(x2)[:, :6], atol=1e-6)
    # the default DiT1D is unchanged (old state dicts load)
    d = DiT1D(4, 3, 8, hidden=16, depth=1, heads=2)
    assert not any("q_norm" in k for k in d.state_dict())


def test_default_model_has_climate_and_qk_norm():
    cfg = small_cfg()
    model = build_model(cfg, R)
    assert model.climate is not None and model.dit.clim_dim == cfg.climate.hidden
    keys = model.state_dict().keys()
    assert any(k.startswith("dit.blocks.0.attn.q_norm") for k in keys)
    assert any(k.startswith("encoder.nets.0.enc.blocks.0.attn.q_norm") for k in keys)
    assert any(k.startswith("climate.") for k in keys)


def test_old_architecture_state_dict_unchanged():
    """climate off and no QK-norm: the same parameters as before (old runs load)."""
    from proto_scales.ssm_dit_model.dit import DiT1D
    cfg = small_cfg(qk_norm=False)
    cfg.encoder.qk_norm, cfg.climate.enabled = False, False
    model = build_model(cfg, R)
    assert model.climate is None
    dc = cfg.dit
    old = DiT1D(2 * R, dc.cond_dim, model.window, hidden=dc.hidden, depth=dc.depth,
                heads=dc.heads, mlp_ratio=dc.mlp_ratio)
    assert set(model.dit.state_dict()) == set(old.state_dict())
    assert any(".enc.layers.0.self_attn" in k for k in model.encoder.state_dict())


def test_climate_encoder_is_causal():
    from proto_scales.scales_dit_archive.gsat_encoder import ClimateEncoder
    enc = ClimateEncoder(hidden=16, heads=2).eval()
    g = torch.tensor(np.stack([gsat(60), gsat(60, 1)]), dtype=torch.float32)
    g2 = g.clone()
    g2[:, 40:] += 1.0
    with torch.no_grad():
        a, b = enc(g), enc(g2)
    assert a.shape == (2, 60, 16)
    assert torch.allclose(a[:, :40], b[:, :40], atol=1e-5)
    assert not torch.allclose(a[:, 40:], b[:, 40:])


def test_climate_encoder_trained_end_to_end():
    """Frozen baseline encoder; the climate encoder gets its gradient from
    the flow loss alone."""
    cfg = small_cfg()
    model = build_model(cfg, R).train()
    model.set_climate_stats([t["g"] for t in items()])
    for prm in list(model.dit.final.parameters()) + [p for blk in model.dit.blocks
                                                     for p in blk.adaLN.parameters()]:
        torch.nn.init.normal_(prm, std=0.05)          # adaLN-Zero: no gradient to c at init
    field, g, st = _batch()
    model(field, g, st, block_idx=[0, 1]).backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert model.climate.inp.weight.grad.abs().sum() > 0
    assert model.dit.clim_embed[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("pool", ["mean", "last"])
def test_climate_vec_pooling(pool):
    cfg = small_cfg()
    cfg.climate.pool = pool
    model = build_model(cfg, R)
    hc = torch.arange(10.0).view(1, 10, 1).expand(2, -1, 3)     # state = year index
    st = torch.tensor([0, 18])
    v = model.climate_vec(hc, st, 30)[..., 0]
    if pool == "mean":       # months 0..29: 12 x 0, 12 x 1, 6 x 2; 18..47: 6 x 1, 12 x 2, 12 x 3
        assert torch.allclose(v, torch.tensor([(12 + 12) / 30.0, (6 + 24 + 36) / 30.0]))
    else:                    # year of the last month: 29 // 12 = 2, 47 // 12 = 3
        assert torch.equal(v, torch.tensor([2.0, 3.0]))


def test_climate_vector_changes_the_sample():
    """With the same baseline (frozen encoder) a different climate encoder
    output changes the generated field: the DiT reads it."""
    cfg = small_cfg()
    model = build_model(cfg, R).eval()
    for blk in model.dit.blocks:
        torch.nn.init.normal_(blk.adaLN[-1].weight, std=0.05)
    torch.nn.init.normal_(model.dit.final.linear.weight, std=0.05)
    it = items(2, Y=20)
    g = torch.tensor(np.stack([t["g"] for t in it]), dtype=torch.float32)
    ctx = torch.from_numpy(np.stack([t["field"][:24] for t in it]))
    a = model.sample(ctx, g, 0, 24, generator=torch.Generator().manual_seed(0))
    torch.nn.init.normal_(model.climate.inp.weight, std=1.0)
    b = model.sample(ctx, g, 0, 24, generator=torch.Generator().manual_seed(0))
    assert not torch.allclose(a, b)


def test_legacy_config_without_climate_and_qk_norm(tmp_path):
    import yaml
    from proto_scales.scales_dit_archive.config import load_run_config
    d = Config().to_dict()
    del d["climate"], d["encoder"]["qk_norm"], d["dit"]["qk_norm"]
    d["dit"]["timescales_years"] = list(d["dit"]["timescales_years"])
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(d))
    cfg = load_run_config(tmp_path, verbose=False)
    assert not cfg.climate.enabled and not cfg.encoder.qk_norm and not cfg.dit.qk_norm
    assert build_model(cfg, R).climate is None


def test_full_field_default_uses_baseline_as_condition_only():
    cfg = small_cfg()
    assert not cfg.dit.residual and "baseline" in cfg.dit.cond
    model = build_model(cfg, R)
    f = torch.randn(2, 30, 2 * R)
    st = torch.zeros(2, dtype=torch.long)
    assert torch.equal(model.to_dit(f, f + 1.0, st), f)          # no subtraction
    assert model.set_residual_scale(items()) is None
    field, g, st = _batch()
    assert torch.isfinite(model.train()(field, g, st, block_idx=[0, 1]))
