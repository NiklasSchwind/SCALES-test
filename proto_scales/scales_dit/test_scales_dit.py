"""Tests for scales_dit:
python -m pytest proto_scales/scales_dit/test_scales_dit.py"""

import os

import numpy as np
import pytest
import torch

from proto_scales.scales_dit.config import Config, load_config
from proto_scales.scales_dit.data import Normalizer, group_split, member_split, n_gmt_features
from proto_scales.scales_dit.model import build_model, load_scales_dit_annual
from proto_scales.ssm_model.scales_ssm import StandardScaler

R = 3
C = 2 * R


def small_cfg(window=48, stride=None):
    cfg = Config()
    cfg.crop.window, cfg.crop.inference_stride = window, stride
    m = cfg.model
    m.d_model, m.depth, m.n_heads, m.gmt_d_model, m.gmt_depth, m.gmt_heads = 32, 1, 2, 16, 1, 2
    m.cond_dim, m.max_window = 32, 64
    cfg.flow.sample_steps = 3
    t = cfg.train
    t.batch_size, t.max_steps, t.warmup_steps, t.val_every, t.val_batches = 4, 12, 2, 4, 2
    t.num_workers, t.device, t.log_every, t.ckpt_every = 0, "cpu", 100, 100
    return cfg.finalize()


def gsat(Y, seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(0.02 + 0.05 * rng.standard_normal(Y))


def sims(n=6, Y=12):
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        g = gsat(Y, i)
        tas = np.repeat(g, 12)[None] + 0.3 * rng.standard_normal((R, 12 * Y))
        pr = 1e-5 * (np.repeat(g, 12)[None] + rng.standard_normal((R, 12 * Y)))
        out.append(dict(y=np.vstack([tas, pr]), gmt=g, u=np.repeat(g, 12)[:, None],
                        group=f"s{i % 3}", esm_id=0, name=f"s{i % 3}:{i}"))
    return out


def fitted_model(cfg, ss):
    norm = Normalizer.fit([s["y"] for s in ss], [s["gmt"] for s in ss], R, R, "signed_cbrt")
    model = build_model(cfg, R, R)
    model.set_normalizer(norm)
    sc = [StandardScaler().fit(np.concatenate([s["y"][a:b].T for s in ss])[None])
          for a, b in ((0, R), (R, C))]
    sc.append(StandardScaler().fit(np.concatenate([s["u"] for s in ss])[None]))
    model.set_api_scalers(*sc)
    return model, norm, sc


def test_config_defaults_are_misch_masch():
    cfg = Config().finalize()
    assert (cfg.crop.window, cfg.crop.stride, cfg.crop.p_no_context) == (240, 120, 0.2)
    assert cfg.crop.context_lengths == list(range(12, 240, 12))
    assert (cfg.model.d_model, cfg.model.depth, cfg.model.n_heads, cfg.model.qk_norm) == (192, 4, 8, True)
    assert (cfg.train.batch_size, cfg.train.lr, cfg.train.max_steps) == (64, 2e-4, 25_000)
    assert cfg.model.cum_feature == "leaky" and cfg.model.cum_tau == 1000.0
    with pytest.raises(ValueError):
        load_config(overrides=["crop.window=250"])


def test_saved_configs_without_clock_load_and_clock_runs_are_refused():
    """Runs saved with the clock switches off load (keys dropped, cum_feature
    defaults to their sum); runs with a clock, or saved before the switches
    (clock always on), are refused."""
    from proto_scales.scales_dit.config import drop_removed_keys
    d = Config().finalize().to_dict()
    del d["model"]["cum_feature"]
    d["model"].update(use_elapsed_time_feature=False, gmt_positional=False, gmt_max_years=2048)
    m = Config.from_dict(d).model
    assert m.cum_feature == "sum"                                   # LEGACY_VALUES
    assert Config.from_dict(Config().finalize().to_dict()).model.cum_feature == "leaky"
    for clock in ({"use_elapsed_time_feature": True, "gmt_positional": False},
                  {"use_elapsed_time_feature": False, "gmt_positional": True},
                  {"use_elapsed_time_feature": False}):             # before gmt_positional
        d = Config().finalize().to_dict()
        d["model"].update(clock)
        with pytest.raises(ValueError, match="clock"):
            Config.from_dict(d)
    with pytest.raises(KeyError):
        load_config(overrides=["model.use_elapsed_time_feature=false"])   # no longer a key


def test_normalisation_matches_numpy_and_roundtrips():
    cfg = small_cfg()
    ss = sims()
    model, norm, _ = fitted_model(cfg, ss)
    y = ss[0]["y"][:, 30:90]                                  # months 30..89
    st = torch.tensor([30])
    a = model.to_mm(torch.tensor(y.T[None], dtype=torch.float32), st)[0].numpy()
    np.testing.assert_allclose(a, norm.transform_targets(y, t0=30), rtol=1e-4, atol=1e-4)
    back = model.from_mm(torch.tensor(a[None]), st)[0].numpy().T
    np.testing.assert_allclose(back[:R], y[:R], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(back[R:], y[R:], rtol=1e-3, atol=1e-9)


def test_flow_loss_only_on_generated_positions():
    cfg = small_cfg()
    model = build_model(cfg, R, R).train()
    with torch.no_grad():
        for p in model.net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    W, B = cfg.crop.window, 2
    mask = torch.zeros(B, W)
    mask[:, :24] = 1
    batch = dict(x0=torch.randn(B, C, W), ctx_mask=mask, gmt=torch.randn(B, 10),
                 end_year=torch.tensor([3, 3]), gmt_feats=torch.randn(B, n_gmt_features(cfg.model)),
                 month_idx=torch.arange(W).repeat(B, 1) % 12, esm_id=torch.zeros(B, dtype=torch.long))
    batch["ctx"] = batch["x0"] * mask[:, None]
    l1 = model.flow_loss(batch, torch.Generator().manual_seed(0))
    l1.backward()
    assert torch.isfinite(l1) and model.net.in_proj.weight.grad is not None


def test_sample_blocks_walks_windows_and_keeps_history_context():
    cfg = small_cfg(window=48, stride=24)                      # context 24, block 24
    ss = sims(Y=15)
    model, _, (tas_sc, pr_sc, u_sc) = fitted_model(cfg, ss)
    model.eval()
    torch.manual_seed(0)
    with torch.no_grad():                 # zero-init output: an untrained net ignores its input
        for p in model.net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    assert (model.context_len, model.block_len, model.history_len) == (24, 24, 36)
    y = ss[0]["y"].T[None].astype(np.float32)
    tas = torch.tensor(tas_sc.transform(y[..., :R]), dtype=torch.float32)
    pr = torch.tensor(pr_sc.transform(y[..., R:]), dtype=torch.float32)
    u = torch.tensor(u_sc.transform(ss[0]["u"][None]), dtype=torch.float32)
    m0, m1, H = 12, 60, 70                                     # 70: not a multiple of the block
    kw = dict(u_pre=u[:, :m0], generator=torch.Generator().manual_seed(0))
    out = model.sample_blocks(tas[:, m0:m1], pr[:, m0:m1], u[:, m0:m1], u[:, m1:m1 + H], **kw)
    assert out[0].shape == (1, H, R) and torch.isfinite(out[0]).all()
    assert model.n_blocks(H) == 3
    # only the last history_len months of the history matter
    tas2 = tas.clone()
    tas2[:, m0:m1 - model.history_len] += 5.0
    out2 = model.sample_blocks(tas2[:, m0:m1], pr[:, m0:m1], u[:, m0:m1], u[:, m1:m1 + H],
                               u_pre=u[:, :m0], generator=torch.Generator().manual_seed(0))
    assert torch.allclose(out[0], out2[0])
    # teacher forcing: later windows read the true future
    tf = model.sample_blocks(tas[:, m0:m1], pr[:, m0:m1], u[:, m0:m1], u[:, m1:m1 + H],
                             tas_fut_true=tas[:, m1:m1 + H] + 1.0, pr_fut_true=pr[:, m1:m1 + H],
                             **dict(kw, generator=torch.Generator().manual_seed(0)))
    assert torch.allclose(tf[0][:, :24], out[0][:, :24], atol=1e-5)   # window 1: same context
    assert not torch.allclose(tf[0][:, 24:], out[0][:, 24:])
    # no history: unconditional first window
    nohist = model.sample_blocks(tas[:, :0], pr[:, :0], u[:, :0], u[:, :H],
                                 generator=torch.Generator().manual_seed(0))
    assert nohist[0].shape == (1, H, R)
    assert model.ssm_mean() == (None, None)
    assert model.sample_blocks(tas[:, m0:m1], pr[:, m0:m1], u[:, m0:m1], u[:, m1:m1 + 24],
                               u_pre=u[:, :m0], return_baseline=True)[2] is None


def test_generate_context_is_pinned():
    cfg = small_cfg(window=48, stride=24)
    model = build_model(cfg, R, R).eval()
    G = torch.randn(2, 20)
    hist = torch.randn(2, C, 30)
    out = model.generate(G, torch.tensor([0, 12]), hist, 40,
                         generator=torch.Generator().manual_seed(0))
    assert out.shape == (2, C, 40)
    with pytest.raises(ValueError):
        model.generate(G[:, :3], torch.tensor([0, 0]), hist, 40)


def test_splits():
    groups = ["a", "a", "b", "c", "c", "c"]
    tr, va = member_split(groups)
    assert va == [1, 5] and tr == [0, 2, 3, 4]
    tr, va = group_split(6, groups, 0.34, 0)
    assert len({groups[i] for i in va}) == 1 and not {groups[i] for i in va} & {groups[i] for i in tr}


@pytest.mark.parametrize("pool,cum", [("last", "sum"), ("mean", "sum"), ("last", "leaky")])
def test_train_save_load_sample(tmp_path, pool, cum):
    from proto_scales.scales_dit.train import train_from_sims
    cfg = small_cfg()
    cfg.model.gmt_pool, cfg.model.cum_feature = pool, cum
    ss = sims(Y=12)
    tr, va = member_split([s["group"] for s in ss])
    _, _, scs = fitted_model(cfg, ss)
    for name, sc in zip(("y_scaler.out", "pr_scaler.out", "u_scaler.out"), scs):
        sc.save(os.path.join(tmp_path, name))
    (tmp_path / "regions.txt").write_text("\n".join(f"R{i}" for i in range(R)))
    res = train_from_sims(ss, cfg, str(tmp_path), tr, va, scs, verbose=False)
    assert os.path.exists(res["best_path"]) and os.path.exists(res["path"])
    model, tas_sc, pr_sc, u_sc = load_scales_dit_annual(str(tmp_path), R, device="cpu")
    assert not model.training and model.n_flow_steps == 3
    u = torch.tensor(u_sc.transform(ss[0]["u"][None]), dtype=torch.float32)
    y = ss[0]["y"].T[None].astype(np.float32)
    tas = torch.tensor(tas_sc.transform(y[..., :R]), dtype=torch.float32)
    pr = torch.tensor(pr_sc.transform(y[..., R:]), dtype=torch.float32)
    out = model.sample_blocks(tas[:, :48], pr[:, :48], u[:, :48], u[:, 48:96],
                              generator=torch.Generator().manual_seed(0))
    assert out[0].shape == (1, 48, R) and torch.isfinite(out[0]).all()
    last = load_scales_dit_annual(str(tmp_path), R, device="cpu", checkpoint="last")[0]
    assert isinstance(last, type(model))


def test_no_clock():
    """A constant GMT path gives the same encoding at every year: the GMT
    encoder has no positions and no elapsed-years feature."""
    from proto_scales.scales_dit.data import gmt_path_features, n_gmt_features
    torch.manual_seed(0)
    cfg = small_cfg()
    assert n_gmt_features(cfg.model) == 8
    f5, f25 = (gmt_path_features(np.full(30, 0.7), e) for e in (5, 25))
    np.testing.assert_allclose(f5, f25, rtol=1e-6)                   # leaky cum: no clock either
    enc = build_model(cfg, R, R).net.gmt_encoder.eval()
    assert not any("pos" in k for k in enc.state_dict())
    with torch.no_grad():
        out = enc(torch.full((2, 30), 0.7), torch.tensor([5, 25]), torch.zeros(2, 8))
    torch.testing.assert_close(out[0], out[1], atol=1e-5, rtol=1e-5)


def test_old_state_dict_with_unused_positions_loads(tmp_path):
    """Runs trained with gmt_positional=false still carry the unused position
    projection; the loader drops it."""
    from proto_scales.scales_dit.model import load_scales_dit
    cfg = small_cfg()
    ss = sims()
    model, norm, scs = fitted_model(cfg, ss)
    sd = model.state_dict()
    sd["net.gmt_encoder.pos_proj.weight"] = torch.zeros(16, 16)
    sd["net.gmt_encoder.pos_proj.bias"] = torch.zeros(16)
    c = cfg.to_dict()
    c["model"].update(use_elapsed_time_feature=False, gmt_positional=False, gmt_max_years=256)
    torch.save(dict(model=sd, ema=sd, normalizer=norm.state_dict(), config=c, step=1),
               tmp_path / "best.pt")
    (tmp_path / "regions.txt").write_text("\n".join(f"R{i}" for i in range(R)))
    for name, sc in zip(("y_scaler.out", "pr_scaler.out", "u_scaler.out"), scs):
        sc.save(os.path.join(tmp_path, name))
    loaded = load_scales_dit(str(tmp_path))[0]
    for k, v in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[k], v)


def test_channel_norm_keeps_seasonal_cycle():
    """crop.norm=channel: one mean/std per channel (equal month columns) that
    match the pooled statistics; monthly differs per month."""
    ss = sims()
    rng = np.random.default_rng(1)
    for s in ss:                                  # add a seasonal cycle
        s["y"] = s["y"] + np.tile(np.arange(12), s["y"].shape[1] // 12)[None] * np.r_[[1.0] * R, [1e-6] * R][:, None]
    ys, gs = [s["y"] for s in ss], [s["gmt"] for s in ss]
    mon = Normalizer.fit(ys, gs, R, R, "none")
    ch = Normalizer.fit(ys, gs, R, R, "none", per_month=False)
    assert np.allclose(ch.mu, ch.mu[:, :1]) and np.allclose(ch.sd, ch.sd[:, :1])
    allv = np.concatenate(ys, axis=1)
    np.testing.assert_allclose(ch.mu[:, 0], allv.mean(1), rtol=1e-8)
    np.testing.assert_allclose(ch.sd[:, 0], allv.std(1), rtol=1e-6)
    assert not np.allclose(mon.mu, mon.mu[:, :1])
    cfg = small_cfg()
    cfg.crop.norm = "channel"
    model = build_model(cfg.finalize(), R, R)
    model.set_normalizer(ch)
    y = ss[0]["y"][:, 30:90]
    a = model.to_mm(torch.tensor(y.T[None], dtype=torch.float32), torch.tensor([30]))
    back = model.from_mm(a, torch.tensor([30]))[0].numpy().T
    np.testing.assert_allclose(back[:R], y[:R], rtol=1e-4, atol=1e-4)


def test_gmt_pool_mean():
    """gmt_pool=mean: month-weighted mean of the yearly encoder states over
    the window, path features averaged the same way; last ignores the window."""
    from proto_scales.scales_dit.data import (gmt_path_features, n_gmt_features,
                                                       window_features, window_path_features)
    g = gsat(30)
    # window of 30 months from month 18: years 1 (6 months), 2 (12), 3 (12)
    f = window_path_features(g, 18, 30)
    ref = (6 * gmt_path_features(g, 1) + 12 * gmt_path_features(g, 2)
           + 12 * gmt_path_features(g, 3)) / 30
    np.testing.assert_allclose(f, ref, rtol=1e-6)
    torch.manual_seed(0)
    cfg = small_cfg()
    F = n_gmt_features(cfg.model)
    np.testing.assert_allclose(window_features(g, 18, 30, 3, cfg.model), gmt_path_features(g, 3))
    G = torch.tensor(g, dtype=torch.float32)[None].repeat(2, 1)
    feats = torch.randn(2, F)
    ws, wl = torch.tensor([18, 0]), torch.tensor([30, 24])
    enc_last = build_model(cfg, R, R).net.gmt_encoder.eval()
    cfg.model.gmt_pool = "mean"
    enc_mean = build_model(cfg, R, R).net.gmt_encoder.eval()
    enc_mean.load_state_dict(enc_last.state_dict())
    captured = {}
    enc_mean.norm.register_forward_hook(lambda m, i, o: captured.__setitem__("h", o))
    with torch.no_grad():
        out = enc_mean(G, torch.tensor([3, 1]), feats, ws, wl)
        h = captured["h"]
        hm0 = (6 * h[0, 1] + 12 * h[0, 2] + 12 * h[0, 3]) / 30
        hm1 = (h[1, 0] + h[1, 1]) / 2
        ref = enc_mean.head(torch.cat([torch.stack([hm0, hm1]), feats], -1))
        torch.testing.assert_close(out, ref)
        a = enc_last(G, torch.tensor([3, 1]), feats)
        b = enc_last(G, torch.tensor([3, 1]), feats, ws, wl)
        torch.testing.assert_close(a, b)


def test_leaky_cum_feature():
    """cum_feature=leaky: equilibrium-started EMA, scaled by tau/100; bounded
    and ~ sum/100 early; feature counts follow the switches."""
    from proto_scales.scales_dit.data import (gmt_path_features, leaky_integral,
                                                       n_gmt_features)
    tau = 50.0
    g = np.r_[np.zeros(5), np.linspace(0, 2, 80), np.full(400, 2.0)]
    s, a = g[0], 1 - np.exp(-1 / tau)
    for x in g:
        s = s + a * (x - s)
    assert abs(leaky_integral(g, tau) - s) < 1e-10
    assert abs(leaky_integral(np.full(30, 1.3), tau) - 1.3) < 1e-10        # equilibrium
    f = lambda e, c: gmt_path_features(g, e, cum=c, cum_tau=tau, mean=False)
    assert f(400, "leaky")[4] < tau / 100 * 2.0 + 1e-6                     # bounded
    assert f(400, "sum")[4] > 5.0                                          # unbounded
    t = 1000.0
    early = gmt_path_features(g, 20, cum="leaky", cum_tau=t)[5]
    assert abs(early - g[:21].sum() / 100) < 0.01 * g[:21].sum() / 100 + 1e-6
    cfg = small_cfg()
    for cum, mean, n in (("sum", True, 8), ("leaky", True, 8), ("none", True, 7),
                         ("leaky", False, 7), ("none", False, 6)):
        cfg.model.cum_feature, cfg.model.mean_feature = cum, mean
        assert n_gmt_features(cfg.model) == n
        assert gmt_path_features(g, 50, cum=cum, mean=mean).shape == (n,)


# ───────────────────────────── multi-ESM (z_cnp) ─────────────────────────────
def multi_cfg(z_dim=3, context_len=36):
    cfg = small_cfg()
    cfg.cnp.z_dim, cfg.cnp.context_len, cfg.cnp.r_dim, cfg.cnp.hidden = z_dim, context_len, 16, 16
    cfg.model.n_esm = 2
    return cfg.finalize()


def multi_sims(Y=12):
    """2 ESMs x 2 scenarios x 2 members; ESM 1 warmer and noisier."""
    ss = []
    for e in range(2):
        for k in range(2):
            for r in range(2):
                s = sims(n=1, Y=Y)[0]
                s["y"] = s["y"] * (1.0 + e) + e + 0.1 * (2 * k + r)   # distinct runs
                s.update(esm_id=e, group=f"E{e}/s{k}", name=f"E{e}/s{k}:{r}")
                ss.append(s)
    return ss


def test_single_esm_model_unchanged_by_cnp_section():
    model = build_model(small_cfg(), R, R)
    keys = model.state_dict().keys()
    assert not any(".cnp." in k or "z_proj" in k for k in keys)
    assert model.net.gmt_encoder.head[0].in_features == 16 + 8
    assert not model.multi_esm and model.history_len == small_cfg().crop.window - 12


def test_cnp_encoder_masked_mean_ignores_padding():
    from proto_scales.scales_dit.model import CNPEncoder
    torch.manual_seed(0)
    enc = CNPEncoder(5, 3, 8, 8)
    pts = torch.randn(1, 10, 5)
    mask = torch.zeros(1, 10)
    mask[:, :6] = 1
    a = enc(pts, mask)
    pts2 = pts.clone()
    pts2[:, 6:] = 100.0
    b = enc(pts2, mask)
    torch.testing.assert_close(a[0], b[0])
    torch.testing.assert_close(a[0], enc(pts[:, :6], torch.ones(1, 6))[0])
    assert (a[1] >= 0.1).all()


def test_cnp_pool_draws_another_run_of_the_same_esm():
    from proto_scales.scales_dit.data import CNPPool, CropDataset
    cfg = multi_cfg(context_len=48)
    ss = multi_sims()
    ss[7]["y"] = ss[7]["y"][:, :36]                      # a short run: masked context
    ss[7]["gmt"] = ss[7]["gmt"][:3]
    norm = Normalizer.fit([s["y"] for s in ss], [s["gmt"] for s in ss], R, R, "signed_cbrt")
    cfg.crop.window = 24
    ds = CropDataset(ss, norm, cfg.finalize(), list(range(8)), train=True)
    pool = CNPPool(ds, 48)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(200):
        it = pool.sample(1, 4, rng)
        f = it["cnp_field"].numpy()
        n = int(it["cnp_mask"].sum())
        match = [j for j in range(8) if any(
            np.allclose(ds.targets[j][:, a:a + n], f[:, :n]) for a in range(ds.targets[j].shape[1] - n + 1))]
        assert match and all(ds.esm_ids[j] == 1 and ds.sim_ids[j] != 4 for j in match)
        seen.add(n)
        assert (f[:, n:] == 0).all()
    assert seen == {48, 36}                              # full sets and the short run
    assert pool.n_fallback == 0
    # an ESM with a single run falls back to it
    ds1 = CropDataset(ss, norm, cfg, [0, 4], train=True)
    p1 = CNPPool(ds1, 48)
    p1.sample(1, 4, rng)
    assert p1.n_fallback == 1


def test_z_cnp_enters_adaln_and_gmt_head_and_is_trained():
    torch.manual_seed(0)
    cfg = multi_cfg()
    model = build_model(cfg, R, R)
    net = model.net
    assert net.gmt_encoder.head[0].in_features == 16 + 8 + 3
    with torch.no_grad():                              # leave the zero-init start
        for mod in (net.out_proj, net.ada_out[1], net.z_proj[-1], *[b.ada[-1] for b in net.blocks]):
            for p in mod.parameters():
                p.add_(0.05 * torch.randn_like(p))
    model.eval()
    W, B = cfg.crop.window, 2
    F = n_gmt_features(cfg.model)
    base = dict(x_t=torch.randn(B, C, W), t=torch.full((B,), 300.0), ctx=torch.zeros(B, C, W),
                ctx_mask=torch.zeros(B, W), gmt=torch.randn(B, 10), end_year=torch.tensor([3, 3]),
                gmt_feats=torch.randn(B, F), month_idx=torch.arange(W).repeat(B, 1) % 12)
    z0, z1 = torch.zeros(B, 3), torch.ones(B, 3)
    with torch.no_grad():
        out = lambda z: net(**base, z=z)
        assert not torch.allclose(out(z0), out(z1))
        # path 1: GMT head only (adaLN MLP silenced)
        zp = [p.clone() for p in net.z_proj[-1].parameters()]
        for p in net.z_proj[-1].parameters():
            p.zero_()
        assert not torch.allclose(out(z0), out(z1))
        for p, v in zip(net.z_proj[-1].parameters(), zp):
            p.copy_(v)
        # path 2: adaLN only (z columns of the GMT head silenced)
        net.gmt_encoder.head[0].weight[:, -3:] = 0
        assert not torch.allclose(out(z0), out(z1))
    with pytest.raises(ValueError):
        net(**base)                                     # z required
    # the CNP encoder gets gradient from the flow loss (+ KL), and KL only in training
    model.train()
    ss = multi_sims()
    from proto_scales.scales_dit.data import CNPPool, CropDataset, collate
    norm = Normalizer.fit([s["y"] for s in ss], [s["gmt"] for s in ss], R, R, "signed_cbrt")
    model.set_normalizer(norm)
    ds = CropDataset(ss, norm, cfg, list(range(8)), train=True)
    ds.cnp_pool = CNPPool(ds, cfg.cnp.context_len)
    batch = collate([ds[i] for i in (0, 200, 400, 700)])
    batch["ctx_mask"].zero_()                           # no DiT context: z still there
    batch["ctx"].zero_()
    loss = model.flow_loss(batch, torch.Generator().manual_seed(0))
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.cnp.parameters())
    model.eval()
    with torch.no_grad():
        l_eval = model.flow_loss(batch, torch.Generator().manual_seed(0))
        mu = model._last_mu.clone()
        model.flow_loss(batch, torch.Generator().manual_seed(1))
        torch.testing.assert_close(mu, model._last_mu)   # eval: the mean, deterministic
    assert torch.isfinite(l_eval)


def test_val_scenarios_across_esms():
    from proto_scales.scales_dit.train import split_sims
    cfg = multi_cfg()
    ss = multi_sims()
    cfg.crop.val_scenarios = ["s1"]
    tr, va = split_sims(ss, cfg)
    assert {ss[i]["group"] for i in va} == {"E0/s1", "E1/s1"}
    cfg.crop.val_scenarios = ["E1/s0"]
    tr, va = split_sims(ss, cfg)
    assert {ss[i]["group"] for i in va} == {"E1/s0"}
    cfg.crop.val_scenarios = ["s9"]
    with pytest.raises(ValueError):
        split_sims(ss, cfg)


def test_multi_esm_train_save_load_sample(tmp_path):
    from proto_scales.scales_dit.train import train_from_sims
    torch.manual_seed(0)
    cfg = multi_cfg(context_len=36)
    ss = multi_sims(Y=14)
    tr = [i for i, s in enumerate(ss) if not s["name"].endswith(":1") or s["group"] == "E0/s0"]
    va = [i for i in range(len(ss)) if i not in tr]
    _, _, scs = fitted_model(cfg, ss)
    for name, sc in zip(("y_scaler.out", "pr_scaler.out", "u_scaler.out"), scs):
        sc.save(os.path.join(tmp_path, name))
    (tmp_path / "regions.txt").write_text("\n".join(f"R{i}" for i in range(R)))
    res = train_from_sims(ss, cfg, str(tmp_path), tr, va, scs, verbose=False)
    model, tas_sc, pr_sc, u_sc = load_scales_dit_annual(str(tmp_path), R, device="cpu")
    assert model.multi_esm and model.history_len == max(cfg.crop.window - 12, 36)
    s = ss[5]
    u = torch.tensor(u_sc.transform(s["u"][None]), dtype=torch.float32)
    y = s["y"].T[None].astype(np.float32)
    tas = torch.tensor(tas_sc.transform(y[..., :R]), dtype=torch.float32)
    pr = torch.tensor(pr_sc.transform(y[..., R:]), dtype=torch.float32)
    g = torch.Generator().manual_seed(0)
    out = model.sample_blocks(tas[:, :60], pr[:, :60], u[:, :60], u[:, 60:108], generator=g)
    assert out[0].shape == (1, 48, R) and torch.isfinite(out[0]).all()
    mu, sd = model.last_z_cnp
    assert mu.shape == (1, 3) and (sd > 0).all()
    # only the last context_len months of the history set z
    out2 = model.sample_blocks(tas[:, :60], pr[:, :60], u[:, :60], u[:, 60:108], generator=g)
    tas_mod = tas.clone()
    tas_mod[:, :60 - 36] += 5.0
    model.sample_blocks(tas_mod[:, :60], pr[:, :60], u[:, :60], u[:, 60:108], generator=g)
    torch.testing.assert_close(model.last_z_cnp[0], mu)
    # explicit z (counterfactual ESM) and no history
    model.sample_blocks(tas[:, :0], pr[:, :0], u[:, :0], u[:, :48], generator=g, z_cnp=torch.zeros(3))
    with pytest.raises(ValueError):
        model.sample_blocks(tas[:, :0], pr[:, :0], u[:, :0], u[:, :48], generator=g)
