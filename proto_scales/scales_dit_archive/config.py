"""
Configuration of a scales_dit run: dataclasses with the defaults, a YAML file
that overrides them, and `--set key=value` overrides on the command line.

    python -m proto_scales.scales_dit_archive.train --config my_run.yaml \
        --set dit.dropout=0.2 --set data.rm_scenarios=[ssp460]

Defaults
--------
encoder  the causal GSAT Transformer of the comparative study
         (ssm_dit_model/prefilter_mlp, `transformer`): summary features of the
         annual GSAT path, hidden 64, 2 layers, 4 heads, feed-forward 2 x hidden,
         no positional encoding, AdamW lr 3e-3 / weight decay 1e-4, cosine
         decay over 1500 steps, batch 32, 3 seeds, early stopping on one
         held-out member per scenario, scenarios weighted equally.
         QK normalisation in its attention (`qk_norm`, 2026-12-10).
dit      full field (`residual: false`, 2026-12-10): the baseline is only
         per-month conditioning (`cond: [baseline]`), not an additive
         anchor; no GSAT summaries in the per-month
         conditioning, context and block 120 months, 2 blocks per step over
         a 1200-month horizon, ctx_offset_std 0.2, field memory rank 32,
         baseline rank 32; random context lengths (1-10 yr) and 20% of
         training blocks without context (from the ScalesMesh DiT); a monthly
         baseline. Since 2026-12-10 small (few climate trajectories): hidden
         128, depth 4, heads 4, mlp_ratio 2, cond_dim 128 (was 192 / 4 / 6 /
         4.0 / 256), dropout 0.1, QK normalisation.
climate  end-to-end GSAT representation (2026-12-10): a small causal
         Transformer (hidden 32, 2 layers, 2 heads, QK-norm) over the GSAT
         summary features plus accumulated warming (`clock: [cum]`), trained by the DiT's flow loss; its state at
         each DiT window's last year (`pool: last`) conditions every DiT block through adaLN
         (added to the diffusion-time embedding). The baseline is kept: it
         still sets the level, the climate vector removes the forced-mean
         bottleneck between GSAT and the DiT.
train    400 epochs, batch 8, lr 1e-4, weight decay 1e-4, 500 warm-up steps,
         EMA 0.999, stride 7; early stopping off (`patience`).
cnp      off (z_dim 0): a single ESM. For several ESMs (data.esms), z_cnp
         (dim z_dim per encoder seed) is inferred from a context set of the
         ESM's own months and conditions the GSAT encoder (input and FiLM)
         and the DiT (adaLN); see configs/multi_esm.yaml and model.py.
"""

import ast
import dataclasses
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import yaml

TRAIN_SCENARIOS = ['ssp585', 'esm-1pct-brch-1000pgc-from-025', 'esm-1pct-brch-750pgc-from-025',
                   'esm-1pct-brch-2000pgc-from-025', 'ssp460', 'ssp245', 'ssp534-over',
                   'abrupt-4xco2', 'flat10-cdr-from-025', 'flat10-zec-from-025',
                   'flat10-from-025', 'ssp370']

DATA_PATHS = {
    "IIASA": "/projects/icigroup/CMIP6/cmip6-ng-inc-oceans/{model}",
    "ASC": "/gpfs/data/fs73093/kain/CMIP6/cmip6-ng-inc-oceans/{model}",
    "LOCAL": "/Users/vkain/data_models/data/scales_cmip6/{model}",
}


@dataclass
class DataConfig:
    esm: str = "ACCESS-ESM1-5"
    esms: List[str] = field(default_factory=list)   # several ESMs; empty = [esm]
    cluster: str = "IIASA"                    # key of DATA_PATHS
    path: Optional[str] = None                # overrides cluster; may contain {model}
    scenarios: List[str] = field(default_factory=lambda: list(TRAIN_SCENARIOS))
    add_scenarios: List[str] = field(default_factory=list)
    rm_scenarios: List[str] = field(default_factory=list)
    max_members: Optional[int] = None         # per scenario; None = all
    cache: Optional[str] = None               # pickle of the loaded trajectories

    def esm_list(self):
        return list(self.esms) or [self.esm]

    def data_path(self, esm=None):
        p = self.path or DATA_PATHS[self.cluster]
        return p.format(model=esm or self.esm_list()[0])

    def train_scenarios(self):
        out = list(dict.fromkeys(self.scenarios + self.add_scenarios))
        return [s for s in out if s not in self.rm_scenarios]


@dataclass
class EncoderConfig:
    """Causal GSAT Transformer -> annual forced response (the baseline)."""
    hidden: int = 64
    layers: int = 2
    heads: int = 4
    ff_mult: int = 2                          # feed-forward width = ff_mult * hidden
    dropout: float = 0.0
    clock: List[str] = field(default_factory=list)   # subset of ["t", "cum", "mean"]
    # one baseline per calendar month (12 per year) instead of one per year:
    # the seasonal pattern of the forced change is then the encoder's, not the DiT's
    monthly: bool = True
    seeds: int = 3                            # ensemble; the baseline is the mean
    # stage 1 (pre-training on annual ensemble means, as in the study)
    steps: int = 1500
    lr: float = 3e-3
    weight_decay: float = 1e-4
    batch: int = 32
    val_every: int = 50
    log_every: int = 100
    grad_clip: float = 1.0
    # stage 2
    freeze: bool = True                       # keep the encoder fixed while the DiT trains
    finetune_weight: float = 1.0              # weight of its annual MSE if not frozen
    weights: Optional[str] = None             # reuse a pre-trained encoder.pt
    qk_norm: bool = True                      # own causal stack with QK-norm (gsat_encoder.py)


@dataclass
class DiTConfig:
    residual: bool = False                    # True: generate field - baseline
    cond: List[str] = field(default_factory=lambda: ["baseline"])  # + "hidden"
    baseline_rank: int = 32
    hidden_rank: int = 32                     # projection of the encoder state ("hidden")
    field_memory_rank: int = 32
    timescales_years: Tuple[float, ...] = (1.0, 5.0, 20.0)
    learnable_timescales: bool = True
    month_embed_dim: int = 32
    cond_dim: int = 128
    hidden: int = 128
    depth: int = 4
    heads: int = 4
    mlp_ratio: float = 2.0
    dropout: float = 0.1
    qk_norm: bool = True                      # LayerNorm on q and k per head
    context_len: int = 120                    # months (the most the DiT reads)
    # training: each block's clean context is a random length from
    # context_lengths (months; empty = every whole year up to context_len),
    # or none at all with probability p_no_context. As in the ScalesMesh DiT:
    # the DiT cannot rely on the level of its context, and learns to start
    # from the baseline alone. Validation and sampling use context_len.
    context_lengths: List[int] = field(default_factory=list)
    p_no_context: float = 0.2
    block_len: int = 120                      # months
    n_flow_steps: int = 50
    ctx_offset_std: float = 0.2               # DiT units (see residual_norm), context only
    # residual mode: divide the residual by its std per channel and calendar
    # month (training data, after stage 1), as the ScalesMesh DiT standardised
    # per channel and month. The fields keep their seasonal cycle, so the
    # per-region scaler's std is mostly seasonal amplitude and the residual
    # (internal variability) would otherwise be a small fraction of the DiT's
    # unit scale, smallest where the seasonal cycle is largest.
    residual_norm: bool = True


@dataclass
class ClimateConfig:
    """
    End-to-end GSAT representation (`gsat_encoder.ClimateEncoder`), trained
    with the DiT in stage 2. Per DiT window its state at the window's last
    year (`pool: last`, default: the causal summary of the path up to the
    window's end) or its per-year states averaged over the window's months
    (`pool: mean`, the default before 2026-12-11), projected by an MLP to the DiT width and added to the
    diffusion-time embedding: global adaLN conditioning of every block.
    """
    enabled: bool = True
    hidden: int = 32
    layers: int = 2
    heads: int = 2
    ff_mult: int = 2
    dropout: float = 0.0
    # subset of ["t", "cum", "mean"]; cum = accumulated warming (sum of
    # annual GSAT since the trajectory start / 100), the slow-reservoir signal
    clock: List[str] = field(default_factory=lambda: ["cum"])
    qk_norm: bool = True
    pool: str = "last"                        # "last" | "mean" (runs before 2026-12-11: mean)


@dataclass
class CNPConfig:
    """
    ESM latent z_cnp (multi-ESM runs). q(z_cnp | context) = N(mu, sigma^2)
    from a context set of months of the ESM's own output: each point is one
    month (normalised tas and pr of all regions, the year's GSAT, calendar
    month), through a shared MLP, mean-aggregated. In training the context is
    a random `context_len` window of ANOTHER trajectory of the same ESM, so
    z_cnp can only carry what the ESM's runs share; at inference it is the
    history given to the model (its last `context_len` months).
    """
    z_dim: int = 0                            # per encoder seed; 0 = off (one ESM)
    context_len: int = 600                    # months
    r_dim: int = 128
    hidden: int = 256
    sigma_min: float = 0.1
    kl_weight: float = 1e-3                   # stage 1: KL(q || N(0, I)) per member


@dataclass
class TrainConfig:
    horizon: int = 1200                       # months of future per training window
    blocks_per_step: int = 2
    stride: int = 7                           # months between windows; coprime with 12
    batch_size: int = 8
    epochs: int = 400
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    scenario_balance: bool = True             # every scenario the same weight per epoch
    ckpt_every: int = 10
    log_every: int = 100
    seed: int = 0
    # cap an epoch at this many windows (None = every window at the stride):
    # with several ESMs the window count, and so the epoch, grows a lot
    samples_per_epoch: Optional[int] = None
    # early stopping (stage 2): stop after `patience` epochs without a better
    # EMA validation loss, not before `min_epochs`; None = run all epochs.
    # model_out is the best epoch's EMA either way. The cosine LR schedule
    # still spans `epochs`, so a stopped run never reaches the lowest LR.
    patience: Optional[int] = None
    min_epochs: int = 0
    out_root: str = "outputs_scales_dit_archive"
    tag: str = ""
    weights: Optional[str] = None             # warm start of the whole model


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    dit: DiTConfig = field(default_factory=DiTConfig)
    climate: ClimateConfig = field(default_factory=ClimateConfig)
    cnp: CNPConfig = field(default_factory=CNPConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self):
        return dataclasses.asdict(self)

    def save(self, path):
        with open(path, "w") as f:
            yaml.safe_dump(_plain(self.to_dict()), f, sort_keys=False)


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def _coerce(value, current, name):
    """Cast a YAML/CLI value to the type of the default."""
    if isinstance(current, tuple):
        return tuple(value)
    if isinstance(current, bool) and not isinstance(value, bool):
        raise TypeError(f"{name}: expected a bool, got {value!r}")
    if isinstance(current, float) and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _update(obj, d, prefix=""):
    names = {f.name for f in dataclasses.fields(obj)}
    for k, v in d.items():
        if k not in names:
            raise KeyError(f"unknown config key {prefix}{k}; known: {sorted(names)}")
        cur = getattr(obj, k)
        if dataclasses.is_dataclass(cur):
            if not isinstance(v, dict):
                raise TypeError(f"{prefix}{k} is a section, got {v!r}")
            _update(cur, v, f"{prefix}{k}.")
        else:
            setattr(obj, k, _coerce(v, cur, prefix + k))


def parse_value(s):
    """CLI value: YAML syntax (numbers, true/false, null, [a, b])."""
    try:
        return yaml.safe_load(s)
    except yaml.YAMLError:
        return ast.literal_eval(s)


def load_config(path=None, overrides=()):
    """Defaults, then the YAML file, then `key.sub=value` overrides."""
    cfg = Config()
    if path:
        with open(path) as f:
            _update(cfg, yaml.safe_load(f) or {})
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"override {ov!r} is not key=value")
        key, val = ov.split("=", 1)
        d = cur = {}
        parts = key.strip().split(".")
        for p_ in parts[:-1]:
            cur[p_] = {}
            cur = cur[p_]
        cur[parts[-1]] = parse_value(val)
        _update(cfg, d)
    return cfg


# Options added after the first scales_dit runs. A run whose config.yaml lacks
# one was trained without it, i.e. with the value here, not today's default.
LEGACY_VALUES = {
    ("encoder", "monthly"): False,            # annual baseline
    ("dit", "residual_norm"): False,          # residual not rescaled
    ("dit", "p_no_context"): 0.0,             # always the full context in training
    ("encoder", "qk_norm"): False,            # nn.TransformerEncoder, no QK-norm
    ("dit", "qk_norm"): False,
    ("climate", "enabled"): False,            # no end-to-end GSAT representation
    ("climate", "pool"): "mean",              # window mean of the climate states
}


def load_run_config(run_dir, verbose=True):
    """The config a run was trained with: its config.yaml, with options it
    predates set to their legacy values (LEGACY_VALUES)."""
    path = os.path.join(run_dir, "config.yaml")
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    cfg = load_config(path)
    legacy = []
    for (sec, key), val in LEGACY_VALUES.items():
        if key not in (raw.get(sec) or {}):
            setattr(getattr(cfg, sec), key, val)
            legacy.append(f"{sec}.{key}={val}")
    if "context_lengths" not in (raw.get("dit") or {}):
        cfg.dit.context_lengths = [cfg.dit.context_len]
    if legacy and verbose:
        print(f"[config] {run_dir} predates some options; using the values it was "
              f"trained with: {', '.join(legacy)}")
    return cfg
