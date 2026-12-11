"""
Configuration of a scales_original_dit run.

The MISCH-MASCH configuration (github.com/NiklasSchwind/MischMasch,
misch_masch/config.py, commit 8235e89), with the same defaults and checks,
in our YAML + `--set section.key=value` format (as scales_dit):

    data    OUR data section (scales_dit.config.DataConfig): ESM(s), cluster
            or path, scenario list, members, cache. The data come from the
            same prepare_data pipeline as scales_dit.
    crop    MISCH-MASCH `DataConfig` without the array-layout fields (n_tas,
            n_pr come from the data): window 240 months, crops at every
            month, signed cube root for pr, context lengths every multiple of
            12 up to window - 12, p_no_context 0.2, val_fraction 0.15 of the
            scenarios, seed 0. Plus `split` and `inference_stride`.
    model   MISCH-MASCH `ModelConfig`: d_model 192, depth 4, 8 heads,
            mlp_ratio 4, dropout 0.1, QK-norm; GMT encoder 128 / 4 layers /
            4 heads, cond_dim 512. One change: no clock by default
            (use_elapsed_time_feature and gmt_positional off; both on in
            MISCH-MASCH and in runs saved before the switch).
    flow    replaces `DiffusionConfig`: rectified flow instead of
            v-prediction diffusion (see model.py), `sample_steps` 100 Euler
            steps (as their 100 DDIM steps).
    train   MISCH-MASCH `TrainConfig` unchanged (batch 64, lr 2e-4, wd 0.01,
            betas (0.9, 0.99), EMA 0.999, 25k steps, 500 warm-up, cosine to
            5%, val every 500 steps on 40 fixed batches, best.pt, patience
            12 validations, spike abort 1.25, non-finite steps skipped, bf16
            autocast on CUDA), plus our run directory naming.

    python -m proto_scales.scales_original_dit.train --set data.cluster=LOCAL \
        --set train.max_steps=50000
"""

import dataclasses
import copy
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import yaml

from proto_scales.scales_dit.config import DataConfig, _plain, _update, parse_value

PR_TRANSFORMS = ("none", "signed_cbrt")
NORMS = ("monthly", "channel")
SPLITS = ("group", "member")


@dataclass
class CropConfig:
    window: int = 240                      # months per generated piece (multiple of 12)
    #: True: crops start in January only; False: every month (12x the crops,
    #: seasonal-phase augmentation; the model has a calendar-month embedding)
    january_start: bool = False
    pr_transform: str = "signed_cbrt"      # "none" | "signed_cbrt"
    #: "monthly" (MISCH-MASCH): mean/std per (channel, calendar month), which
    #: removes the seasonal cycle from the normalised field. "channel": one
    #: mean/std per channel over all months, so the network has to generate
    #: the seasonal cycle itself (from its calendar-month embedding)
    norm: str = "monthly"
    #: clean-prefix lengths (months) in training; empty = every multiple of 12
    #: up to window - 12. Must contain the inference overlap window - stride.
    context_lengths: List[int] = field(default_factory=list)
    p_no_context: float = 0.20             # fully unconditional windows
    #: "group" (MISCH-MASCH): val_fraction of the scenarios (groups), all their
    #: members, are the validation set. "member" (scales_dit): the last
    #: member of every scenario with more than one.
    split: str = "group"
    val_fraction: float = 0.15
    seed: int = 0
    #: "group" split only: if set, exactly these scenarios are the validation
    #: set (val_fraction and seed are then ignored). Pins validation when the
    #: training scenarios change, e.g. data.rm_scenarios=[abrupt-4xco2].
    val_scenarios: List[str] = field(default_factory=list)
    #: inference: months between window starts; None = window // 2 (their
    #: run script), i.e. an overlap (context) of window - stride
    inference_stride: Optional[int] = None

    def normalize(self):
        if self.window % 12 != 0:
            raise ValueError(f"crop.window must be a multiple of 12, got {self.window}")
        if self.window < 24:
            raise ValueError(f"crop.window must be >= 24, got {self.window}")
        if self.pr_transform not in PR_TRANSFORMS:
            raise ValueError(f"crop.pr_transform must be one of {PR_TRANSFORMS}, "
                             f"got {self.pr_transform!r}")
        if self.norm not in NORMS:
            raise ValueError(f"crop.norm must be one of {NORMS}, got {self.norm!r}")
        if self.split not in SPLITS:
            raise ValueError(f"crop.split must be one of {SPLITS}, got {self.split!r}")
        if not 0.0 <= self.p_no_context <= 1.0:
            raise ValueError(f"crop.p_no_context must be in [0, 1], got {self.p_no_context}")
        if not 0.0 <= self.val_fraction < 1.0:
            raise ValueError(f"crop.val_fraction must be in [0, 1), got {self.val_fraction}")
        cl = sorted({int(c) for c in self.context_lengths})
        cl = [c for c in cl if 0 < c <= self.window - 12]
        if not cl:
            cl = list(range(12, self.window, 12))
        self.context_lengths = cl
        s = self.stride
        if not 12 <= s <= self.window - 12:
            raise ValueError(f"crop.inference_stride must be in [12, window - 12], got {s}")
        if self.january_start and s % 12:
            raise ValueError("crop.inference_stride must be a multiple of 12 with january_start")

    @property
    def stride(self):
        return int(self.inference_stride or self.window // 2)


#: keys added after the first runs, with the value those runs used; a saved
#: config without the key gets this value (new runs get the dataclass default)
LEGACY_VALUES = {
    ("model", "use_elapsed_time_feature"): True,
    ("model", "gmt_positional"): True,
}


@dataclass
class ModelConfig:
    d_model: int = 192
    depth: int = 4
    n_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    max_window: int = 256                  # capacity of the learned positional table
    qk_norm: bool = True
    gmt_d_model: int = 128
    gmt_depth: int = 4
    gmt_heads: int = 4
    gmt_max_years: int = 2048
    #: elapsed years as a GMT path feature (MISCH-MASCH: on; ours: off)
    use_elapsed_time_feature: bool = False
    #: sinusoidal year-index positions in the GMT history encoder (MISCH-MASCH:
    #: on; ours: off). With both off the model gets no explicit clock: the
    #: encoder is a causal Transformer over the GMT values only
    gmt_positional: bool = False
    #: how the GMT encoder state and the path features summarise a window:
    #: "last" (MISCH-MASCH): at the window's end year; "mean": averaged over
    #: the window's months (as scales_dit's climate.pool=mean)
    gmt_pool: str = "last"
    #: cumulative-GMT path feature: "sum" (MISCH-MASCH: sum/100 of the
    #: normalised path, which also carries a clock), "leaky" (bounded,
    #: clock-free leaky integrator with e-folding time cum_tau years), "none"
    cum_feature: str = "sum"
    cum_tau: float = 1000.0
    #: running mean since the start as a path feature (MISCH-MASCH: on)
    mean_feature: bool = True
    cond_dim: int = 512
    #: number of ESMs; set by train.py from data.esms (1 = one ESM)
    n_esm: int = 1


@dataclass
class FlowConfig:
    #: flow time t in [0, 1] enters the sinusoidal timestep embedding as
    #: t * time_scale, the range of their diffusion timesteps (0..999)
    time_scale: float = 1000.0
    sample_steps: int = 100


@dataclass
class TrainConfig:
    batch_size: int = 64
    lr: float = 2e-4
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.99)
    ema_decay: float = 0.999
    max_steps: int = 25_000
    warmup_steps: int = 500
    grad_clip: float = 1.0
    log_every: int = 100
    val_every: int = 500
    ckpt_every: int = 2_000
    num_workers: int = 4
    device: str = "cuda"
    amp: bool = True
    val_batches: int = 40
    save_best: bool = True
    early_stop_patience: int = 12          # validations; 0 disables
    spike_abort_ratio: float = 1.25        # 0 disables
    skip_nonfinite_grads: bool = True
    # our run directory: <out_root>/scales_original_dit_<time>[_<tag>]
    out_root: str = "outputs_scales_original_dit"
    tag: str = ""


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    crop: CropConfig = field(default_factory=CropConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def finalize(self):
        """Validate (MISCH-MASCH `Config.finalize`)."""
        self.crop.normalize()
        m, c, t = self.model, self.crop, self.train
        if c.window > m.max_window:
            raise ValueError(f"crop.window ({c.window}) exceeds model.max_window ({m.max_window})")
        if m.cum_feature not in ("sum", "leaky", "none"):
            raise ValueError(f"model.cum_feature must be sum, leaky or none, got {m.cum_feature!r}")
        if m.cum_tau <= 0:
            raise ValueError("model.cum_tau must be > 0")
        if m.gmt_pool not in ("last", "mean"):
            raise ValueError(f"model.gmt_pool must be 'last' or 'mean', got {m.gmt_pool!r}")
        if m.d_model % m.n_heads:
            raise ValueError(f"model.d_model ({m.d_model}) must be divisible by model.n_heads")
        if m.gmt_d_model % m.gmt_heads:
            raise ValueError(f"model.gmt_d_model ({m.gmt_d_model}) must be divisible by "
                             "model.gmt_heads")
        if m.n_esm < 1:
            raise ValueError(f"model.n_esm must be >= 1, got {m.n_esm}")
        if t.val_batches < 1:
            raise ValueError("train.val_batches must be >= 1")
        if t.early_stop_patience < 0:
            raise ValueError("train.early_stop_patience must be >= 0")
        if t.spike_abort_ratio and t.spike_abort_ratio <= 1.0:
            raise ValueError("train.spike_abort_ratio must be > 1 (or 0 to disable)")
        if t.warmup_steps >= t.max_steps:
            raise ValueError("train.warmup_steps must be < train.max_steps")
        if self.flow.sample_steps < 1:
            raise ValueError("flow.sample_steps must be >= 1")
        return self

    def to_dict(self):
        return _plain(dataclasses.asdict(self))

    def save(self, path):
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_dict(cls, d):
        """For a saved run: keys it predates take the value it was trained with."""
        d = copy.deepcopy(d or {})
        for (sec, key), old in LEGACY_VALUES.items():
            d.setdefault(sec, {}).setdefault(key, old)
        cfg = cls()
        _update(cfg, d)
        return cfg.finalize()

    def summary(self):
        c, m, t = self.crop, self.model, self.train
        cl = c.context_lengths
        return "\n".join([
            f"  data        : {', '.join(self.data.esm_list())} | {len(self.data.train_scenarios())} "
            f"scenarios | split {c.split} (val_fraction {c.val_fraction})",
            f"  window      : {c.window} months ({c.window // 12} yr), january_start={c.january_start}",
            f"  context     : {cl[0]}..{cl[-1]} ({len(cl)} lengths), p_no_context={c.p_no_context}; "
            f"inference stride {c.stride}, overlap {c.window - c.stride}",
            f"  pr transform: {c.pr_transform} | norm: {c.norm}",
            f"  denoiser    : d_model={m.d_model} depth={m.depth} heads={m.n_heads} "
            f"qk_norm={m.qk_norm} dropout={m.dropout:g}",
            f"  gmt encoder : d_model={m.gmt_d_model} depth={m.gmt_depth} heads={m.gmt_heads} "
            f"elapsed_time={m.use_elapsed_time_feature}, gmt_positional={m.gmt_positional}, "
            f"gmt_pool={m.gmt_pool}, cum={m.cum_feature}"
            + (f" (tau {m.cum_tau:g} yr)" if m.cum_feature == "leaky" else "")
            + f", mean_feature={m.mean_feature}",
            f"  flow        : rectified flow, {self.flow.sample_steps} Euler steps",
            f"  training    : {t.max_steps} steps, batch {t.batch_size}, lr {t.lr:g}, "
            f"wd={t.weight_decay:g}, amp={t.amp}",
            f"  validation  : every {t.val_every} steps on {t.val_batches} batches, "
            f"save_best={t.save_best}, patience={t.early_stop_patience}, "
            f"spike_abort={t.spike_abort_ratio:g}",
        ])


def load_config(path=None, overrides=()):
    """Defaults, then the YAML file, then `section.key=value` overrides."""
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
    return cfg.finalize()
