"""
multi_esm_elbo_dit
==================

Multi-ESM version of `ssm_dit_model.annual_elbo_dit`: one latent process and
one DiT for several ESMs, told apart by a CNP latent z_cnp inferred from a
context set of the ESM's own (tas, pr, GSAT) months. It follows
`scales_cnp.DeepCnpSsmforESM`, the original monthly SSM with a CNP wrapper.

    q(z_cnp | context) = N(mu, sigma^2)     pointwise MLP over the context
                                            months, mean-aggregated
    p(z_cnp)           = N(0, I)            (with 5 ESMs a regulariser of
                                            scale, not a real prior)

Where z_cnp enters
-------------------
Latent process (`MultiESMForcedAnnualELBO`), tas and pr heads each:
  - pattern scaling   P u + c  ->  (P + dP(z_cnp)) u + (c + dc(z_cnp)).
                      P, c are the pooled multi-ESM ridge fit (frozen
                      buffers, as before); dP, dc are linear in z_cnp, so with
                      a 4-dim z_cnp they are a rank-4 family around the pooled
                      pattern. Regional warming per degree of GSAT is where
                      ESMs differ most.
  - FiLM on the residual emission's input [z, f]:
                      e -> e * (1 + gamma(z_cnp)) + beta(z_cnp)
The transition and the reservoir timescales are shared.

DiT (`ESMDiT1D`): z_cnp -> MLP -> added to the diffusion-timestep embedding,
i.e. it drives every block's adaLN (shift / scale / gate), the way DiT
conditions on a class label. It is global per sample, so it goes through
adaLN and not the per-token conditioning; and it is computed once from the
true history, so ESM identity cannot drift when later blocks run on generated
context.

All new layers are zero-initialised: with any z_cnp the model is at first
exactly the single-ESM model, so single-ESM checkpoints warm-start cleanly.

The CNP encoder lives inside the latent process (keys
`ssm_encoder.ssm.cnp.*`): `--freeze_ssm` freezes it with the emission it
feeds, so the DiT's baseline cannot move under it, and `ssm_weights` /
`load_matching` carry it like any other latent-process weight.

Training vs inference context
------------------------------
`loss(..., cnp_ctx=...)` takes the CNP context set separately. In training it
is a window from another run of the same ESM (`MultiESMWindowDataset`), so
z_cnp cannot encode anything specific to the target window (its warming
level, an ENSO phase); only what all runs of the ESM share helps. At inference
(`sample_blocks`, `ssm_mean`) it is by default the history the latent encoder
reads, the only context there is. Both are windows of the same length from
the same ESM, so the encoder's input distribution is the same in both cases.

KL
---
KL(q(z_cnp) || N(0, I)) is added to the latent-process loss with weight beta
(`cnp_kl_weight`, default the ELBO's `kl_weight`, warmed up with it), divided
by the same (years x regions) as the ELBO terms, so it is the true ELBO's KL
for the super-window at beta = 1.

How z_cnp reaches the emission
-------------------------------
`ForcedAnnualELBO.elbo` / `rollout_loss` / `pr_loss` and the wrapper's
`_prepare` call `emit_mean(z, u, f)` deep down. Rather than thread z_cnp
through every signature, the wrapper sets it for the duration of one call
(`MultiESMForcedAnnualELBO.esm_condition`, a context manager; the DiT's
`esm_vec` likewise). Calling an emission outside it raises.
"""

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from proto_scales.ssm_dit_model.annual_elbo_dit import (
    _SSM_KEYS, AnnualELBOOutpaintingDiT, ForcedAnnualELBO, load_matching,
    model_kwargs_from_config, read_run_config, ssm_kwargs_from_state_dict,
    ssm_state_from_file)
from proto_scales.ssm_dit_model.annual_ssm import MONTHS_PER_YEAR
from proto_scales.ssm_dit_model.conditioning import as_phase
from proto_scales.ssm_dit_model.dit import DiT1D

_PFX = "ssm_encoder.ssm."
CNP_KEYS = ("z_cnp_dim", "cnp_r_dim", "cnp_hidden")
MULTI_SSM_KEYS = tuple(_SSM_KEYS) + CNP_KEYS


def _zero_linear(n_in, n_out):
    lin = nn.Linear(n_in, n_out)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


def month_features(n, start_month, device):
    """
    (sin, cos) of the calendar month of n consecutive months, [B or 1, n, 2].
    `start_month`: int, or a [B] tensor (one phase per item).
    """
    sm = torch.as_tensor(start_month, device=device).reshape(-1, 1).long()
    m = (sm + torch.arange(n, device=device)) % MONTHS_PER_YEAR
    ang = (2.0 * math.pi / MONTHS_PER_YEAR) * m.float()
    return torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1)


def cnp_kl(mu, sigma):
    """KL(N(mu, sigma^2) || N(0, I)) summed over dims, [B]."""
    return (0.5 * (mu ** 2 + sigma ** 2 - 1.0) - torch.log(sigma)).sum(-1)


# ─────────────────────────────────────────────────────────────────────────────
# CNP encoder
# ─────────────────────────────────────────────────────────────────────────────
class CNPContextEncoder(nn.Module):
    """
    Context set -> q(z_cnp) = N(mu, sigma^2). Each point (one month: tas, pr,
    u, sin/cos month) goes through the same MLP; the mean over points is
    mapped to (mu, sigma). Order-free, so it sees the joint distribution of
    (forcing, response) over the context (pattern, spread, seasonal
    dependence), not its dynamics; the latent process' z handles those.
    sigma >= `sigma_min` as in `scales_cnp.CnpLatentEncoder`.
    """

    def __init__(self, point_dim, z_dim=4, r_dim=128, hidden=256, sigma_min=0.1):
        super().__init__()
        self.sigma_min = float(sigma_min)
        self.point_mlp = nn.Sequential(
            nn.Linear(point_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, r_dim))
        self.head = nn.Sequential(
            nn.Linear(r_dim, hidden), nn.SiLU(), nn.Linear(hidden, 2 * z_dim))

    def forward(self, points):
        r = self.point_mlp(points).mean(dim=1)
        mu, s = self.head(r).chunk(2, dim=-1)
        sigma = self.sigma_min + (1.0 - self.sigma_min) * F.softplus(s)
        return mu, sigma


# ─────────────────────────────────────────────────────────────────────────────
# Latent process
# ─────────────────────────────────────────────────────────────────────────────
class MultiESMForcedAnnualELBO(ForcedAnnualELBO):
    """
    `ForcedAnnualELBO` whose emissions depend on z_cnp: ESM-specific pattern
    scaling (pooled fit + dP(z_cnp)) and FiLM on the residual emission's
    input, separately for tas and the pr head. Everything else is shared.

    The emissions read z_cnp from `esm_condition(c)`; see the module docstring.
    """

    def __init__(self, y_dim, u_dim, z_cnp_dim=4, cnp_r_dim=128, cnp_hidden=256,
                 **kwargs):
        super().__init__(y_dim, u_dim, **kwargs)
        self.z_cnp_dim = int(z_cnp_dim)
        self.cnp = CNPContextEncoder(2 * y_dim + u_dim + 2, z_dim=self.z_cnp_dim,
                                     r_dim=cnp_r_dim, hidden=cnp_hidden)
        emit_in = self.z_dim + self.feat_dim
        self.ps_delta = _zero_linear(self.z_cnp_dim, y_dim * (u_dim + 1))
        self.film = _zero_linear(self.z_cnp_dim, 2 * emit_in)
        if self.pr_emission:
            self.ps_pr_delta = _zero_linear(self.z_cnp_dim, y_dim * (u_dim + 1))
            self.film_pr = _zero_linear(self.z_cnp_dim, 2 * emit_in)
        self._c = None
        self._c_pr = None

    # -----------------------
    # conditioning
    # -----------------------
    @contextlib.contextmanager
    def esm_condition(self, c, c_pr=None):
        """Emissions inside this block use z_cnp `c` [B, z_cnp] (pr head: `c_pr`)."""
        prev = (self._c, self._c_pr)
        self._c, self._c_pr = c, (c if c_pr is None else c_pr)
        try:
            yield
        finally:
            self._c, self._c_pr = prev

    def _cond_for(self, x, pr=False):
        c = self._c_pr if pr else self._c
        if c is None:
            raise RuntimeError("MultiESMForcedAnnualELBO: emission called without "
                               "z_cnp; wrap the call in `esm_condition(c)`")
        if c.shape[0] != x.shape[0]:
            raise ValueError(f"z_cnp has batch {c.shape[0]}, emission input {x.shape[0]}")
        return c.view(c.shape[0], *([1] * (x.dim() - 2)), c.shape[-1])

    def _ps_delta(self, layer, c, u):
        d = layer(c).unflatten(-1, (self.y_dim, self.u_dim + 1))   # [..., R, Du+1]
        return (d[..., :-1] * u.unsqueeze(-2)).sum(-1) + d[..., -1]

    @staticmethod
    def _film(layer, c, e):
        g, b = layer(c).chunk(2, dim=-1)
        return e * (1.0 + g) + b

    # -----------------------
    # emissions
    # -----------------------
    def emit_mean(self, z, u, f=None):
        c = self._cond_for(z)
        e = self._film(self.film, c, self._emit_in(z, f))
        return (self.pattern_scaling(u) + self._ps_delta(self.ps_delta, c, u) + self.emit_res(e)
                + self.forced_nonlinear(u, f))

    def emit_mean_pr(self, z, u, f=None):
        c = self._cond_for(z, pr=True)
        e = self._film(self.film_pr, c, self._emit_in(z, f))
        return (u @ self.ps_pr_weight.T + self.ps_pr_bias
                + self._ps_delta(self.ps_pr_delta, c, u) + self.emit_res_pr(e)
                + self.forced_nonlinear(u, f, pr=True))

    # -----------------------
    # CNP
    # -----------------------
    def esm_posterior(self, tas, pr, u, start_month=0):
        """
        q(z_cnp | context) from monthly normalised tas, pr [B, T, R], u [B, T, Du]
        and the calendar month of the first month (int or [B]). Returns
        (mu, sigma), each [B, z_cnp].
        """
        B, T, _ = tas.shape
        mf = month_features(T, start_month, tas.device).to(tas.dtype).expand(B, -1, -1)
        return self.cnp(torch.cat([tas, pr, u, mf], dim=-1))


# ─────────────────────────────────────────────────────────────────────────────
# DiT
# ─────────────────────────────────────────────────────────────────────────────
class ESMDiT1D(DiT1D):
    """
    `DiT1D` whose adaLN vector is t_embed(t) + esm_embed(z_cnp). z_cnp is read
    from `self.esm_vec` [B, z_cnp], set by the wrapper for one call.

    `cond_drop` > 0: in training, each sample's ESM embedding is replaced by a
    learned null vector with that probability (classifier-free style), so the
    DiT also works without z_cnp and `esm_off` can measure what it adds.
    """

    def __init__(self, in_channels, cond_dim, max_len, hidden=384, depth=8, heads=6,
                 mlp_ratio=4.0, z_cnp_dim=4, cond_drop=0.0):
        super().__init__(in_channels, cond_dim, max_len, hidden=hidden, depth=depth,
                         heads=heads, mlp_ratio=mlp_ratio)
        self.esm_embed = nn.Sequential(nn.Linear(z_cnp_dim, hidden), nn.SiLU(),
                                       nn.Linear(hidden, hidden))
        nn.init.zeros_(self.esm_embed[-1].weight)
        nn.init.zeros_(self.esm_embed[-1].bias)
        self.cond_drop = float(cond_drop)
        # Only with dropout: a parameter that never gets a gradient breaks DDP.
        self.esm_null = nn.Parameter(torch.zeros(hidden)) if self.cond_drop > 0 else None
        self.esm_vec = None
        self.esm_off = False

    def esm_embedding(self, B):
        if self.esm_vec is None:
            raise RuntimeError("ESMDiT1D: no z_cnp set (esm_vec); the wrapper sets it")
        e = self.esm_embed(self.esm_vec)
        if self.esm_off:
            if self.esm_null is None:
                raise ValueError("esm_off needs a model trained with esm_cond_drop > 0")
            return self.esm_null.expand(B, -1)
        if self.esm_null is not None and self.training:
            drop = torch.rand(B, 1, device=e.device) < self.cond_drop
            e = torch.where(drop, self.esm_null.expand_as(e), e)
        return e

    def forward(self, x, t_diff, cond, mask):
        B, T, _ = x.shape
        if T > self.max_len:
            raise ValueError(f"sequence length {T} exceeds max_len {self.max_len}")
        h = self.x_embed(torch.cat([x, mask], dim=-1))
        h = h + self.pos_embed[:, :T] + self.cond_embed(cond)
        c = self.t_embed(t_diff) + self.esm_embedding(B)
        for blk in self.blocks:
            h = blk(h, c)
        return self.final(h, c)


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────
class MultiESMELBODiT(AnnualELBOOutpaintingDiT):
    """
    `AnnualELBOOutpaintingDiT` with a `MultiESMForcedAnnualELBO` and an
    `ESMDiT1D`. `loss`, `ssm_mean` and `sample_blocks` take, in addition:

      cnp_ctx  (tas, pr, u, start_month): the CNP context set, monthly,
               normalised; start_month an int or [B]. Default: the history
               the latent encoder reads.
      z_cnp    [B, z_cnp] (or [z_cnp]): use this z_cnp directly (e.g. an
               interpolation between ESMs); overrides cnp_ctx.

    z_cnp is sampled from q in training (latent process not frozen), the mean
    otherwise. The DiT gets it detached with `detach_latents` (default), the
    pr head detached with `pr_detach_z` (default), as for z.

    `cnp_kl_weight`: beta for KL(q(z_cnp) || N(0, I)); default `kl_weight`.
    `esm_cond_drop`: see `ESMDiT1D`.
    """

    def __init__(self, ssm, y_dim, u_dim, cnp_kl_weight=None, esm_cond_drop=0.0, **kwargs):
        if not isinstance(ssm, MultiESMForcedAnnualELBO):
            raise TypeError("MultiESMELBODiT needs a MultiESMForcedAnnualELBO")
        super().__init__(ssm=ssm, y_dim=y_dim, u_dim=u_dim, **kwargs)
        self.cnp_kl_weight = self.kl_weight if cnp_kl_weight is None else float(cnp_kl_weight)
        self.esm_cond_drop = float(esm_cond_drop)
        self.dit = ESMDiT1D(
            in_channels=self.in_channels, cond_dim=kwargs.get("cond_dim", 256),
            max_len=self.n_total, hidden=kwargs.get("hidden", 384),
            depth=kwargs.get("depth", 8), heads=kwargs.get("heads", 6),
            z_cnp_dim=ssm.z_cnp_dim, cond_drop=esm_cond_drop)
        if self.ssm_only:
            for prm in self.dit.parameters():
                prm.requires_grad = False
        self._cnp_kl = None

    # ------------------------------------------------------------------
    # z_cnp
    # ------------------------------------------------------------------
    def esm_latent(self, tas, pr, u, start_month=0, sample=None):
        """
        (z_cnp, mu, sigma) from a context set (monthly, normalised). `sample`:
        None -> sample from q when the latent process trains, else the mean.
        """
        ssm = self.ssm_encoder.ssm
        frozen = self.ssm_encoder.frozen
        with torch.no_grad() if frozen else contextlib.nullcontext():
            mu, sigma = ssm.esm_posterior(tas, pr, u, start_month)
        if sample is None:
            sample = ssm.training and not frozen
        c = mu + sigma * torch.randn_like(mu) if sample else mu
        return c, mu, sigma

    @contextlib.contextmanager
    def _esm_conditioned(self, c, kl=None):
        ssm = self.ssm_encoder.ssm
        self.dit.esm_vec = c.detach() if self.detach_latents else c
        self._cnp_kl = kl
        try:
            with ssm.esm_condition(c, c.detach() if self.pr_detach_z else c):
                yield
        finally:
            self.dit.esm_vec = None
            self._cnp_kl = None

    def _inference_latent(self, tas_hist, pr_hist, u_hist, start_month, enc_months,
                          cnp_ctx, z_cnp):
        B = tas_hist.shape[0]
        if z_cnp is not None:
            z_cnp = torch.as_tensor(z_cnp, dtype=tas_hist.dtype, device=tas_hist.device)
            return z_cnp.expand(B, -1) if z_cnp.dim() == 1 else z_cnp
        if cnp_ctx is None:
            n_hist = tas_hist.shape[1]
            n_enc = self._enc_len(n_hist, enc_months)
            cnp_ctx = (tas_hist[:, -n_enc:], pr_hist[:, -n_enc:], u_hist[:, -n_enc:],
                       (as_phase(start_month, tas_hist.device) + n_hist - n_enc) % MONTHS_PER_YEAR)
        return self.esm_latent(*cnp_ctx, sample=False)[0]

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def loss(self, tas_ctx, pr_ctx, u_ctx, tas_fut, pr_fut, u_fut,
             block_idx=(0,), start_month=0, t=None, return_parts=False, u_pre=None,
             cnp_ctx=None, z_cnp=None):
        kl = None
        if z_cnp is not None:
            c = z_cnp
        else:
            if cnp_ctx is None:
                cnp_ctx = (tas_ctx, pr_ctx, u_ctx, start_month)
            c, mu, sigma = self.esm_latent(*cnp_ctx)
            kl = cnp_kl(mu, sigma).mean()
        with self._esm_conditioned(c, kl):
            out = super().loss(tas_ctx, pr_ctx, u_ctx, tas_fut, pr_fut, u_fut,
                               block_idx=block_idx, start_month=start_month, t=t,
                               return_parts=return_parts, u_pre=u_pre)
        return out

    def ssm_aux_loss(self, tas_ctx, pr_ctx, u_ctx, tas_fut, pr_fut, u_fut, u_pre=None):
        total, parts = super().ssm_aux_loss(tas_ctx, pr_ctx, u_ctx, tas_fut, pr_fut, u_fut,
                                            u_pre=u_pre)
        kl = self._cnp_kl
        if kl is not None and self.nll_weight > 0 and not self.ssm_encoder.frozen:
            n_years = -(-(tas_ctx.shape[1] + tas_fut.shape[1]) // MONTHS_PER_YEAR)
            beta = self.cnp_kl_weight * self.kl_beta_scale
            total = total + beta * kl / (n_years * self.y_dim)
            parts["cnp_kl"] = kl.detach()
        return total, parts

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def ssm_mean(self, tas_hist, pr_hist, u_hist, u_fut, enc_months=None, u_pre=None,
                 start_month=0, cnp_ctx=None, z_cnp=None):
        """`AnnualELBOOutpaintingDiT.ssm_mean`; `start_month` is the calendar
        month of tas_hist[:, 0] (the CNP's month features need it)."""
        c = self._inference_latent(tas_hist, pr_hist, u_hist, start_month, enc_months,
                                   cnp_ctx, z_cnp)
        with self._esm_conditioned(c):
            return super().ssm_mean(tas_hist, pr_hist, u_hist, u_fut,
                                    enc_months=enc_months, u_pre=u_pre)

    @torch.no_grad()
    def sample_blocks(self, tas_ctx, pr_ctx, u_ctx, u_fut, start_month=0,
                      n_steps=None, generator=None,
                      tas_fut_true=None, pr_fut_true=None, return_baseline=False,
                      enc_months=None, u_pre=None, cnp_ctx=None, z_cnp=None,
                      esm_free=False):
        """
        `AnnualELBOOutpaintingDiT.sample_blocks` plus `cnp_ctx` / `z_cnp` (see
        the class docstring) and `esm_free`: the DiT gets the null ESM
        embedding (the latent process still uses z_cnp); needs a model trained
        with `esm_cond_drop` > 0. Diagnostic for what z_cnp adds in the DiT.
        """
        c = self._inference_latent(tas_ctx, pr_ctx, u_ctx, start_month, enc_months,
                                   cnp_ctx, z_cnp)
        with self._esm_conditioned(c):
            self.dit.esm_off = bool(esm_free)
            try:
                return super().sample_blocks(
                    tas_ctx, pr_ctx, u_ctx, u_fut, start_month=start_month,
                    n_steps=n_steps, generator=generator, tas_fut_true=tas_fut_true,
                    pr_fut_true=pr_fut_true, return_baseline=return_baseline,
                    enc_months=enc_months, u_pre=u_pre)
            finally:
                self.dit.esm_off = False


# ─────────────────────────────────────────────────────────────────────────────
# Construction and loading
# ─────────────────────────────────────────────────────────────────────────────
def build_model(y_dim, u_dim, device="cpu", ssm_weights=None, **kwargs):
    """
    Construct `MultiESMELBODiT`. Latent-process kwargs (`MULTI_SSM_KEYS`) go to
    `MultiESMForcedAnnualELBO`, the rest to the wrapper. `ssm_weights`
    optionally warm-starts the latent process (non-strict; a single-ESM
    checkpoint loads everything but the new layers, which stay at their
    identity init).
    """
    ssm_kw = {k: kwargs.pop(k) for k in MULTI_SSM_KEYS if k in kwargs}
    for k in ("decay_efold_range", "reservoir_tau_range", "warming_taus"):
        if k in ssm_kw:
            ssm_kw[k] = tuple(ssm_kw[k])
    ssm = MultiESMForcedAnnualELBO(y_dim=y_dim, u_dim=u_dim, **ssm_kw)
    if ssm_weights is not None:
        load_matching(ssm, ssm_state_from_file(ssm_weights), tag="build_model ssm")
    return MultiESMELBODiT(ssm=ssm, y_dim=y_dim, u_dim=u_dim, **kwargs).to(device)


CKPT_PREFIX = "multi_esm_elbo_dit_epoch"
_CFG_MAP_MULTI = {"z_cnp_dim": "z_cnp_dim", "cnp_r_dim": "cnp_r_dim",
                  "cnp_hidden": "cnp_hidden", "cnp_kl_weight": "cnp_kl_weight",
                  "esm_cond_drop": "esm_cond_drop", "ctx_offset_std": "ctx_offset_std"}


def load_multi_esm_elbo_dit(run_dir, y_dim, u_dim=1, device="gpu", ema=True,
                            checkpoint=None, **model_kwargs):
    """
    Load a `MultiESMELBODiT` and its scalers from a `train_multi_esm_elbo_dit`
    run directory. Checkpoint selection as `annual_elbo_dit.load_elbo_dit_annual`
    (None / "latest" -> highest epoch, else `model_out`; "model_out"; an epoch
    number). Returns (model, tas_scaler, pr_scaler, u_scaler, esm_names).
    """
    import glob
    import os
    import re

    from proto_scales.ssm_model.scales_ssm import StandardScaler

    if device in ("gpu", "cuda"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    pat = re.compile(CKPT_PREFIX + r"(\d+)\.pt$")
    epochs = {int(m.group(1)): f for f in glob.glob(os.path.join(ckpt_dir, CKPT_PREFIX + "*.pt"))
              if (m := pat.search(f))}
    model_out = os.path.join(run_dir, "model_out")
    if checkpoint in (None, "latest"):
        if checkpoint == "latest" and not epochs:
            raise FileNotFoundError(f"no epoch checkpoints in {ckpt_dir}")
        checkpoint = max(epochs) if epochs else "model_out"
    if checkpoint == "model_out":
        if not ema:
            raise ValueError(f"{model_out} is the EMA shadow; pick an epoch for raw weights")
        path = model_out
    else:
        path = epochs[int(checkpoint)]
    sd = torch.load(path, map_location="cpu")
    if isinstance(sd, dict) and ("model" in sd or "ema" in sd):
        sd = sd["ema" if ema else "model"]
    print(f"[load_multi_esm_elbo_dit] {path} ({'ema' if ema else 'model'})")

    cfg = read_run_config(run_dir)
    kw = model_kwargs_from_config(cfg)
    kw.update({dst: cfg[src] for src, dst in _CFG_MAP_MULTI.items()
               if src in cfg and cfg[src] is not None})
    kw.update(model_kwargs)
    kw.update(ssm_kwargs_from_state_dict(sd, y_dim, u_dim))
    kw["z_cnp_dim"] = int(sd[_PFX + "ps_delta.weight"].shape[1])
    kw["cnp_hidden"] = int(sd[_PFX + "cnp.point_mlp.0.weight"].shape[0])
    kw["cnp_r_dim"] = int(sd[_PFX + "cnp.head.0.weight"].shape[1])
    if "dit.esm_null" in sd:
        kw["esm_cond_drop"] = kw.get("esm_cond_drop") or 0.1
    else:
        kw["esm_cond_drop"] = 0.0
    kw["cond_baseline"] = "cond_builder.base_proj.weight" in sd
    if kw["cond_baseline"]:
        kw["baseline_rank"] = int(sd["cond_builder.base_proj.weight"].shape[0])
    model = build_model(y_dim, u_dim, device=device, **kw)
    model.load_state_dict(sd)
    model.eval()

    S = StandardScaler
    scalers = [S.from_file(os.path.join(run_dir, f)) for f in
               ("y_scaler.out", "pr_scaler.out", "u_scaler.out")]
    esm_file = os.path.join(run_dir, "esms.txt")
    esms = open(esm_file).read().split() if os.path.exists(esm_file) else None
    return (model, *scalers, esms)
