# Prefilter + MLP on GSAT history: SSP126, all regions (2026-12-08)

ACCESS-ESM1-5, local data `/Users/vkain/data_models/data/scales_cmip6`
(about 40 members per SSP, 39 for SSP126; ssp460 is missing locally, so 11
instead of 12 DiT training scenarios). CPU, `run_prefilter_mlp.py`.

## Question

Can a function of GSAT history alone (no SSM, no DiT) fitted on the DiT
training scenarios predict SSP126 in every region? If yes, the information is
in GSAT and the SSM/DiT loses it; if no, the training data (coverage) or GSAT
as the only input is the limit.

Model: per year, inputs g, g^2 and their exponential filters (13 time scales,
1-1000 yr, started in equilibrium), a pointwise MLP (64 hidden, 2 layers, 3
seeds averaged) to all 58 regional tas. Also ridge `linear` and `prefilter`.
Every training scenario has the same total weight.

## Definition of "failing"

Per region, on the ensemble means:

1. bias(t) = model(t) - ESM(t), where the model is driven by each member's own
   GSAT and averaged over members, the ESM is the mean of the members.
2. 30-yr running mean of bias(t), SSPs from 2015 on (the historical part is
   shared by all SSPs).
3. **Sustained bias** = the running-mean value with the largest magnitude
   (signed).
4. **Noise floor**: the same statistic applied to ESM internal variability
   alone. 50 random splits of the members into two halves A, B;
   (mean A - mean B) / 2, rescaled to the variance of the full ensemble mean;
   the 0.9 quantile of the 50 sustained biases. With 39 members it is small,
   0.02-0.19 K (largest in the Arctic and Antarctic regions).
5. A region **fails** if |sustained bias| > max(0.1 K, noise floor).

The 0.1 K is a chosen tolerance (as in `classify_regions --thr`), not a
statistical bound. For the idealised training scenarios (1-2 members) the noise
floor is 0 (no split possible), so their failing counts in summary.txt are
meaningless; only the SSP rows count.

## Results (MLP, SSP126, bias from 2015)

| Training data | SSP126 | failing regions | median abs bias | BOB | SAS | SOO |
|---|---|---|---|---|---|---|
| all 11 DiT scenarios | held out | 45 | 0.14 K | +0.27 | +0.34 | -0.07 |
| all 11 + SSP126 | in training | 35 | 0.12 K | +0.26 | +0.32 | -0.07 |
| SSPs only (585, 245, 370, 534-over) | held out | 44 | 0.15 K | -0.09 | -0.20 | +0.11 |
| SSPs only + SSP126 | in training | 12 | 0.07 K | +0.06 | -0.10 | +0.05 |

Results directories: `results/ho_ssp126`, `results/in_ssp126`,
`results/ho_ssp126_ssponly`, `results/in_ssp126_ssponly`. All regions of the
four runs: `results/mlp_ssp126_four_runs.csv`.

## Interpretation

- With all scenarios, SSP126 does not fit even in training (35 regions fail):
  not a coverage gap but a conflict between the training scenarios: the same
  GSAT history gives different regional patterns.
- Without the idealised CO2-only runs the SSPs fit well together (in-sample
  1-12 failing regions instead of 20-30).
- The conflict hits aerosol-sensitive regions most: BOB +0.27 -> -0.09, SAS
  +0.34 -> -0.20 without the idealised runs, and the NH land regions (EAS,
  WCE, MED, Arctic). The bias time series show a large hump over the
  historical aerosol period (around 1950-2030) in EAS, MED, WCE, ENA. The
  idealised runs contain only CO2, but they carry 7 of the 11 scenario weights.
- SOO goes the other way: fine with all scenarios, worse SSP-only; its long
  memory is learned from the idealised runs.
- SSP126 is still partly outside the other SSPs (SSP-only: 44 failing held
  out, 12 in training): coverage on top of the conflict.

## Consequence for SSM + DiT

The SSM baseline has the same GSAT-only structure and must make the same
compromise; the DiT with `--cond_no_u` copies the baseline, hence BOB. The
old DiT (GSAT memory kernels + ESM context) could correct BOB, presumably
because its context carried the aerosol imprint.

Options:
1. A forcing input beyond GSAT (aerosol ERF or SO2 emissions per scenario) to
   the SSM readout: the physical fix, needs scenario forcing data.
2. Scenario weighting: here every scenario has the same weight; DiT training
   samples chunks per file, so its weighting depends on the member counts.
   Check with `--max_members` or other weights.

## Caveats

- No clock input in the MLP (`--models mlp_cum` adds the cumulative GSAT
  integral).
- The idealised scenarios have no noise floor (single members).
- Local data differ from the cluster data in member counts.

## Changes needed to run locally (`data_prep/prepare_data.py`)

- pandas 3.0.5 writes year 0101 as "101", which `strptime` rejects: the year
  is padded to 4 digits (`zfill(19)`), no change for 4-digit years.
- A `min(...)` recomputed inside a list comprehension per row (quadratic):
  computed once. A load with piControl went from 97 s to 0.2 s, same output.

## Commands

```
# from the repo root
python -m proto_scales.ssm_dit_model.prefilter_mlp.run_prefilter_mlp --test ssp126 --tag ho_ssp126
python -m proto_scales.ssm_dit_model.prefilter_mlp.run_prefilter_mlp --test ssp126 --add_data ssp126 --tag in_ssp126
IDEAL=(esm-1pct-brch-1000pgc-from-025 esm-1pct-brch-750pgc-from-025 esm-1pct-brch-2000pgc-from-025 \
       abrupt-4xco2 flat10-cdr-from-025 flat10-zec-from-025 flat10-from-025)
python -m proto_scales.ssm_dit_model.prefilter_mlp.run_prefilter_mlp --test ssp126 --rm_data "${IDEAL[@]}" --tag ho_ssp126_ssponly
python -m proto_scales.ssm_dit_model.prefilter_mlp.run_prefilter_mlp --test ssp126 --add_data ssp126 --rm_data "${IDEAL[@]}" --tag in_ssp126_ssponly
```

# Addendum: transformer over GSAT path summaries, with and without cum

Same four setups, `run_four_setups.sh _tf` (results/*_tf/), models mlp,
mlp_cum, transformer (causal, over g, 10-yr mean, 10/50-yr trends, running
max, overshoot depth), transformer_cum (+ cumulative GSAT / 100). 1500 steps,
3 seeds each. All regions: `results/ssp126_four_setups_all_models_tf.csv`.

SSP126, number of failing regions (of 58) / median |sustained bias| (K):

| Training data | SSP126 | mlp | mlp_cum | transformer | transformer_cum |
|---|---|---|---|---|---|
| all 11 | held out | 45 / 0.14 | 41 / 0.14 | 42 / 0.13 | 48 / 0.14 |
| all 11 + SSP126 | in training | 35 / 0.12 | 34 / 0.11 | **5 / 0.06** | **3 / 0.05** |
| SSPs only | held out | 44 / 0.15 | 42 / 0.15 | 40 / 0.15 | 44 / 0.15 |
| SSPs only + SSP126 | in training | 12 / 0.07 | 8 / 0.06 | 1 / 0.05 | 1 / 0.05 |

Selected regions, signed sustained bias (K), held out -> in training, all 11
scenarios:

| region | mlp | transformer | transformer_cum |
|---|---|---|---|
| BOB | +0.27 -> +0.26 | +0.11 -> -0.03 | +0.15 -> -0.04 |
| SAS | +0.34 -> +0.32 | +0.13 -> -0.05 | +0.17 -> -0.05 |
| SOO | -0.07 -> -0.07 | -0.14 -> -0.07 | +0.07 -> +0.03 |
| RFE | -0.41 -> -0.32 | -0.53 -> -0.15 | -0.50 -> -0.11 |
| TIB | -0.33 -> -0.26 | -0.33 -> -0.08 | -0.33 -> -0.08 |
| GIC | -0.25 -> -0.24 | +0.37 -> +0.24 | -0.37 -> +0.19 |

## Interpretation

- The transformer removes the conflict between idealised runs and SSPs: with
  SSP126 in training it fits SSP126 in all but 3-5 regions, while the MLP
  still fails in 35. It sees the shape of the whole GSAT path and can tell
  the scenario types apart (historical warming vs abrupt / 1 %/yr from
  piControl). The in-sample SSP fits improve too (ssp245 0-2 failing).
- Held out, the transformer is no better than the MLP (42-48 failing): SSP126
  is outside what the training scenarios cover, for every GSAT-only model.
  Recognising the scenario type by its path shape does not transfer to a new
  path.
- cum does not help on held-out SSP126 (48 vs 42 failing).
- Held-out BOB and SAS are much better with the transformer (+0.11 / +0.13
  vs +0.27 / +0.34 with the MLP), but still at the tolerance.
- The worst held-out regions for all models are the NH high latitudes and
  continental Asia (RFE, ARO, TIB, GIC, WSB, NEN, EAS): ACCESS warms them
  more (or GIC less) in SSP126 than any model predicts from the other
  scenarios.

## Consequence

SSP126 generalisation from GSAT alone is limited by coverage, not by the model
class: a sequence model fits it once it is in training, none predicts it when
held out. Including SSP126 in training (the planned run with flat10-cdr held
out instead) is necessary. The SSM+DiT should aim at the transformer's
in-sample quality. Its forced readout is close to the MLP here (pointwise on
filtered GSAT; the SSM adds a u-GRU before its reservoirs, so it is not purely
pointwise), and the MLP in-sample leaves 35 regions failing where the
transformer leaves 3-5. Worth checking how the SSM baseline does on SSP126 in
training. The
transformer's advantage is path shape (trends, running maximum, overshoot
depth), not cum.

# Addendum: held-out flat10-cdr-from-025 (SSP126 in training)

`--test flat10-cdr-from-025 --add_data ssp126 --rm_data flat10-cdr-from-025
--models mlp transformer transformer_cum`, results/ho_flat10cdr_tf/.
flat10-cdr has one member: noise floor pooled from the pseudo single members
of the SSPs (as in classify_regions; median 0.24 K, up to 1.3 K in the
Arctic). (The script now does this itself below `--min_members`; for this run
the floor was added afterwards to sustained_bias.csv and the plots.)

GSAT path (500 yr incl. the piControl part in front): flat until about yr
250, rise to 2.5 K at yr 348, then removal down to about 0 K at yr 500.

| model | failing regions | median abs bias | median bias / floor |
|---|---|---|---|
| mlp | 56 | 0.68 K | 2.6 |
| transformer | 43 | 0.51 K | 1.6 |
| transformer_cum | 41 | 0.46 K | 1.7 |

- Up to the GSAT peak (about yr 350) all models follow the ESM (flat10, the
  same path so far, is in training). All the error is in the decline phase
  (yr 380-500), which no training scenario covers: none comes back down from
  2.5 K to about 0 K.
- MLP: fails in one direction, too cold almost everywhere (GIC -2.7, ARO -2.4,
  NEU -2.2 K): it maps the low GSAT to a cool state, while the ESM regions
  stay warm (lagged response or hysteresis).
- Transformers: fail in both directions with ±2 K (RAR +1.9, RFE +1.8, TIB
  +1.8, CNA +1.7 vs SAM -2.1, EPO -2.0, NSA -1.9). With or without cum
  similar: cum is not the cause of the old 1-2 K flat10-cdr error; the
  transformer's flexibility is, outside its coverage.
- SOO +0.4 / +0.2 K and BOB -0.1 / +0.2 K (transformer / with cum) are among
  the better regions here.

## Consequence

A deep GSAT decline (CDR) is outside the coverage of the other scenarios for
every GSAT-only model. The MLP errs predictably (too cold), the transformer
unpredictably. To emulate overshoot declines, at least one such scenario must
be in training; holding out flat10-cdr tests extrapolation, not
interpolation. Holding out a scenario whose decline is bracketed by training
scenarios (e.g. ssp534-over with flat10-cdr in training) would be the fairer
overshoot test.

# Addendum: held-out ssp534-over (SSP126 and flat10-cdr in training)

`--test ssp534-over --add_data ssp126 --rm_data ssp534-over --models mlp
transformer transformer_cum`, results/ho_ssp534over_tf/. 39 members,
split-half noise floor. GSAT: 2.0 K in 2040, peak 2.7 K around 2060, 2.4 K in
2100, 1.9 K from 2150 (a moderate decline, bracketed by the training
scenarios, unlike flat10-cdr).

Failing regions / median |sustained bias| (K), by start of the evaluation:

| from | mlp | transformer | transformer_cum |
|---|---|---|---|
| 2015 | 43 / 0.12 | 37 / 0.14 | 42 / 0.15 |
| 2040 (after the split from ssp585) | 34 / 0.11 | 37 / 0.14 | 42 / 0.15 |
| 2100 | 30 / 0.10 | 32 / 0.10 | 38 / 0.13 |

(From 2015 the MLP still carries the historical aerosol hump, around 2000,
which it cannot fit even in training; from 2040 is the clean comparison.)

Worst regions from 2040: mlp GIC -0.38, ARO +0.34, EAN -0.33, NEU +0.32, TIB
-0.30; transformer EEU +0.37, WAN +0.33, NEN +0.32, EAN +0.27, SAM -0.26;
transformer_cum CNA +0.51, NEU +0.44, WCE +0.37, ENA +0.36. SOO -0.17 / +0.12
/ -0.04, BOB +0.11 / -0.14 / -0.16 K (mlp / transformer / transformer_cum).

With the pooled floor the idealised training scenarios now have meaningful
counts: in-sample the transformers fit them (0-2 failing, abrupt-4xco2 3-9),
the MLP does not (3-15).

## Overall picture (GSAT-only models, held-out scenarios)

| held out | median abs bias | failing regions | character |
|---|---|---|---|
| SSP126 | 0.13-0.14 K | 41-48 | coverage (fits in training) |
| ssp534-over | 0.11-0.15 K (from 2040) | 34-42 | moderate, both signs |
| flat10-cdr | 0.46-0.68 K | 41-56 | extrapolation of the decline |

- No GSAT-only model meets 0.1 K on any held-out scenario; with SSP126 in
  training the transformer meets it on almost all regions. A held-out
  scenario costs about 0.1-0.15 K median, 0.3-0.5 K in the worst regions,
  when it lies within the training scenarios; several tenths to 2 K when it
  does not (flat10-cdr).
- The transformer is the best in-sample fit and no better held out; cum makes
  held-out results slightly worse each time.
- Benchmark for SSM+DiT: per region, compare its held-out bias to these
  numbers. At the transformer's level it is at the limit of what GSAT history
  determines; above it, the SSM/DiT loses information.

# Addendum: the trained SSM (annual_elbo_dit_20261204_161623_forced_readout)

`eval_ssm.py --ssm_run /Users/vkain/data_models/models/annual_elbo_dit_20261204_161623_forced_readout
--test ssp126 --ref results/ho_ssp126_tf --tag ssm_ho_ssp126`, results/ssm_ho_ssp126/.
Same 11 training scenarios as ho_ssp126_tf (SSP126 held out). Forced readout
64, warming_taus [1000], 4 reservoirs per region (SOO: 48, 131, 336, 857 yr).
ssm = mean over 32 free-running z, ssm_z0 = z = 0. Only the SSM baseline, no
DiT.

Failing regions / median |sustained bias| (K):

| scenario | ssm | ssm_z0 | mlp | transformer |
|---|---|---|---|---|
| SSP126 (held out) | 44 / 0.13 | 43 / 0.12 | 45 / 0.14 | 42 / 0.13 |
| ssp245 | 6 / 0.05 | 3 / 0.04 | 21 / 0.08 | 0 / 0.04 |
| ssp370 | 19 / 0.08 | 18 / 0.08 | 31 / 0.10 | 12 / 0.07 |
| ssp534-over | 17 / 0.08 | 10 / 0.08 | 23 / 0.10 | 11 / 0.06 |
| ssp585 | 17 / 0.07 | 8 / 0.06 | 25 / 0.09 | 7 / 0.05 |
| idealised (7) | 1-4 | 0-4 | 4-12 | 0-10 |

SSP126 held out, selected regions (K): SOO +0.06 (transformer -0.14), BOB
+0.17 (+0.11), SAS +0.22 (+0.13), GIC +0.31 (+0.37), RFE -0.40 (-0.53).

- Held out, the SSM baseline is at the level of the best GSAT-only model:
  44 failing regions vs 42 for the transformer, same median. Better than the
  transformer in RFE, NEU, EAN, SOO, TIB; worse in ESB, SAS, BOB, WCE, ARO.
- In training it is clearly better than the MLP and close to the transformer
  with z = 0 (ssm_z0); the mean over free-running z is worse on the SSPs
  (ssp585 17 vs 8 failing): the nonlinear emission over z shifts the mean
  (E[f(z)] != f(E[z])), mostly in the NH continental regions (EEU, WSB, WCE).
- SOO: the baseline is fine held out (+0.06 K); the +0.1 K SOO error of the
  SSM+DiT on SSP126 comes from the DiT. BOB: the baseline +0.17 K is the BOB
  error seen in the DiT with `--cond_no_u`; the transformer does a bit better
  (+0.11 K).

Consequence: the SSM's forced pathway is not the bottleneck for held-out
scenarios; it is at the GSAT-only limit. For production (all scenarios in
training), its in-sample fit is close to the transformer's; the remaining gap
comes from the free-running z (ssm vs ssm_z0).
Caveat: scored on the local data (about 40 members per SSP), the SSM was
trained on the cluster data.

# Addendum: calendar test (elapsed years, as in the old ScalesMesh DiT)

`--test ssp126 --models mlp_t transformer_t --tag ho_ssp126_t`: the same 11
training scenarios, SSP126 held out, + elapsed years / 100 since the start of
the trajectory (calendar for SSPs).

SSP126 held out, failing regions / median |sustained bias|:
mlp 45 / 0.138, mlp_t 43 / 0.137, transformer 42 / 0.125,
transformer_t 43 / 0.127, ssm 44 / 0.132.

| region | mlp | mlp_t | transformer | transformer_t | ssm |
|---|---|---|---|---|---|
| BOB | +0.27 | +0.18 | +0.11 | +0.13 | +0.17 |
| SAS | +0.34 | +0.21 | +0.13 | +0.20 | +0.22 |
| EAS | -0.16 | -0.20 | -0.23 | -0.21 | -0.18 |
| SOO | -0.07 | +0.09 | -0.14 | +0.07 | +0.06 |
| WCE | -0.24 | -0.13 | -0.14 | -0.08 | -0.20 |

- Held out, the calendar does not help: 43 failing regions with or without
  it; BOB +0.13 vs +0.11, SAS worse (+0.20 vs +0.13). It helps in some regions
  (EAN, SOO, WCE) and hurts in others (ENA, ESB, NEU).
- In training it helps, mostly the MLP (ssp585 15 vs 25 failing, ssp534-over
  18 vs 23): the calendar lets it fit the historical aerosol hump.
- So the calendar is not why the old DiT got BOB right on SSP126. Remaining
  candidates: its training scenarios (SSP-only training gives BOB -0.09 held
  out), or how it was evaluated (ESM context, start year).

# Addendum: SSM + DiT, baseline conditioning, SSP126 held out (2026-12-09)

## Setup

The DiT on top of the frozen SSM above (trained without SSP126), with the
conditioning chosen after reviewing the old ScalesMesh DiT:
`--dit_residual --cond_no_u --baseline_rank 32` (z + low-rank SSM baseline +
field memory + month, no GSAT/u summaries), `--hidden 192 --depth 4 --heads 6
--cond_dim 256`, `--ctx_offset_std 0.1`, context and block 120 months. Two
runs: `--dit_dropout 0` and `--dit_dropout 0.1`.

Why no GSAT summaries: with u in the conditioning (`--cond_mem_u`) the DiT
ignored the baseline and took a shortcut from the instantaneous GSAT, which
broke SOO on SSP126. The old ScalesMesh DiT (causal GMT transformer, path
features, no SSM) had no baseline; its forced response was GSAT-only, which is
at the same held-out limit as our baseline (sections above).

Evaluation: `eval_elbo_dit_bias --scenarios ssp126 --max_trajs 10
--start_years 2010`, 10 members, years 2010-2299. New: `ens_mean_bias.py`
(also called at the end of eval_elbo_dit_bias) scores the ensemble mean over
members with the same sustained-bias metric and a split-half noise floor
(ensmean_summary.txt, ensmean_*.csv/png). Lead tables per region from
bias.npz (mean of the members' biases).

Curves: SSM emit = the baseline; DiT tf = teacher-forced (true ESM context
each block); DiT free = the forecast. "free - emit" and "tf - emit" are what
the DiT itself adds to the baseline.

## Results (no dropout)

Ensemble mean, tas, failing regions / median |sustained bias| (K):

| curve | n_fail | median | max |
|---|---|---|---|
| SSM emit | 40 | 0.145 | 0.54 |
| DiT tf | 26 | 0.117 | 0.33 |
| DiT free | 47 | 0.159 | 0.46 |

- The baseline is at the GSAT-only limit, as in the local benchmark (44 / 0.13
  from 1850). Same pattern: too cold in NH high-latitude land and Asia (RFE,
  EEU, ESB, WSB, TIB, EAS), too warm in SAS, BOB, SWS, GIC.
- With the true context the DiT corrects about a third of the baseline error;
  free-running it is worse than its own baseline.
- The `(full)` variants (z read from the whole history since 1850) are
  identical to three decimals to the 50-yr read, including the DiT samples.
  Unexplained: either the full read is cut to the same window, or the
  forecast does not depend on z. Check (e.g. run with z = 0 / shuffled).

Bias by lead (K, mean of 10 members), selected rows:

| region | curve | 1-10 | 1-50 | 51-100 | 101-200 | 201+ |
|---|---|---|---|---|---|---|
| BOB | SSM emit | +0.08 | +0.06 | +0.06 | +0.15 | +0.18 |
| BOB | free - emit | -0.06 | -0.03 | -0.01 | -0.05 | -0.05 |
| SOO | DiT free | +0.05 | +0.07 | +0.04 | +0.02 | +0.01 |
| WCE | free - emit | -0.02 | +0.04 | -0.22 | -0.14 | -0.14 |
| WCE | tf - emit | -0.02 | +0.09 | -0.09 | -0.02 | -0.02 |
| RAR | free - emit | +0.08 | +0.04 | -0.24 | -0.16 | -0.14 |
| RAR | tf - emit | +0.08 | +0.09 | -0.09 | -0.07 | -0.02 |
| WNA | free - emit | -0.04 | -0.02 | -0.10 | -0.11 | -0.13 |
| SAS | SSM emit | +0.16 | +0.03 | +0.08 | +0.18 | +0.23 |
| SAS | DiT free | +0.01 | -0.03 | +0.09 | +0.15 | +0.18 |

- SOO is fixed: with `--cond_no_u` the DiT follows the baseline, all curves
  within about 0.05 K.
- BOB: the late warm trend is the baseline's (GSAT-only limit once SSP126
  stabilises); the DiT adds a small constant -0.05, i.e. slightly helps.
- In the first decade the DiT corrects the baseline's offset from the context
  (SAS +0.16 -> +0.01, RFE -0.10 -> 0), as intended.
- NH land (WCE, RAR, WNA, MED): the DiT goes cold in years 51-100
  (2060-2110, after the SSP126 GSAT peak), also teacher-forced (-0.09), and
  free-running keeps the offset (about -0.14 after year 200) instead of
  returning to the baseline. Not classic exposure bias (no steady growth with
  lead): a mapping error in the decline phase, plus block-to-block persistence
  in free mode. Hypothesis for the dip: without SSP126, the only training
  examples of declining GSAT are ssp534-over and the idealised CDR runs.
- TIB, EAS, RFE: the DiT adds about 0 or slightly warm; their errors are the
  baseline's.

## Dropout 0.1

SSM emit is identical (frozen SSM), so differences are the DiT's.

| region | tf - emit 51-100 | free - emit 51-100 | free - emit 201+ |
|---|---|---|---|
| WCE | -0.092 -> -0.054 | -0.217 -> -0.163 | -0.138 -> -0.131 |
| RAR | -0.091 -> -0.047 | -0.235 -> -0.198 | -0.144 -> -0.128 |
| WNA | -0.058 -> -0.052 | -0.098 -> -0.091 | -0.128 -> -0.130 |
| MED | -0.032 -> -0.013 | -0.079 -> -0.060 | -0.057 -> -0.059 |

- Dropout halves the teacher-forced dip and tf - emit after year 100 is now
  about 0 in WCE, RAR, MED: most of the dip was overfitting to the few
  decline examples.
- The late free-running offset (about -0.13 in WCE, RAR, WNA after year 200)
  is unchanged: it is the gap between free and teacher-forced, i.e. the DiT
  continuing the level of its own context.
- BOB, SOO, the regional mean, TIB, EAS, RFE, SAS: unchanged within about
  0.02 K (SOO free slightly warmer late, +0.02).
- The persistence is not the field memory (EMAs of 1, 5, 20 yr over the
  10-yr context only); it is block-to-block copying of the context level,
  which `ctx_offset_std` is meant to suppress. With s ~ U(0, 0.1) the typical
  training offset is about half of 0.1 (normalised units), below the drift.

## Consequences

- Keep the baseline conditioning without u (`--cond_no_u`) and dropout 0.1.
- Next run (in progress): `--ctx_offset_std 0.2`, otherwise unchanged. Must
  improve: free - emit in WCE, RAR, WNA after year 100 towards the tf values.
  Must not get worse: DiT tf and the first-decade correction from the context
  (larger offsets also discount real decadal persistence); if it does, 0.15.
- The remaining errors in BOB, SAS, TIB, RFE, EAS are the baseline's
  (GSAT-only limit); the DiT cannot fix them without information beyond GSAT.
- Open: the identical `(full)` curves (does the forecast use z?); in-sample
  check of the decline phase on ssp534-over; possibly keep the idealised CDR
  runs out of the DiT training (baseline keeps them).

## Commands

```
python -m proto_scales.ssm_dit_model.eval_elbo_dit_bias --run_dir <RUN> \
    --scenarios ssp126 --max_trajs 10 --start_years 2010 --regions SOO BOB
# on an existing output directory:
python -m proto_scales.ssm_dit_model.ens_mean_bias --eval_dir <RUN>/eval_bias_<ckpt>
```
`--max_trajs` caps the total over all scenarios, not per scenario.

# Addendum: ctx_offset_std 0.2, seasonal cycle, scales_dit and ScalesMesh on our metric (2026-12-09)

## ctx_offset_std 0.2 (SSM + DiT, SSP126 held out)

Same as the dropout run, `--ctx_offset_std 0.2`. DiT free fails 46 tas
regions (no dropout 47, baseline alone 40). The northern-land cold dip is
smaller but not gone; free - emit after year 200 (K):

| region | no dropout | dropout 0.1 | + ctx_offset_std 0.2 |
|---|---|---|---|
| WCE | -0.14 | -0.13 | -0.10 |
| RAR | -0.14 | -0.13 | -0.10 |

The first-decade correction from the context is kept.

## The normalised fields keep the seasonal cycle

The per-region standard scaling does not remove the mean seasonal cycle:
about 96 % (median) of the normalised tas variance is seasonal (pr about
70 %). Internal variability is about 0.17 normalised units (median, down
to 0.04). An annual-level error of 0.1 K is therefore almost invisible in
the DiT's flow loss, and a DiT trained in these units copies its context
level instead of learning it. `scales_dit` (below) generates the residual
around a per-calendar-month baseline, scaled per channel and calendar month
(`dit.residual_norm`).

## scales_dit

New package `proto_scales/scales_dit` (config in `configs/default.yaml`,
overrides with `--set`): stage 1 trains the GSAT transformer of this study
(3 seeds, causal, the path summaries above) as the baseline, per calendar
month; stage 2 trains the DiT on the residual, with random context length
(1-10 yr) and no context with p 0.2, as in the old ScalesMesh DiT. The
inference API is that of the SSM + DiT (`load_scales_dit_annual`,
`sample_blocks`, `ssm_mean`), so `eval_elbo_dit_bias` evaluates its runs
unchanged ("SSM emit" is then the transformer baseline).

First run (annual baseline, the first code version), SSP126 held out: the
DiT follows the baseline. SOO is good; TIB is about -0.25 K from 2080, the
known GSAT-only error (this study: -0.33 for every model). Running now: full
field generation (`dit.residual=false`, `dit.cond=[hidden]`, encoder trained
end to end), `train.stride=37`.

Training time: an epoch is every window at the stride (7 months by default),
about 3000 steps per epoch on the full data; 130 epochs were about 400k
steps (ScalesMesh: at most 25k). Use `train.stride=37` and fewer epochs.

## ScalesMesh DiT on our metric

`eval_scalesmesh.py` scores the published SCALES-MESH v1.0 emulations
(Zenodo record 23034786, emulated_data.zip; only the needed file is
fetched) with our metric. ACCESS-ESM1-5 SSP126, 195 samples (5 per member)
against the 39 local members, results in `results/scalesmesh_ssp126/`:

| | tas failing (of 58) | median \|sb\| |
|---|---|---|
| ScalesMesh DiT (full field, GMT encoder with elapsed time) | 47 | 0.165 K |
| SSM + DiT, DiT free (dropout, ctx_offset_std 0.2) | 46 | |
| SSM baseline | 40 | |
| GSAT transformer (this study, held out) | 42 | 0.13 K |

30-yr mean bias (K), centred on:

| region | 1990 | 2050 | 2100 | 2150 | 2200 | 2250 |
|---|---|---|---|---|---|---|
| RFE | +0.06 | -0.17 | -0.34 | -0.46 | -0.28 | -0.07 |
| NEN | +0.01 | -0.05 | -0.14 | -0.41 | -0.28 | -0.14 |
| TIB | +0.03 | -0.01 | -0.17 | -0.28 | -0.16 | -0.06 |
| MED | +0.03 | -0.05 | -0.15 | -0.28 | -0.16 | -0.06 |
| WCE | +0.00 | -0.05 | -0.16 | -0.24 | -0.17 | -0.04 |
| SOO | -0.00 | +0.04 | +0.06 | +0.05 | +0.09 | +0.08 |
| BOB | +0.01 | -0.04 | -0.08 | -0.06 | +0.03 | +0.06 |

- The same signature as our models: no bias in the historical period, a
  cold dip over northern land and Asia from about 2080 to 2220. SOO and BOB
  pass (+0.09).
- The paper's per-region NMAE (annual, whole trajectory including the
  historical period, against pattern scaling) does not show this; the
  sustained bias does.
- pr: 57 of 58 fail, but pr has no threshold, only the noise floor (39
  members make it small), so the count says little.
- Caveat: the record's metadata.json describes only the SSP245 arrays (a
  5-ESM checkpoint with SSP126 in training, test SSP245). Which checkpoint
  made the SSP126 file is not documented there.

## Consequences

- Neither the residual design nor full-field generation removes the
  northern-land error: every GSAT-driven emulator tested (MLP, transformer,
  SSM, SSM + DiT, ScalesMesh DiT) has it. About 40-47 failing tas regions
  on held-out SSP126 is the current GSAT-only level, not a defect of the
  SSM + DiT.
- What could move it is information beyond GSAT (e.g. aerosol or CO2
  forcing as encoder inputs).
- Next: the running scales_dit full-field run as the direct comparison,
  then a production setup to build the multi-ESM version on.

```
python -m proto_scales.ssm_dit_model.prefilter_mlp.eval_scalesmesh \
    --model_path <data>/ACCESS-ESM1-5 --scenario ssp126 \
    --out proto_scales/ssm_dit_model/prefilter_mlp/results/scalesmesh_ssp126
```

# Addendum: scales_dit residual vs full field, SSP126 held out (2026-12-10)

## Runs

Both 100 epochs (50 were not enough for abrupt-4xco2), `train.stride=37`,
monthly baseline, residual scaling, random context, `encoder.clock=[cum]`,
the 11 training scenarios of `train_scenarios.txt` (SSP126 held out; with
abrupt-4xco2, without ssp460 and 1pctco2):

- residual: `scales_dit_20261210_100047_ho_ssp126`, DiT around the frozen
  GSAT-transformer baseline, `dit.cond=[baseline]`.
- full field: `scales_dit_20261210_084319_ho_ssp126`, `dit.residual=false`,
  `dit.cond=[hidden]`, encoder trained by the DiT loss
  (`encoder.freeze=false`, `encoder.finetune_weight=0`). Its "SSM emit"
  curve (57 failing) is meaningless: the baseline head no longer matches the
  changed encoder.

Multi-GPU runs needed `find_unused_parameters=True` in DDP (the field memory
gets no gradient in steps without context); fixed in `scales_dit/train.py`.

Evaluation: `eval_elbo_dit_bias`, all 39 local ACCESS SSP126 members, start
2010, 10 samples per member, epoch 100; `eval_bias_latest_39/` in each run.

## Results

tas, 39 members:

| | failing (of 58) | median \|sb\| |
|---|---|---|
| residual: baseline | 50 | 0.149 K |
| residual: DiT free | 49 | 0.148 K |
| residual: DiT tf | 35 | 0.117 K |
| full field: DiT free | 52 | 0.176 K |
| full field: DiT tf | 46 | 0.156 K |
| ScalesMesh DiT | 47 | 0.165 K |

| region | residual baseline | residual DiT free | full DiT free | ScalesMesh | floor |
|---|---|---|---|---|---|
| SOO | +0.11 | +0.12 | +0.12 | +0.09 | 0.03 |
| BOB | +0.16 | +0.14 | +0.17 | +0.09 | 0.02 |
| SAS | +0.21 | +0.18 | +0.21 | -0.13 | 0.03 |
| TIB | -0.38 | -0.39 | -0.38 | -0.29 | 0.04 |
| RFE | -0.56 | -0.52 | -0.55 | -0.47 | 0.09 |
| WCE | -0.27 | -0.21 | -0.28 | -0.26 | 0.09 |
| RAR | -0.25 | -0.25 | -0.46 | -0.28 | 0.14 |
| EAS | -0.22 | -0.22 | -0.33 | -0.28 | 0.05 |
| NEU | +0.29 | +0.48 | +0.31 | -0.21 | 0.13 |
| GIC | +0.20 | +0.39 | +0.36 | -0.27 | 0.17 |

pr, median |sb| (mm/day), DiT free: residual 0.078, full field 0.087,
ScalesMesh 0.052; BOB -0.26 / -0.38 / -0.38.

- Residual is better than full field: 49 vs 52 failing, lower median, smaller
  |sb| in 36 of 58 regions; full field is worse in RAR and EAS. pr too.
- The northern-land cold bias (TIB, RFE, WCE) is the same in both and in
  ScalesMesh: not a question of baseline vs full field.
- The residual DiT adds about +0.2 K in NEU and GIC over its baseline, in
  free and tf alike (so not exposure bias). To check.
- Not directly comparable with the SSM + DiT numbers above (40 / 46 with 10
  members): more members give a lower noise floor, so more failing regions.

## Why ScalesMesh is still slightly better in some regions

ScalesMesh's advantage is small and not uniform: 47 vs 49 failing, but a
higher tas median (0.165 vs 0.148 K) and better than our residual DiT free in
only 26 of 58 regions. It is better in BOB, SAS, TIB, RFE and pr. Candidates,
most likely first:

1. SSP126 may have been in its training. The record's metadata (for the
   SSP245 file) lists SSP126 among the training scenarios; the checkpoint of
   the SSP126 file is not documented. In-sample, the GSAT transformer fails
   only 3-5 regions, so this alone could explain the difference.
2. Five ESMs pooled in training (shared normalisation): more data and
   different response patterns may regularise the forced response.
3. Scenario set: ScalesMesh has 1pctco2 and ssp460 and no abrupt-4xco2. The
   idealised runs corrupt the aerosol-sensitive regions (BOB/SAS, addendum
   above), and abrupt-4xco2 is the most extreme.
4. Model details: context up to 39 yr (ours 10), signed cube root for pr
   (likely why its pr is better), DDPM v-prediction.
5. Evaluation: generated from 1850 instead of conditioned on each member up
   to 2010 (both scored from 2015).

Elapsed time `t` is unlikely: the calendar test above gave 43 vs 42 failing
held out (BOB +0.13 vs +0.11, SAS worse).

Cheap tests: ask which checkpoint produced the SSP126 file (1); stage 1 of
scales_dit with the ScalesMesh scenario set (3, minutes); (2) is tested by
the multi-ESM setup.

## Next

Production setup: residual scales_dit, extended to several ESMs.
