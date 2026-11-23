# Pre-DR4 assumptions to replace when DR4 arrives (register, 2026-11-23)

Everything the code takes from Gaia DR3/EDR3, from DR3-era calibrations or from our pre-DR4 simulation that DR4
(2026-12-02: 66 months, epoch photometry for every source, one row per transit) will supersede. Each row says how the
code behaves if it is left unchanged on DR4 data: **loud** (raises) or **silent** (runs, gives wrong or biased numbers).
The aim: no silent row left when the DR4 run starts. Audit of 2026-11-23 (read-only sweep of src/, studies/, tests/);
line numbers as of commit 34b5d6c. Guards proposed at the end; none built yet.

Already right (checked against the June 2026 draft data model, `data/dr4/draft/`, §11.1): the epoch columns' names, the
time origin BJD(TCB) − 2455197.5, `transit_id`'s bit layout and the flag bits the reader uses. They still need a
re-check against the **final** data model on release (row A3).

## A. Epoch photometry format (`observations/gaia_epochs.py`)

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| A1 | `_flags_dr4`, l. 107–110 | the four flag columns read with `cols.get(name, zeros)` | final names and shapes | **silent**: a renamed or missing flag column reads as "no problem"; bad BP/RP rows kept |
| A2 | `as_columns`, l. 188–196 | masked flags filled with 0 / False | — | **silent**: a masked flag means "no problem" |
| A3 | `RELEASES`, `FLAG_MAP`, l. 77–125 | the draft model's columns and bits (some draft bits deliberately unused) | the final model | renamed column **loud**; reassigned bit **silent** |
| A4 | `write_exchange_file`, l. 212–214 | `time_reference_jd = 2455197.5`, TCB, hard-coded | confirm on release | **silent** (drift and bad-epoch windows, gaps) |
| A5 | `fov_of`, l. 89–91 | `1 + ((transit_id >> 15) & 3)` | confirm | codes 3–4: the validator **loud**, `systematics._fov_index` silent |
| A6 | `studies/gaia_archive.py` `load_epochs` l. 208, `fetch_epochs` l. 250 | `release="Gaia DR3"`; DR3's per-source arrays flattened via `n_transits` | per-transit rows | **loud** (KeyError), unless a scalar `n_transits` appears (silent replication) |
| A7 | `studies/gaia_archive.py` l. 26–27 | `DATALINK_MAX = 50`, `ROW_CAP = 50 000` (anonymous, Nov 2026) | re-check | slow, not wrong |
| A8 | tests (`test_gaia_epochs.py` l. 51, 86, 101) | read files written by our own `simulation/dr4_files.py`, same draft names | — | circular: a real schema change is caught by no test. Fix: a fixture from real DR4 rows on release |

## B. Photometric system and passbands

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| B1 | `gaia_epochs.py` l. 85 `PHOTOMETRIC_SYSTEM` | "Gaia DR3" written into every DR4 file | DR4's zero points | **silent** mislabel (fluxes fine; any magnitude or Jy conversion wrong) |
| B2 | `photometric_systems.py` l. 95–104 `GAIA_DR3`; defaults in `unit_conversions` l. 180/198/216, `lightcurve.py` l. 70/124, `lightcurve_set.py` l. 77 | Riello+2021 zero points and pivots | DR4's | **silent** for magnitudes/Jy |
| B3 | `simulation/dr4_files.py` l. 89–91; `validation/self_challenge.py` l. 248–249, 360 | simulated magnitudes and F_ref from DR3 zero points | — | simulated flux and S/N scale slightly off if DR4's zero points differ |
| B4 | `stars/band_ratios.py` l. 41 `PIVOTS`; `amortized/parameters.py` | DR3 pivots | DR4 passbands | **silent**, small (r_BP, r_RP prior centres) |
| B5 | `simulation/waveforms.py` l. 101, `amortized/loader.py` l. 146, `self_challenge.py` l. 153 | band ratios (1, 1.4, 0.8) ± 15 %, a guess | calibrate on DR4 amplitudes | silent; multiband only (the first run is G only) |
| B6 | `stars/synthetic_photometry.py` l. 44, 61 | MARCS columns G3/BP3/RP3 (EDR3 passbands) | DR4 passbands if they differ | **silent**: BCs, colours, A_G/A_BP/A_RP in the wrong passband |
| B7 | `stars/colour_temperature.py` l. 82–97 `GIANTS`; `stars/colours.py` l. 39–45; `stars/thermometer.py` l. 72 `EMPIRICAL` | Mucciarelli+2021 on EDR3 magnitudes | DR4 colours | **silent**: T_eff biased by any passband or zero-point shift |
| B8 | `stars/thermometer.py` l. 67–69 `FLOORS` | set for EDR3-calibrated systematics | re-check | silent |

## C. Astrometry

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| C1 | `studies/50_december_list.py` `zero_points()`, `ZP_MEAN`; `49_dust_prior_dr3.py` l. 34; `37_dr3_counts.py` l. 71; `tasks/dust_prior.py` (`zero_point`) | Lindegren+2021 (`gaiadr3_zeropoint`), −0.017 mas mean | DR4's own recipe | **silent**: the DR3 package returns numbers for DR4 inputs |
| C2 | `stars/thermometer.py` (`fit_star`), `stars/dust_prior.py` | assume the caller subtracted the zero point | — | **silent**: no check that it was |
| C3 | the December list (`list.npz`: `parallax_corrected`, `m_g_bright`), study 49's dust priors | DR3 parallaxes | DR4 parallaxes | **silent**: distances, A₀ priors, luminosities stay DR3's unless recomputed |
| C4 | `observations/infrared.py` l. 42 `EPOCH_GAIA` | 2016.0 | DR4's `ref_epoch` (likely not 2016.0) | silent, mas-level against a 1.5″ radius |
| C5 | `50_december_list.py` docstring | (fixed 2026-11-23: the parallax error scales as T^−½, not T^−1.5) | DR3's ϖ/σ = 2 is DR4's ≈ 2.8, so the cut is a generous superset | — |

## D. Source identity and the archive

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| D1 | the December list, `tasks/dust_prior.py` l. 66/82, `tasks/infrared.py` l. 377/387, the thermometer's join by source_id | DR3 `source_id` | DR4 IDs; `dr3_neighbourhood` maps them | **silent**: changed IDs drop out or mismatch |
| D2 | `50_december_list.py` l. 86/90, `41_dr3_rehearsal.py`, `38_dr3_context.py`, `37_dr3_counts.py` | `gaiadr3.*` tables | `gaiadr4.*`; `has_epoch_photometry` moves to `all_source_flags` | keep querying DR3 (silent) |
| D3 | `gaia_archive.py` l. 29 `DR3_RANDOM_INDEX_MAX`; `38_dr3_context.py` l. 62 | DR3's row count | DR4's | silent: wrong sampled fraction |
| D4 | `gaia_archive.py` l. 24–25 `LEVEL3`, `N_LEVEL3` | source_id = HEALPix level 12 × 2³⁵ | kept in the draft | verify |

## E. Observing pattern (the simulator, hence every training set)

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| E1 | `simulation/data_gaps.py` l. 32–45 | EPSL/NSL boundaries (NSL start 1.7 d off the draft's), `T_DR4_END` 2020-01-20; `dr3_gaps()` empty if gaiaunlimited is absent | DR4's published gaps | **silent** |
| E2 | `simulation/gaia_dr4.py` l. 35, 51; `commanded_scanning_law.py` l. 36 | DR3 gaps only, none after 2017-05-28 (half the baseline); random loss 0.2 | DR4's gaps and losses | **silent**: the epoch library, training sets and self-challenges carry the wrong window function |
| E3 | `simulation/systematics.py` l. 193–198 | drift steps at DR3 gap ends only | DR4's calibration breaks | silent (simulation) |
| E4 | `conventions.py` l. 125–131 `obmt_to_tcb` | gaiaunlimited's linear relation | re-check | fine to a day |
| E5 | `amortized/encoder.py` l. 79, 87, 103 | `MAX_ROWS_DR4 = 1024`, log-rows centre 5.4 ± 0.5, f_min = 1/4000, from the simulated sampling | real row counts | above 1024 **loud**; otherwise silent covariate shift |

## F. Noise, instrument and outliers

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| F1 | `tasks/pipeline.py` l. 120–122 → `pipeline_files.py` l. 266, `evidence_pipeline.py` l. 108 | a neutral `InstrumentModel()`: error scale 1, no jitter, no outliers, no drift | fitted on DR4 (the population's instrument nodes) | **silent**: DR4's errors taken as exact |
| F2 | `grid_refinement.py` l. 84, `head_probe.py` l. 121, `posterior_check.py` l. 56–57, `detected_weights.py` l. 105; `amortized/exact.py` l. 59; `amortized/input_mixture.py` l. 45–46 | outlier rate 0.005 (the simulator's), floor 0.1, dof 1; the encoder's 0.01 | measured on DR4 | **silent** |
| F3 | `simulation/photometric_noise.py` l. 27–31; `simulation/star_data.py` l. 49; `self_challenge.py` l. 110–132 | an illustrative σ_G(G), band errors (1, 2, 2), FoV offset 5 × 10⁻⁴, drift 5 × 10⁻⁴, blends 5 % | DR4's epoch errors and systematics | silent training/data mismatch |
| F4 | `star_inference/object_nuisance.py` l. 116–129; `evidence_pipeline.py` l. 100 | blend prior on DR3's `ipd_gof_harmonic_amplitude` scale, but the column is never carried (`sources_from_gaia` l. 172–185) | DR4's distribution | silent: always the fallback τ₀ |

## G. Selection and domain

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| G1 | `amortized/domain.py` l. 47–51 (T1) | G 8–13, ≥ 30 rows and ŝ_G ≤ 0.1 set on the simulated sampling and noise | re-derive on DR4; ŝ_G depends on F1's error scale | **silent** |
| G2 | `50_december_list.py` l. 65–71 | DR3 quantities with margins | the final cut on DR4 values | fine as a superset, if the final cut is redone on DR4 |

## Guards (proposed, none built)

Highest leverage first; each turns silent rows into loud ones:

1. **The reader requires every DR4 flag column** (no `.get` default; a masked flag is an error, not a zero): A1, A2.
2. **Inputs carry their release and are checked.** The exchange file records the Gaia release, `solution_id` and the
   data model version; every step that uses a release-specific constant (zero point, photometric system, passbands,
   gaps, table names, `EPOCH_GAIA`) asserts it matches, and refuses "DR4" until its DR4 constant is filled in: A4, B1–B2,
   B6–B7, C1, C4, D2, E1–E2.
3. **The zero-point step refuses non-DR3 input**, and parallax-consuming code takes an explicit `zero_point_applied`
   (or the release) instead of assuming: C1–C2.
4. **`pipeline-shard` refuses real data with a neutral `InstrumentModel`**: F1.
5. **DR4 IDs through `dr3_neighbourhood`** before the dust-prior, infrared and thermometer joins, with a count of
   unmatched stars in the summary: D1, C3.
6. **A real-DR4 fixture** (a few hundred stars' rows on release) replaces the circular tests: A3, A8.
7. **A DR4 checklist run on December 2**: recompute C3 on DR4 parallaxes, refit F1–F3 and G1 on DR4, re-derive E1–E2.
