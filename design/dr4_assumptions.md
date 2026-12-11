# Pre-DR4 assumptions to replace when DR4 arrives (register, 2026-11-23)

Everything the code takes from Gaia DR3/EDR3, from DR3-era calibrations or from our pre-DR4 simulation that DR4
(2026-12-02: 66 months, epoch photometry for every source, one row per transit) will supersede. Each row says how the
code behaves if it is left unchanged on DR4 data: **loud** (raises) or **silent** (runs, gives wrong or biased numbers).
The aim: no silent row left when the DR4 run starts. Audit of 2026-11-23 (read-only sweep of src/, studies/, tests/);
line numbers as of commit 34b5d6c (rows added later name their date). Guards at the end: 1–5 and 7 built 2026-11-23, 8 on
2026-11-26 (6 needs DR4 data); the checklist for December 2 is `design/dr4_checklist.md`.

Already right (checked against the June 2026 draft data model, `data/dr4/draft/`, §11.1): the epoch columns' names, the
time origin BJD(TCB) − 2455197.5, `transit_id`'s bit layout and the flag bits the reader uses. They still need a
re-check against the **final** data model on release (row A3).

## A. Epoch photometry format (`observations/gaia_epochs.py`)

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| A1 | `_flags_dr4`, l. 107–110 | ~~the four flag columns read with `cols.get(name, zeros)`~~ **guarded 2026-11-23**: `dr4_flag_columns` requires each, at its width | final names and shapes | now **loud** |
| A2 | `as_columns`, l. 188–196 | ~~masked flags filled with 0~~ **guarded 2026-11-23**: masked integers become `MASKED` (−1), which the DR4 reader refuses | — | now **loud** (masked booleans still False: none among DR4's flags) |
| A3 | `RELEASES`, `FLAG_MAP`, l. 77–125 | the draft model's columns and bits (some draft bits deliberately unused) | the final model | renamed column **loud**; reassigned bit **silent** |
| A4 | `write_exchange_file`, l. 212–214 | `time_reference_jd = 2455197.5`, TCB, hard-coded | confirm on release | **silent** (drift and bad-epoch windows, gaps) |
| A5 | `fov_of`, l. 89–91 | `1 + ((transit_id >> 15) & 3)` | confirm | codes 3–4: the validator **loud**, `systematics._fov_index` silent |
| A6 | `observations/gaia_archive.py` `DR4_RELEASE`, `DR4_STRUCTURE` l. 56–57, `load_raw_epochs` l. 333, `_checked_sources` l. 375 (DR4 path, 2026-11-27); DR3's `load_epochs` l. 257, `fetch_epochs` l. 303 (studies only) | DR4: `data_release="Gaia DR4"`, `DATAMODEL_GAIA` one row per transit, the product a zip of VOTables; DR3: per-source arrays flattened via `n_transits` | confirm the release name, the structure and the zip's members on release | **loud**: a wrong release name fails the call; DR3's layout (variable-length arrays) or unasked sources refused before a batch is written; an unknown member format raises |
| A7 | `observations/gaia_archive.py` l. 52, 54 | `DATALINK_MAX = 50`, `ROW_CAP = 50 000` (anonymous, Nov 2026); `load_raw_epochs` refuses more than `DATALINK_MAX` a call | re-check; 5000 a call logged in | slow, not wrong |
| A9 | `observations/scan_law.py` `COLUMNS`, `ScanLaw.from_table`; `gaia_epochs.attach_scan_angles` (added 2026-11-26, T1.19 (e)); the real table fetched by study 81 `--fetch-scan-law` (2026-11-28: one sample in 10 min, `bjd_fov1` sliced) | ψ per transit from the draft's `commanded_scan_law` (§5.2: `bjd_fov<f>`, `ra_fov<f>`, `dec_fov<f>`, `scan_angle_fov<f>`), converted to the simulator's convention (east of ecliptic north); a DR4 exchange file without ψ **refused** (`write_exchange_file`, unless `allow_no_scan_angle`) | the final table's names; its download (~17 M rows, once) and the compact `.npz` (`ScanLaw.write`, ~10 MB) as a T1.18 step | renamed column **loud** (KeyError); a different angle convention **loud** (the two fields disagree, or the axis is not 45° from the Sun); wrong times or fields **loud** (star off the scan circle) |
| A8 | tests (`test_gaia_epochs.py` l. 51, 86, 101) | read files written by our own `simulation/dr4_files.py`, same draft names | — | circular: a real schema change is caught by no test. Fix: a fixture from real DR4 rows on release |
| A10 | `gaia_epochs.epoch_rows` (`AF_WINDOW_SHIFT`, `AF_WINDOW_MASK`), the row column `af_window` kept by the clean-up and the clean files; `instrument_fit.QuietStars.window` and the quiet epochs' `window` (added 2026-12-10) | `(transit_acq_flags >> 4) & 7` per transit, read from DR4's data model §11.1; bit 4 is the fainter AF window class (on in 3/11/42/91 % of transits at G 12.7–13.1, and those read 1.0–1.7 ppt fainter: the G ≈ 13 step, DR4 book `sec:drb_g13`); DR3 has no such field (no column) | the final model's bits 4–6 | **silent** if the bits moved: the class would be noise; the check is that bit 4's share still rises from ~0 to ~1 across G 12.7–13.1. **Loud for a missing field (2026-12-10)**: the giants' likelihood takes the fainter window's offset as a column (`object_nuisance.window_offsets`, from `Epochs.window`), and `star-stage` refuses DR4 files without `af_window` (`pipeline.refuse_no_window`; `--allow-no-window` to run old files without it) |

## B. Photometric system and passbands

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| B1 | `gaia_epochs.py` `PHOTOMETRIC_SYSTEMS` | **guarded 2026-11-23**: DR4 files say "Gaia DR4" and record `gaia_release` | DR4's zero points | now **loud** for conversions |
| B2 | `photometric_systems.py` `GAIA_DR3`; defaults in `unit_conversions` l. 180/198/216, `lightcurve.py` l. 70/124, `lightcurve_set.py` l. 77 | Riello+2021; **`GAIA_DR4` added 2026-11-23 with unknown (NaN) zero points that raise** | DR4's: fill in `GAIA_DR4` | DR4 files now **loud**; code that defaults to `GAIA_DR3` without reading a file's system is still silent |
| B3 | `simulation/dr4_files.py` l. 89–91; `validation/self_challenge.py` l. 248–249, 360 | simulated magnitudes and F_ref from DR3 zero points | — | simulated flux and S/N scale slightly off if DR4's zero points differ |
| B4 | `stars/band_ratios.py` l. 41 `PIVOTS`; `amortized/parameters.py` | DR3 pivots | DR4 passbands | **silent**, small (r_BP, r_RP prior centres) |
| B5 | `simulation/waveforms.py` l. 101, `amortized/loader.py` l. 146, `self_challenge.py` l. 153 | band ratios (1, 1.4, 0.8) ± 15 %, a guess | calibrate on DR4 amplitudes | silent; multiband only (the first run is G only) |
| B6 | (**guarded 2026-11-23**: the thermometer refuses any system but Gaia DR3) `stars/synthetic_photometry.py` l. 44, 61 (2026-11-28: the campaign's thermometer takes DR3's G, BP, RP from the December list, by DR3 id, so it runs on day one; DR4's photometry once its relations exist) | MARCS columns G3/BP3/RP3 (EDR3 passbands) | DR4 passbands if they differ | **silent**: BCs, colours, A_G/A_BP/A_RP in the wrong passband |
| B7 | (**guarded** with B6) `stars/colour_temperature.py` l. 82–97 `GIANTS`; `stars/colours.py` l. 39–45; `stars/thermometer.py` l. 72 `EMPIRICAL` | Mucciarelli+2021 on EDR3 magnitudes | DR4 colours | **silent**: T_eff biased by any passband or zero-point shift |
| B8 | `stars/thermometer.py` l. 67–69 `FLOORS` | set for EDR3-calibrated systematics | re-check | silent |

## C. Astrometry

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| C1 | (**guarded 2026-11-23**: every parallax consumer states its zero point, C2) `studies/50_december_list.py` `zero_points()`, `ZP_MEAN`; `49_dust_prior_dr3.py` l. 34; `37_dr3_counts.py` l. 71; `tasks/dust_prior.py` (`zero_point`) | Lindegren+2021 (`gaiadr3_zeropoint`), −0.017 mas mean | DR4's own recipe | **silent**: the DR3 package returns numbers for DR4 inputs |
| C2 | `stars/thermometer.py` (`fit_star`), `tasks/dust_prior.py`, `stars/star_list.precut_dr4` and task `dr4-list` (2026-11-28) | **guarded 2026-11-23**: `fit_star` needs `zero_point_applied=True`; `dust-prior` and `dr4-list` need `--zero-point` (a number or `corrected`); studies 82 and 83 state 0.0 mas for DR4 (the pre-cut, the campaign's dust priors): unknown before DR4's paper, and 0 keeps more stars than DR3's −0.017 | DR4's own zero point when published: the dust priors rerun with it | now **loud** if unstated |
| C3 | the December list (`list.npz`: `parallax_corrected`, `m_g_bright`), study 49's dust priors (study 83 recomputes them on DR4's parallaxes, 2026-11-28) | DR3 parallaxes | DR4 parallaxes | **silent**: distances, A₀ priors, luminosities stay DR3's unless recomputed |
| C4 | `observations/infrared.py` `EPOCH_GAIA` (2026-11-28: study 81 fetches DR4's `ref_epoch`; `infrared-match` passes it to the match) | 2016.0; **guarded 2026-11-23**: a table's `ref_epoch` wins | DR4's `ref_epoch` (the draft's example query implies J2017.5) | silent only if a DR4 table lacks `ref_epoch` |
| C5 | `50_december_list.py` docstring | (fixed 2026-11-23: the parallax error scales as T^−½, not T^−1.5) | DR3's ϖ/σ = 2 is DR4's ≈ 2.8, so the cut is a generous superset | — |
| C6 | `tasks/metallicity.py` `GSPSPEC_FLAG_LENGTH`; `observations/gaia_mirror._plain` | 59 characters, read from the pre-cut's values (2026-12-03: 2.77 × 10⁶ finite, from 44 to 59 digits, the largest all nines; under L = 59, 1.79 × 10⁶ clean, the 44–46-digit values): the mirror's reader had turned DR4's digit-string `flags_gspspec` into float64 (leading zeros lost), so no star passed "first 13 flags zero" and `dr4-thermometer-v1` fitted every star at the prior; the reader now keeps text as text, and `clean_gspspec` reads the numbers by value (< 10^(L−13)) | DR4's data model's length, and whether its first 13 characters are DR3's 13 parameter flags (the data model was not published when checked) | **loud** for the length (a value longer than L raises); **silent** for the flags' meaning: the v2 metallicity validation's clean-against-all comparison with APOGEE is the check |
| C7 | `epochs-to-clean` (the clean-up), every DR4 light curve; `observations.common_dimming` (`DR4_COMMON_DIMMING_WINDOWS`, `DR4_COMMON_BRIGHT_WINDOWS` 8001–8011) | **dropped and counted since 2026-12-03**; three windows **widened the same day** to 6874–6881, 6896.5–6902, 6911.5–6924 (the quiet stars' 5-MAD dimming share 2.5–7 % just outside the first edges, against ~1 %; `dr4-bright-grid-v1` cleaned with the first, `dr4-npe-pilot-v0` with the widened) (`clean_file_from_batch`, `in_common_windows`; `--keep-common-windows` to keep them; runs cleaned before, the bright pilot's included, keep them); **the version recorded since 2026-12-06** (T1.28 R5: `COMMON_WINDOWS`' `dr4-w0`, the first, and `dr4-w1`, the widened; each clean file's `common_windows`, `kept` if none, read from its times for a file from before; the quiet epochs, the instrument file and the stage files carry it, and `star-merge` refuses shards of two versions); before: the epochs in five windows of the mission (BJD − 2 450 000: 6874–6880, 6898–6902, 6912–6924, 7124–7126, 7150–7156) kept, though many stars dim in them (up to 46 % of the quiet stars' epochs at 7150–7156, 45 ppt at G 12–13.5) and DR4's flags do not mark them (2026-12-03) | the windows dropped in the clean-up, or flagged | **silent**: a few epochs a giant dimmed by 1–5 %, in passes, for the outlier component to absorb |

## D. Source identity and the archive

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| D1 | (**mapping built 2026-11-23**: `observations.source_identity`, never guessing; **the list's DR4 rows fetched through it 2026-11-28**: study 81, `dr4_table_of`, `probable_match` read strictly, the counts in its summary) the December list, `tasks/dust_prior.py` l. 66/82, `tasks/infrared.py` l. 377/387, the thermometer's join by source_id | DR3 `source_id` | DR4 IDs; `dr3_neighbourhood` maps them | **silent**: changed IDs drop out or mismatch |
| D2 | `50_december_list.py` l. 86/90, `41_dr3_rehearsal.py`, `38_dr3_context.py`, `37_dr3_counts.py`; study 81's `gaiadr4.dr3_neighbourhood`, `gaiadr4.gaia_source`, `gaiadr4.astrophysical_parameters` and their columns, from the draft (2026-11-28; its `--check` runs five rows first) | `gaiadr3.*` tables | `gaiadr4.*`; `has_epoch_photometry` moves to `all_source_flags` | keep querying DR3 (silent) |
| D3 | `observations/gaia_archive.py` l. 59 `DR3_RANDOM_INDEX_MAX`; `38_dr3_context.py` l. 62 (study 81's quiet stars measure DR4's own largest `random_index` first, 2026-11-28) | DR3's row count | DR4's | silent: wrong sampled fraction |
| D4 | `observations/gaia_archive.py` l. 50–51 `LEVEL3`, `N_LEVEL3` | source_id = HEALPix level 12 × 2³⁵ | kept in the draft | verify |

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
| F1 | (**guarded 2026-11-23**: `pipeline-shard` refuses real Gaia epochs with it unless `--allow-neutral-instrument`; **the release carried through the clean step 2026-11-26**, `write_clean`, so that `star-stage` sees it, audit D1) `tasks/pipeline.py` l. 120–122 → `pipeline_files.py` l. 266, `evidence_pipeline.py` l. 108 | a neutral `InstrumentModel()`: no jitter, no outliers, no drift (the reported errors as they are: no error scale, 2026-11-24) | fitted on DR4's quiet stars (task `instrument-fit`, T1.16) | **silent**: DR4's errors taken as exact |
| F2 | `star_inference/star_stage.py` `OUTLIER_FLOOR`, `OUTLIER_DOF` (the DR4 path's Cauchy, width floor 0.1; audit D3); `grid_refinement.py` l. 84, `head_probe.py` l. 121, `posterior_check.py` l. 56–57, `detected_weights.py` l. 105; `amortized/exact.py` l. 59; `amortized/input_mixture.py` l. 45–46 | outlier rate 0.005 (the simulator's), floor 0.1, dof 1; the encoder's 0.01 | measured on DR4 | **silent** |
| F3 | `simulation/photometric_noise.py` l. 27–31; `simulation/star_data.py` l. 49; `self_challenge.py` l. 110–132 | an illustrative σ_G(G), band errors (1, 2, 2), FoV offset 5 × 10⁻⁴, drift 5 × 10⁻⁴, blends 5 % | DR4's epoch errors and systematics | silent training/data mismatch |
| F4 | `star_inference/object_nuisance.py` l. 116–129; `evidence_pipeline.py` l. 100 | blend prior on DR3's `ipd_gof_harmonic_amplitude` scale, but the column is never carried (`sources_from_gaia` l. 172–185) (**T1's stage can replace it, 2026-12-01**, audit F6: `--blend-prior physical`, the star's mixture, F5; `fixed`, the default for now, and the class-evidence pipeline keep it; the stage stores A_IPD where the source has it) | DR4's distribution | silent: always the fallback τ₀ |
| F5 | `simulation/blend_prior.py` `BlendPrior` (added 2026-11-26, T1.19 (f)); `MASS_PRIOR`; `star_inference/star_stage.py` `blend_mixture`, `T1_MEDIAN_STAR` (**wired into T1's likelihood 2026-12-01**, audit F6, behind `--blend-prior physical`) | a provisional star-count model (sky mean at G < 21 from DR3's 1.8 × 10⁹ sources; no bulge or arms), Andrae+2018's BC_G (DR2's G passband), Raghavan+2010's binaries; distances without extinction; the giant's mass log-normal about 1.2 M☉ (0.15 dex), T1's median star (log L 3.0, 4100 K, G 13) for missing values | calibrate the counts on DR4's own source densities around T1's stars; DR4's BC_G if the passband changed; the masses from the population fit | **silent**: the v2 stream's blends, hence the head's training, and the stage's blend prior per star (each node's likelihood stored: a recalibrated prior is a reweighting, `star_stage.blend_reweighted`, if the nodes' scales hold) |
| F6 | `observations/gaia_mirror.py` (`healpix_range`, `read_table`, `per_transit`), `tasks/dr4_mirror.py` (`SOURCE_COLUMNS`, `AP_COLUMNS`, `NEIGHBOURHOOD_COLUMNS`), study 102's directory names (added 2026-12-01) | the mirror laid out as DR3's bulk download: each table a directory of files named by a HEALPix range (level 8), CSV/ECSV gzipped (or FITS, Parquet), epoch photometry per source with arrays as text or per transit; DR4's draft column names | the mirror's actual layout and names (its listing on December 2) | **loud**: `mirror-check` raises on a missing column or a name without a range; a misordered CCD-flag array would be **silent** (`dr4_flag_columns` checks only its size) |

## H. Metallicity (added 2026-11-23, T1.17)

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| H1 | `stars/thermometer.py` (`fit_star(feh=0.0)`), no task assigning [Fe/H] (2026-11-28: task `thermometer` assigns [Fe/H] by T1.17's ladder, DR4's GSP-Spec clean, else GSP-Phot, the error inflated by the validation's pull; else the population's mean and width) | solar by default; no source chosen | DR4's own metallicities, validated (T1.17) | **silent**: T_eff and the mass biased by any metallicity spread |
| H2 | the (ℓ, τ) covariance (2026-11-28: the 3 × 3 covariance with [Fe/H] carried into the population fit, `Survey.R_obs`) | [Fe/H] taken as exact | its error propagated (3 × 3 with [Fe/H]) | **silent**: errors understated, correlations missing |

| H3 | `stars/spectral_labels.py` (`TEFF_SD`, `MH_INFLATION`), `tasks/thermometer.py --labels` (thermometer v4, 2026-12-03) | T_eff and [M/H] from the RVS/XP spectra's labels (Andy Casey's χ² fits), σ_T = 30 K, σ_φ = 1.2 σ_rep (≥ 0.03), measured against APOGEE DR17 (study 121) | the labels' temperature scale is their synthetic grid's: −53 K from APOGEE overall, −124 K at 3 300–3 600 K, +26 K from GALAH there (the surveys differ by ~150 K) | **silent**: a scale offset moves every star's τ (and ℓ through BC_K) together, and the domain's hot edge; ν_max ∝ T^{−½} moves ~1 % per 75 K. Carry a population-level T_eff offset (prior ±75 K at the cool end) in the population fit, or show the law insensitive to it |
| H4 | `stars/spectral_labels.py` (`RV`, `A0_FRACTION`), `stars/label_luminosity.py` (thermometer v5, 2026-12-04) | A₀ = 3.1 E(B − V) from the labels' E(B − V) (the labels' own law assumed MARCS's: Cardelli/O'Donnell, R_V = 3.1); A_K/A₀ = 0.118 from MARCS for each star's spectrum; σ_A = max(3.1 σ_E,rep, 0.05 A₀) (study 123) | the labels' extinction law (ask Andy); against APOGEE's A_K from H − [4.5] the scale reads A_K/A₀ = 0.137 | **silent**: a law that differs moves A_K, hence ℓ, by ~0.02 mag × A₀ (0.008 dex per magnitude of A₀) for every star together, more for the reddened disc stars; show the law insensitive to it, or carry a common A_K/A₀ in the population fit |

## G. Selection and domain

| # | Where | Now | DR4 | If unchanged |
|---|---|---|---|---|
| G1 | `amortized/domain.py` l. 47–51 (T1) | G 8–13, ≥ 30 rows and ŝ_G ≤ 0.1 set on the simulated sampling and noise | re-derive on DR4; ŝ_G depends on F1's jitter | **silent** |
| G2 | `50_december_list.py` l. 65–71 | DR3 quantities with margins | the final cut on DR4 values | fine as a superset, if the final cut is redone on DR4 |

## Guards (1–5, 7 and 8 built; 6 waits for DR4 data)

Highest leverage first; each turns silent rows into loud ones:

1. **Built 2026-11-23.** The reader requires every DR4 flag column (no `.get` default; a masked flag is an error,
   not a zero): A1, A2 (`tests/test_dr4_guards.py`).
2. **Built 2026-11-23 where data flow** (files record `gaia_release`; the DR4 photometric system raises; the thermometer
   refuses non-DR3 passbands; the crossmatch reads `ref_epoch`): B1, B2, B6, B7, C4. Simulation-side constants (E1–E3) and
   the DR3 studies' table names (D2, D3) have no runtime guard: the checklist covers them.
   **Inputs carry their release and are checked.** The exchange file records the Gaia release (`gaia_release`, kept in
   clean files since 2026-11-26, audit D1); `solution_id` and the data model version are **not yet recorded** (to do); every step that uses a release-specific constant (zero point, photometric system, passbands,
   gaps, table names, `EPOCH_GAIA`) asserts it matches, and refuses "DR4" until its DR4 constant is filled in: A4, B1–B2,
   B6–B7, C1, C4, D2, E1–E2.
3. **Built 2026-11-23** (C2: stated, never assumed). **The zero-point step refuses non-DR3 input**, and parallax-consuming code takes an explicit `zero_point_applied`
   (or the release) instead of assuming: C1–C2.
4. **Built 2026-11-23.** `pipeline-shard` refuses real data with a neutral `InstrumentModel`: F1; and `star-stage`,
   since the release survives the clean step (2026-11-26, audit D1).
5. **Built 2026-11-23** (`observations.source_identity`; wired into the DR4 joins when they are written). **DR4 IDs through `dr3_neighbourhood`** before the dust-prior, infrared and thermometer joins, with a count of
   unmatched stars in the summary: D1, C3.
6. **A real-DR4 fixture** (a few hundred stars' rows on release) replaces the circular tests: A3, A8.
7. **Written 2026-11-23** (`design/dr4_checklist.md`). **A DR4 checklist run on December 2**: recompute C3 on DR4 parallaxes, refit F1–F3 and G1 on DR4, re-derive E1–E2.
8. **Built 2026-11-26.** A DR4 exchange file without the scan angle is refused (`write_exchange_file`; ψ joined from
   `commanded_scan_law`, whose convention is checked on loading): A9.
