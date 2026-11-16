# gaia-asteroseismology

What can Gaia DR4 epoch photometry tell us about stellar oscillations? Each source gets only
~50–180 sparse epochs over 5.5 years. This repository simulates Gaia's sampling, tests how well
per-star seismic quantities (ν_max, Δν) can be recovered, and builds a hierarchical population
prior that makes the most of 10⁸–10⁹ stars.

Everything here is a **toy study**: synthetic stars, an analytic scanning law and illustrative
noise. The aim is to choose methods before DR4 arrives, not to report measurements.

## Main findings

| | |
|---|---|
| **Targets** | Luminous red giants (solar-like oscillations, periods 5–500 d) and classical pulsators. Kepler-type giants and main-sequence stars are far below Gaia's noise. |
| **The limit is sampling, not resolution** | DR4's frequency resolution matches Kepler's. Gaia's window leaks a stochastic star's own variance across the whole spectrum, and the 31.5-day revisit alias equals Δν for some ν_max values. |
| **Periodograms fail** | Sinusoid least squares finds ν_max in 45% of ecliptic stars at S/N = 4 and 44% at S/N = 16: more signal does not help. |
| **A GP with a seismic template works** | A celerite2 kernel encoding modes spaced by Δν(ν_max) plus granulation recovers ν_max for 80% (ecliptic) to 99% (coverage ridge) of stars. |
| **Priors need a calibrated likelihood** | A 0.2 dex ν_max prior lifts the template GP to 92% on the ecliptic. The same prior with the periodogram does *worse* than the prior alone (62% vs 98% at 0.1 dex). |
| **Hierarchical prior ≈ oracle** | On 3600 toy giants the learned population prior matches the true-hyperparameter prior (95% ν_max, 79% Δν to 10%) and stays robust to bad Gaia luminosities. L-BFGS converges in 74 passes, where EM needs over 1500. |
| **Compute is not the bottleneck** | 0.43 s per star for the template GP. One pass of the hierarchical model over 10⁹ stars takes about 1 h. |

The full argument, figures and assumptions are in the notes (see [Notes](#notes)).

## Layout

```
src/gaia_asteroseismology/   library code, in the order it is used (each part imports only the parts above it)
  conventions.py   units, time system (TCB days since 2010.0), PSD normalisation
  coordinates.py   ICRS / ecliptic / galactic directions
  observations/    what Gaia gives us: Source, Epochs, LightCurve, LightCurveSet, photometric systems,
                   unit conversions
  stars/           star models (MultiModeStar, SolarLikeStar with Δν(νmax), b₁(νmax))
  simulation/      Gaia scanning laws, DR3 gaps, GaiaDR4Sampler (DR4 epochs of a star), per-transit
                   noise, star populations, exact GP light-curve draws
  star_inference/  one star: frequency grids, NUFFT window function and periodograms, bandpower
                   Fisher matrix, sinusoid and GP likelihood grids over νmax (and Δν), nuisance
                   regressors, priors on νmax, grid posteriors
  population_inference/  hierarchical prior: scaling relations, model, likelihood compression, EM / PX-EM / SQUAREM, L-BFGS
  validation/      recovery criteria, parallel Monte Carlo recovery experiments
studies/           numbered study steps, named by the question they answer; each writes figures and numbers;
                   study_support.py (output paths, quoted numbers, figure style), reference_positions.py
notes/             LaTeX books (model/, lab_notebook/, common/, archive/); numbers.tex is generated
figures/           every figure used in the notes (PDF + PNG)
data/              small results; large caches are regenerated (see below)
```

## Install

```bash
git clone <repo-url> gaia-asteroseismology
cd gaia-asteroseismology
pip install -e '.[studies,jax]'
```

The `studies` extra adds what only the studies need (matplotlib, SciencePlots, emcee, corner); the
package itself never imports matplotlib. The studies write to `figures/`, `data/` and `notes/` at
the repo root, or under `$GAIA_SEISMO_ROOT` if set.

## Data files

Light curves enter as HDF5 files in the exchange format of [docs/data_format.md](docs/data_format.md)
(two flat tables plus a header). `gaia-seismo validate FILE` checks one; reading it
(`observations.hdf5_files.read_lightcurves`) validates, cleans and converts it into a
`LightCurveSet`. `python examples/build_handoff_kit.py OUT` builds the kit for an outside producer:
the spec, a standalone writer, a standalone validator and example files.

## Reproduce

Run the steps in order from the repo root:

| step | produces | time |
|---|---|---|
| `python studies/01_gaia_sampling.py` | f01–f08: sky coverage, scan geometry, epochs, windows, toy star; `data/dr4_sampling.npz` | ~30 s |
| `python studies/02_population_spectrum_forecast.py` | f09–f13: population spectrum, bandpower Fisher (one star, pooled), QML Monte Carlo | ~30 s |
| `python studies/03_single_star_methods.py` | s01–s06: Kepler-like spectra, class landscape, alias vs Δν, single-star likelihoods, systematics, cost benchmarks | ~1 min |
| `python studies/04_single_star_recovery.py` | m01–m05: ν_max / Δν recovery vs period, S/N, prior width; cache `data/seismo_mc.pkl` | ~8 min on 16 cores |
| `python studies/05_hierarchical_likelihood_grids.py` | 2D (ν_max, Δν) likelihood grids for 3600 giants; cache `data/hier_grids.pkl` | ~10 min on 16 cores |
| `python studies/06_hierarchical_inference.py` | h02–h08: hierarchical fits, convergence, posteriors, calibration, scaling | ~1 h from scratch |
| `python studies/11_drift_terms.py [--rerun]` | d01: per-star drift basis on study 07's drift doses; cache `data/drift_terms.pkl` | ~20 min on 18 cores |
| `python studies/10_blend_terms.py [--rerun]` | b01: blend columns never, for flagged stars, or for every star (M5 Q4); cache `data/blend_terms.pkl` | ~30 min on 18 cores |
| `python studies/19_training_data.py` | t01–t02: the epoch library's splits on the sky (held-out lunes), transits and rows per star, the training stars and prior; `notes/tables/encoder_sizes.tex` | ~1 min |
| `python studies/20_diffusion_choice.py` | k01–k03: the score head under each SDE and training-time sampling, on targets with exact densities shaped like our posteriors (narrow, aliased, at the prior edge, bent): sample and density errors and importance-sampling ESS against steps and width; `notes/tables/diffusion_choice.tex`; k04 and `notes/tables/diffusion_conditioning.tex`: the head told t or λ (`--quick` checks that it runs) | ~1 h |
| `python studies/21_naive_comparison.py` | w01–w03: E3's 10⁴ stars (needs its summary in `data/runs/e3-mixture-10k/summary`) regenerated and checked; the periodogram against E3: true against estimated νmax and Δν side by side, detection, recovery against S/N, calibration, sky | ~2 min |
| `python studies/22_narrow_posteriors.py` | y01: on E3's 10⁴ stars (needs its summary and study 21's cache), the width of each frequency posterior (coherent and damped limits) against period; the share of stars below the head's comfortable width and the exact tier's cost at 10⁸ stars | seconds |
| `python studies/23_adaptive_solvers.py` | o01–o02: three heads (VE, straight, cosine) on study 20's targets, solved by the fixed log-SNR grid (16–512 steps), embedded adaptive pairs, a stiffness-proportional step and the reverse SDE: integration error against a converged solution, total error and efficiency against evaluations; `notes/tables/adaptive_solvers.tex` | ~30 min |
| `python studies/24_scaling_run.py --time` | the scaling run (lab notebook A24): seconds per training step on this CPU for three configurations; the run itself is on the cluster (`gaia-seismo-jobs plan studies/24_scaling_smoke.py`, then `studies/24_scaling_run.py`); `figures` on its fetched summary: x01–x02, `notes/tables/scaling_run.tex` | ~1 min |
| `python studies/25_training_stream.py` | the training stream (lab notebook A26): the prior table `notes/tables/stream_prior.tex`, r01 (six training light curves), r02 (Gaia's sampling as a training distribution: transits against latitude, rows per star, drawn as the sky gives it or flattened in log transits) | ~1 min |
| `gaia-seismo-jobs plan studies/26_prior_ablation.py` | the model or the prior (lab notebook A20): E3's stored likelihoods reweighted under the population prior, a broad prior and a 0.3 dex prior, on the cluster; `figures` on its fetched summary: z01 (at a glance: estimated against true νmax for the periodogram, GP + broad prior and GP + correct prior, and their PP plot), z02 (right and bias against S/N, PP plots), `notes/tables/prior_ablation.tex` | cluster, ~minutes a task |
| `gaia-seismo-jobs plan studies/e4_loader_smoke.py` | E4's smoke run (lab notebook A26): the real posterior model 3000 steps on one A100 with 2, 4 and 8 loader workers; `figures` prints the waiting share and stars a second, and the smallest worker count that keeps the GPU busy | cluster, < 1 h a task |
| `gaia-seismo-jobs plan studies/27_second_order_ablation.py` | the second-order term ablated (lab notebook A24): the chosen head under five (α, η) and two seeds, the density by Heun 32 and RK4 128, on the cluster; `figures` on its fetched summary: u01–u02, `notes/tables/second_order_ablation.tex` | cluster, < 2 h a task |
| `python studies/09_noise_model.py [--rerun]` | n01: error-scale and outlier doses of study 07 with the M5 noise model; cache `data/noise_model.pkl` | ~1 h on 18 cores |
| `python studies/08_likelihood_cost.py` | l01: cost of one likelihood evaluation and of the two-stage evaluation per star | ~5 s |
| `python studies/07_misspecification.py [--rerun]` | q01–q09: misspecification and systematics (11 sets, 20 dose levels); cache `data/misspecification.pkl` | ~17 min on 18 cores |

Steps 04 and 05 use all cores by default. Set `GAIA_SEISMO_PROCS` to change that.

Each script also merges its quoted numbers into `data/numbers.json` and regenerates
`notes/numbers.tex`, so the notes always cite the current results.

### Caches

`data/seismo_mc.pkl` (~270 MB), `data/hier_grids.pkl` (~590 MB) and `data/hier_cache.pkl` are
git-ignored. Step 04 reuses `seismo_mc.pkl` and step 06 reuses `hier_cache.pkl` when present
(delete them to recompute). Step 05 always rebuilds `hier_grids.pkl` from `seismo_mc.pkl`.

## Notes

Two LaTeX books, sharing a preamble and drawings in `notes/common/`:

1. **The model and the code** (`notes/model/model.tex`): how the model works now, following the code from the
   data upwards: overview and conventions, data and Gaia's sampling, signals, noise and systematics, the
   likelihood, the evidence, the population, the pipeline and its cost. Each chapter ends with the modules
   that implement it and a review of them.
2. **The lab notebook** (`notes/lab_notebook/lab_notebook.tex`): how we got here, one chapter per study
   (01–17): why at the time, what we did, results, discussion, consequences; a chapter of open questions and
   options; an appendix of every decision and where it came from.

Build with `latexmk -pdf model.tex` in `notes/model/` and `latexmk -pdf lab_notebook.tex` in
`notes/lab_notebook/` (each reads the other's `.aux` for cross-references, so build both twice after large
changes). `notes/science_case.tex` stands alone. The old topic notes (`main`, `seismology`, `hierarchical`,
`misspecification`, `likelihood`, `evidence`, `compression`) are kept, buildable, in `notes/archive/`.

## Caveats

- The analytic nominal scanning law reproduces Gaia's statistics but not the real mission phases.
  To use the ESA commanded scan law, put `full_operational_mission.pkl` in
  `$GAIAUNLIMITED_DATADIR` (see `simulation/commanded_scanning_law.py`).
- DR4 gap lists are not public yet, so the DR3 photometry gaps plus 20% random transit loss stand
  in for them.
- The toy giants have radial modes only, and the template GP shares their structure, which
  flatters it. The per-transit noise model σ(G) is illustrative.
