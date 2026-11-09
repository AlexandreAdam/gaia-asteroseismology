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
notes/             LaTeX research notes (+ built PDFs); numbers.tex is generated
figures/           every figure used in the notes (PDF + PNG)
data/              small results; large caches are regenerated (see below)
```

## Install

```bash
git clone <repo-url> gaia-asteroseismology
cd gaia-asteroseismology
pip install -e '.[studies]'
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

Build with `latexmk -pdf <name>.tex` inside `notes/`. Built PDFs are committed.

1. **`main.tex`**: *Power-spectrum inference with Gaia DR4 sampling.* Covers the scanning law,
   where and how often stars are observed, the spectral window, and a Fisher forecast for a
   population spectrum (steps 01–02).
2. **`seismology.tex`**: *Asteroseismology of individual stars with Gaia DR4.* Covers targets,
   aliasing vs Δν, periodogram vs GP likelihoods, priors, Δν, systematics and cost (steps 03–04).
3. **`hierarchical.tex`**: *Hierarchical seismic prior.* Covers the scaling-relation population
   model with outliers and anchors, the closed-form marginal likelihood, EM vs L-BFGS, and scaling
   to 10⁹ stars (steps 05–06).
4. **`misspecification.tex`**: *Misspecification and systematics.* What breaks single-star
   seismology when the data are richer than the model: error scale, outliers, blends (scan-angle
   signals), shared drift, other classes, and their interaction with priors; a living document
   (step 07).
5. **`likelihood.tex`**: *The single-star likelihood.* A living note that grows with M5: the
   mathematical structure of the likelihood (linear nuisance terms marginalised by Woodbury, the
   exact reduction of three bands to one Gaussian process, noise, classes) and the physical
   motivation of each choice; cost per star (step 08).

## Caveats

- The analytic nominal scanning law reproduces Gaia's statistics but not the real mission phases.
  To use the ESA commanded scan law, put `full_operational_mission.pkl` in
  `$GAIAUNLIMITED_DATADIR` (see `simulation/commanded_scanning_law.py`).
- DR4 gap lists are not public yet, so the DR3 photometry gaps plus 20% random transit loss stand
  in for them.
- The toy giants have radial modes only, and the template GP shares their structure, which
  flatters it. The per-transit noise model σ(G) is illustrative.
