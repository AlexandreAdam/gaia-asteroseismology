# The blend prior, v2: one that works for the quiet stars (draft, proposed 2026-12-03)

Status: **proposed** (Claude, at Alexandre's request; not decided). Replaces, if accepted, the physical prior of
`simulation/blend_prior.py` (the model book's B3, "A physical prior for the blend") and the fixed scale of
`object_nuisance.blend_prior_scale` that the bright pilot runs with.

## 1. Why revisit it

Every star's likelihood carries scan-angle columns, cos/sin 2kψ for k = 1…3, per field of view and band, with Gaussian
weights of scale τ (B3, Eq. blendcols). How large τ may be is the prior's job. Two versions exist today:

- **fixed** (the bright pilot): τ = max(0.03, 0.3 A_IPD), broad, one scale for every star;
- **physical** (built, not used on DR4): a scale mixture over nodes τ_m ∈ {0, 10⁻⁴…10⁻³, 10⁻³…10⁻², ≥ 10⁻²} with weights
  from two populations: bound companions (a giant's lighter main-sequence partner, f_b = 0.45, a ~ 50 AU log-normal)
  and chance alignments (sources brighter than G − 2.5 log q within 0.25–1.2″, from a star-count model in |sin b|
  only, no bulge). Across T1 it puts harmonics above 1 ppt in 0.1–1.4 % of giants.

**What the quiet stars say** (study 109, 48 580 DR4 quiet stars, their own epochs, G only, 5-σ outliers out; the DR4
runbook's "The double count, tested"):

| | sparse sky | middle | dense |
|---|---|---|---|
| stars preferring the columns (log BF > 3), G 7.5–10.5 | 4.3 % | 4.1 % | 4.2 % |
| … G 10.5–11.6 | 6.5 % | 4.8 % | 6.7 % |
| … G 11.6–13.5 | 12.3 % | 8.7 % | 10.5 % |

and the fitted scale mixtures put 64–85 % on τ = 0, 8–28 % on 0.3 ppt, 5–7 % on 1 ppt, under 2 % above 3 ppt. So:

1. **Scan-angle signal is common, ~5–7 % of stars at τ ≈ 1 ppt, 5–10× the physical prior's rate, and it does not
   grow with crowding.** It is not (only) blends. An instrumental term with ψ, of a few tenths of a ppt to ~1 ppt, is
   the likely bulk: the image calibration's residual dependence on the scan direction (the PSF/LSF's asymmetry, the
   chromaticity, the across-scan position in the window).
2. **It grows towards faint stars** (4 % at G < 10.5, 9–12 % at G > 11.6): as an instrumental residual relative to a
   fainter star's flux would.
3. **The physical prior's scale is too strict at the bottom and unchecked at the top**: no node between 0 and 10⁻⁴
   matters, the 3×10⁻⁴–10⁻³ range carries a fifth of the quiet stars, and the ≥ 10⁻² tail (the false-peak makers) is
   rare in both.

A prior that is wrong in the common case costs the giants twice: a floor set too low reads the instrument's ψ term as
signal at the scanning-law frequencies (B3: false peaks at f_prec ± n/yr); a floor set too broad (the fixed 3 %) pays an
Occam factor on every star and absorbs real signal there.

## 2. The proposal: three components, one mixture

For each star, the harmonics' scale τ is drawn from

    p(τ) = Σ_m w_m(star) δ(τ − τ_m),      τ_m on a fixed grid (the stage's nodes, extended below 10⁻³),

with w(star) the convolution, in quadrature, of three independent sources: τ² = τ_inst² + τ_align² + τ_bound².

**(a) The instrument's ψ floor, τ_inst** — new. A scale mixture over the grid, fitted on the quiet stars, by G (and, if
the data ask, colour and field of view), the same for every star at that G. Not a function of the sky (study 109: no
density dependence). This is what the quiet stars measure directly.

**(b) Chance alignments, τ_align** — the existing population, with **DR4's own source density** in place of the
|sin b| model: for each star the count of DR4 sources within ρ ∈ [0.25″, 1.2″] and brighter than G − 2.5 log q, from
DR4's `Source_environment` tables (on the mirror; to read) or, as a fallback, all-source counts per level-8 HEALPix
pixel (~0.05 deg²) by magnitude, read on the cluster. The bulge and the crowded fields come in by data, not by model.

**(c) Bound companions, τ_bound** — the existing population, unchanged for giants; for the quiet dwarfs (to calibrate)
the same physics with the dwarf as primary (companions of comparable brightness are then common, q up to ~1).

**(d) Per-star evidence: Gaia's image diagnostics** — `ipd_gof_harmonic_amplitude` (already in our extraction, every
star) and `ipd_frac_multi_peak`. Today they set a floor (τ ≥ 0.3 A_IPD); instead, a likelihood p(A_IPD | τ_align,
τ_bound) calibrated on the quiet stars, so that a star whose images show a companion gets the companion's share of the
mixture, and a clean image lowers it. RUWE < 1.4 for every T1 star already removes the strongest pairs.

## 3. Calibrating it on the quiet stars

Study 109 stores each quiet star's log evidence on a (j, τ) grid. With the grid's nodes as the mixture's, the prior's
hyperparameters θ (the instrumental weights per G bin; the alignment density's scale and slope; the companion fraction;
the IPD likelihood's two or three parameters) are fitted by maximising

    Σ_k log Σ_m w_m(star k; θ) L_k(ĵ_k, τ_m),

the quiet stars' marginal likelihood under the prior (a hierarchical fit over ~3 × 10⁵ stars, each needing only its
evidence vector: minutes on the laptop). Held-out check: fit on 90 % of the quiet stars, compare the predicted share
preferring the columns, by G × density × A_IPD, on the other 10 %. Before the fit:

1. extend study 109 to every quiet star (300 clean files on ceph, ~3.5 h on the laptop, or a genx run), and to the
   finer τ grid (0, 10⁻⁴, 3×10⁻⁴, 10⁻³, 3×10⁻³, 10⁻², 3×10⁻²);
2. add the quiet stars' `ipd_gof_harmonic_amplitude`, `ipd_frac_multi_peak`, RUWE and G (the campaign's
   `quiet_sources.npz`, to fetch, ~a few MB of those columns);
3. read DR4's `Source_environment` columns (one `mirror-check`-like listing, then `mirror-match` on the quiet stars and
   the pilot's giants);
4. mask the common-dimming windows (done: `observations.common_dimming`), so that the instrument's time events do not read as
   ψ signal.

## 4. Using it on the giants

The stage already supports a per-star scale mixture (`--blend-prior physical`: `star_stage.blend_mixture`,
`StarData.blend`) and stores each node's log L (`blend_delta`), so that a new prior is a **reweighting**,
log L' = log L + log Σ_m w'_m e^{δ_m} (`star_stage.blend_reweighted`), not a rerun — for runs made with the mixture's
nodes. The bright pilot ran with the fixed prior (one scale, no nodes): its posteriors cannot be reweighted; the first
run with v2's nodes is the next per-star stage. The giant's instrumental floor is the quiet stars' at its G; its
alignment and companion parts are its own.

## 5. Tests and what would refute it

- On simulated stars (the rehearsal's survey): a star with a planted ψ signal at τ_inst recovers ν_max without false
  peaks under v2, and loses less to the Occam factor than under the fixed 3 %.
- On the quiet stars: the held-out check above; the instrumental weights must not depend on density (if they do, the
  "instrument" is crowding after all, and goes to (b)).
- On the pilot (after a run with nodes): the share of giants preferring the columns at their G matches the quiet stars'
  at the same G; false-peak rates at f_prec ± n/yr fall.
- If the ψ signal of the quiet stars turns out to track the field of view or the across-scan position (both in DR4's
  epoch table), (a) becomes a column model of its own rather than a prior scale: a better outcome, to test first on
  the quiet stars' residuals.

## 6. Open

- Harmonics above 2k = 6 and several neighbours (the crowding excess study 109 left in the white jitter).
- Whether the instrumental ψ term is shared between stars at a given time (a common mode, like the common dimming): then it is the
  instrument model's, fitted once on all quiet stars, and leaves the per-star prior.
- The prior's register row (F5's companions and star counts are provisional): to update with what is fitted.

## 7. Cost and order

Laptop: study 109 extended (~3.5 h, or a 20-task genx run), the hierarchical fit (minutes), the tests (an hour).
Cluster: one `mirror-match` of the quiet stars and the pilot in `Source_environment` (minutes). Code: `blend_prior.py`
grows the instrumental component and the data-driven density; `object_nuisance` and the stage need no change (the
mixture path exists). The model book's B3 changes when it is accepted.
