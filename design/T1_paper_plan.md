# T1: the writing plan

The first paper (PLAN, "Science goal"; T1.11): the seismic scaling relations of luminous red giants from Gaia DR4's epoch
photometry. This file is the paper's outline: for each section, what it must say and where the material lives (lab
notebook chapters A…, the model book B…, studies). Points are added as the work produces them; the prose is written
after the measurement. Started 2026-11-24.

## 1. Introduction
- Solar-like oscillations continue up the giant branch into the OSARGs; the scaling relations are calibrated by *Kepler*
  and TESS only below log L ≈ 2.5 (A31, science case).
- What Gaia's sampling can see of a giant's oscillations (T1.6a, A6, A45).

## 2. Data
- DR4's epoch photometry; the reader (A33); the star list, a superset chosen on DR3 and cut on DR4's own values (A34,
  study 50); the DR3 → DR4 identities (design/dr4_checklist.md).
- The instrument's noise: error scale, jitter with its sky term, outliers, drift (A46, A27, A37; T1.16).

## 3. Methods
- **The information flow** from light curve to relation (A39: the picture this section opens with).
- **The per-star likelihood**: the nested template, Gaussian process, the LSP in every star (B2, A45, T1.13).
- **The template as a measuring stick** (A57, T1.6V; the story below in "The template's story"): a spherical cow chosen
  for what Gaia can see, its ν_c and c shown to equal ν_max and Δν at Gaia's resolution (A58: the identity, no
  calibration term; the scan law's Δν aliases left to the posterior and the prior).
- **The per-star computation** chosen by the systematic error it leaves in the population (A44, studies 54, 55, 59; the
  Pareto plot, the budget ε = 0.1).
- **Luminosities and temperatures**: the thermometer fitting T_eff and A₀ together from six bands (A34, A42), the dust
  priors by region (A43, study 57).
- **Metallicities** (T1.17; A47, A48):
  - the source: DR4's own (GSP-Spec, then GSP-Phot), validated against APOGEE and GALAH per T_eff bin, the coolest
    giants reported apart; DR3's GSP-Spec, an XP catalogue and the population's prior as the fallback ladder (A47,
    studies 60, 61);
  - the error model: each source's error inflation, its offset as a nuisance of the population fit (a shared offset
    cannot average down), its outlier fraction (A47);
  - in the thermometer: each star's measured [Fe/H] with its error propagated (three fits, the 3 × 3 covariance of
    (ℓ, τ, [Fe/H])), always under the star's own dust prior (A47, A48);
  - stars without a usable metallicity take the population's distribution (A47).
- **The population fit** (A31, A35; T1.8): the relations, their scatter, the mass model conditioned on metallicity,
  *Kepler*'s anchors.
- **Checks**: posterior predictive checks of every star (A44), the budget's end-to-end test (T1.15 e).

### The template's story (a subsection of Methods, or its own section; T1.6V)
The message: **the template is a measuring stick, not a model of the star**, and its bias is measured and under
control. The order of the argument, each step with its figure:
1. **Solar-like oscillations from first principles** (A57 §background): one mode an SHO; the asymptotic pattern under a
   Gaussian envelope; for luminous giants two to three low radial orders. Why three radial modes and a tied granulation
   are the smallest model that carries ν_max and Δν.
2. **It is a poor model of the star.** Kepler's luminous giants with the template and a richer model (N) over their
   spectra, and the residuals (bg07); the binned χ² with its null check, by model (bg08a); the template's ν_c against
   Yu et al.'s ν_max at Kepler's resolution, biased (bg08b).
3. **What Gaia sees** (A56): the band sensitivity, an octave around ν_max, below ~1 µHz (bi01); the richer model and the
   template indistinguishable above ~1 µHz, distinguishable for about half the stars below 0.5 µHz.
4. **At Gaia's resolution it recovers what it is meant to measure**: truth against recovered, the template's spectrum
   over a truth that fits Kepler (bi05, N); ν_c and Δν recovered star by star (bi06); where it fails (strong ℓ = 1 modes,
   Δν/2; the mode jumps on OGLE).
5. **The identity and its test** (A58, then T1.6V): ν_c → ν_max and c → Δν are the identity at Gaia's resolution, with
   scatters small against the per-star errors (A58, 199 stars, held out); at scale, **PP plots** of ν_max and Δν from the
   posteriors, per star and with the population prior, by ν_max and S/N; the bias against ν_max with its error; the
   scan-law alias and jump rates and the predictive checks' flags (Δν judged on the posterior, its modes counted, never on
   a Fisher error).
6. **The bias budget**: the remaining bias against the population exponents' statistical error (A44's budget); what is
   left over is carried as a systematic.

**The validation study (T1.6V), its design** (after December 2; a pilot of ~200 stars first):
- *Stars.* Every Kepler giant of T1's range (1 049 with Yu et al.'s ν_max and Δν; only ~240 of them below 1 µHz, where
  Gaia's information is), and a large OGLE LMC sample (OGLE-III's LPV catalogue, stratified in period and amplitude;
  a download to ask for) for the long periods, whose truth is self-consistent (their own fits, no seismic catalogue).
- *Truths.* The richer models' fits: N on Kepler, N+L on OGLE, and P with its ℓ = 1 visibility free (how strong ℓ = 1 is
  decides the Δν/2 rate).
- *Mocks.* Two kinds, at T1's S/N mix (each truth given a G magnitude from T1's distribution at its luminosity):
  Kepler's real light curves at DR4's epochs (real non-Gaussianity; Kepler's four years), and the truths' Gaussian-process
  draws at DR4's full epochs over several sky positions (the epoch library).
- *Inference.* The production per-star stage (T1.15's method, the LSP in) and the population prior, as on DR4.
- *Outputs.* The identity's test at scale (A58's, repeated); PP plots; bias, alias and jump rates; the figures of
  the story above.
- *Cost.* At the grid's present ~25 A100-minutes a star, ~900 A100-hours for Kepler's two mock kinds and ~800 for 2000
  OGLE stars; far less on the NPE route. Each run planned for Alexandre with its resources, as usual.
- *Success.* The ν_max and Δν PP plots within their sampling band in every ν_max bin where Gaia measures;
  the bias below the budget's share for the signal model; the alias rates known and absorbed by the prior.

## 4. Results
- The relations and their exponents; the continuation above the *Kepler* range; the metallicity term (A31).
- The LSP fraction and its dependence on L and T_eff, if the signal is clear (A45).

## 5. Discussion
- **What the metallicity does to the temperatures, and what protects them** (A48): at fixed extinction a wrong
  metallicity barely moves T_eff; through the (T_eff, A₀) degeneracy it can (some 200 K at 4500 K for [Fe/H] −1 under a
  flat extinction prior), and a dust map's prior closes that (some 20 K). So the temperatures' metallicity systematics
  are the dust priors' quality: the stars at risk are those with wide priors (the fallback region, the far plane) and the
  coolest giants, where the direct effect appears.
- **The metallicity term of the relations, and what could fake it** (A31): the mass's dependence on metallicity, a
  temperature error correlated with metallicity, a catalogue offset; bounded by the error model and the checks.
- **How reliable DR4's metallicities are for luminous cool giants** (A47's validation on DR4): the answer, per T_eff bin.
- The jitter's sky dependence and what it says about Gaia's photometry (A46).
- The method: what the population budget asks of a per-star computation at 10⁶ stars, and why a deterministic error
  cannot be bounded by averaging (A44).

## 6. Appendices (candidates)
- The population budget's derivation (A44). The LSP's integral once per star (B2). The thermometer's tests (A42).
