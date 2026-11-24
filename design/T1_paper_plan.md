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
