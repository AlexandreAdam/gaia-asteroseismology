# Binarity, long secondary periods and missing modes (study 129, proposed)

Status: **proposed** 2026-12-05 (Alexandre: "plan the study for binarity, this will involve fetching RVs"). Nothing is
built or run. Related: the DR4 book's dusty star and eclipses (studies 125, 126), the LSP nuisance and its capture flag
(T1.13, A61), the NPE and grid stages (study 83), the Kepler/TESS calibration (study 127), DR4's binary tables already
read for the eclipse candidates (study 120).

## Why

Some red giants in close binaries show weak or no stochastic oscillations. Kepler's eclipsing giants with the shortest
orbits are the clearest cases (Gaulme and collaborators; from memory, to check). The usual reading is that tides spin
the giant up and the activity that follows damps the modes. HD 181068 is the extreme case: a giant with no stochastic
modes, only tidally driven ones at harmonics of its 45.5 d orbit (Fuller et al. 2013; Southworth's review). Long
secondary periods may be binaries too: a low-mass companion in a dusty cloud that dims the giant once an orbit
(Soszyński and collaborators, 2021). Ellipsoidal variables are binaries whose giant is stretched by tides.

What this means for us:

1. **Selection.** The pilots are picked on measured S/N, which follows the mode amplitude. If binaries have weaker
   modes, they are under-represented exactly where we select. If binarity tracks luminosity or mass, the law inherits
   the bias.
2. **The likelihood.** A strong LSP with dim modes leaves ν_max to the prior. The capture flag (A61) tests whether the
   LSP swallows the modes, not whether they are missing.
3. **The science.** At fixed luminosity and temperature, a population whose amplitudes fall well below the rest is a
   measurement: the share of giants with suppressed modes, against orbital period and against how full the giant's
   Roche lobe is.
4. **The dusty star** (Gaia DR4 2032512600523519104): one-sided aperiodic dimming over years is what a companion in a
   dusty cloud would look like. Its DR4 radial velocities may say.

## The questions

- **Q1.** At fixed (L, T_eff, [M/H], G), do T1 giants with binary evidence have weaker modes than those without? Does
  the deficit grow with R/a, the giant's radius over the orbit's size (tides), or with a shorter period?
- **Q2.** Do strong LSPs mark binaries: more binary evidence than at weak LSP, and an RV period equal to the LSP's
  photometric period (a dusty companion) or twice the photometric period (ellipsoidal)?
- **Q3.** Do strong-LSP giants have weaker modes beyond what the LSP's own variance explains, once binarity is known?

## What DR4 gives (read on rusty's mirror with `mirror-match`, as studies 111 and 120 did)

| Table | Columns that matter | What it says |
|---|---|---|
| `GaiaSource` | `radial_velocity`, `radial_velocity_error`, `rv_nb_transits`, `rv_renormalised_gof`, `rv_expected_sig_to_noise`, `rv_assumed_sb2`, `rv_single_outlier_probability`, `vbroad`, `ruwe`, `grvs_mag` | the mean velocity and its scatter: RV excess over the expected error marks a binary (or the giant's own jitter) |
| `All-source/AllSourceFlags` | `non_single_star`, `has_epoch_rv`, `phot_variable_best_class` | which stars have an orbit or epoch RVs |
| `Non-single_stars/NssTwoBodyOrbit` | `solution_type`, `period`, `eccentricity`, `semi_amplitude_primary`, `mass_function`, `inclination`, `t_periastron`, `significance` | orbits: SB1, SB2, astrometric, eclipsing, combined |
| `Non-single_stars/NssMultiplicity`, `NssAccelerationAstro`, `NssNonLinearSpectro` | — | multiple solutions, accelerations, RV trends |
| `Variability/VariLongPeriodVariable`, `VariEclipsingBinary`, `VariSummary` | LPV periods; EB and ellipsoidal models; the `in_vari_*` flags | DR4's own LSP and ellipsoidal classification, a check on ours |
| **the epoch RVs**: `Spectroscopy/RvsEpochParametersSingle` (and `…Double` for SB2s), with `Spectroscopy/RvsTransitDescription` | per transit: time, RV, error (columns to confirm by the footer survey) | the RV time series: our own periodogram against the LSP and the orbit |
| `Variability/VariRadVelStatistics` | RV variability statistics per source | an RV-variability label for every star with RVs, ready-made |
| `Spectroscopy/RvsTwoBodyOrbit`, `All-source/AllSourceRvs`, `GaiaSourceWithRv` | — | RVS-only orbits; the RV summary for every source with one |

Study 120's 36 eclipse candidates all had `has_epoch_rv`. Most T1 giants (G 8–13, red, so G_RVS ≲ 12) should have
them.

**What the RVs can detect.** K₁ = 28.4 m/s (m₂ sin i / M_J)(P / yr)^(−1/3)(M_tot / M☉)^(−2/3): a 0.5 M☉ companion
around a 1.5 M☉ giant at 100 d gives K₁ ≈ 14 km/s; at 1000 d, ≈ 7 km/s. Gaia's per-transit precision for such giants
is a few km/s. The giants' own RV jitter grows with luminosity: about 1 km/s from oscillations and granulation for the
most luminous, and a few km/s in LSP stars (to be measured in our sample, not assumed). So the RV label is clean for
K₁ ≳ 5 km/s, and the jitter has to be modelled in the RV analysis, not taken as binarity.

## Our side

- **The mode amplitude:** each star's stage stores every cell's amplitude estimate and error at its best node
  (`a_hat`, `a_sd`). The posterior of A is their mixture by cell mass. The NPE stage's draws need the same (check;
  add if missing).
- **The LSP:** the stage's (σ_L, ν_L, Q_L) posterior, and the capture flag.
- **R/a:** R from the thermometer's L and T_eff; a from the orbit's period and K₁ (or the astrometric a), with M₁ from
  the scaling relations or a prior.
- **Expected amplitude:** no outside scaling relation. Each binary is compared with controls of the same L, T_eff,
  [M/H] and G: a matched comparison, robust to the amplitude law's calibration in Gaia's band.

## The sample, and why it cannot be S/N-selected

A sample picked on measured S/N would drop exactly the stars with missing modes. So the stage runs on stars chosen by
their binary label, not their S/N:

- **Binaries:** every T1 giant outside the held-out sky with a DR4 orbit (all of them), plus those with a strong RV
  excess or an astrometric acceleration (a random share if too many).
- **Strong LSPs:** stars with DR4 LPV periods in the LSP range, or our pilots' strongest σ_L.
- **Controls:** for each, 1–2 stars matched in (L, T_eff, [M/H], G, epoch count) with no binary evidence (RV excess
  below threshold, `non_single_star = 0`, RUWE < 1.4).
- **The held-out sky is left out** throughout: this study measures and fits stars.

## Steps

| | Step | Where | Notes |
|---|---|---|---|
| 1 | **Labels for all of T1** (**built** 2026-12-05, study 129, `studies/129_binarity_labels.py`): `t1-ids` writes thermometer v5's T1 stars outside the held-out sky; `mirror-match` reads `AllSourceRvs`, `AllSourceFlags` and `GaiaSourceWithRv` for 34 columns (the robust RV scatter against its expected size, RV against scan angle, RUWE, the image fit's diagnostics), and every column of the small tables (DR4's orbits, masses, accelerations, RVS-only orbits, the LPV table with its photometric and RV periods, RV variability statistics, eclipsing-binary models); a `named` stage adds the epoch RVs of the two scan-angle dimming stars. A check run (`dr4-binarity-labels-check`: one task a stage, two cells each, `--max-cells 2`; worst 6.25 CPU-hours) measures the cost before the full run (placeholder 84 tasks, 162 CPU-hours) is sized | rusty, genx | GaiaSource is read column by column; the orbit tables are small |
| 2 | **Choose the sample** (binaries, strong LSPs, controls) from step 1 and the thermometer; the dusty star added | local | a few thousand stars of each kind; the numbers set by step 1's counts |
| 3 | **Epoch RVs** for the sample, from `Spectroscopy/RvsEpochParametersSingle` and `…Double` (`mirror-match`, every column) | rusty, genx | columns from the footer survey |
| 4 | **The stage on the sample:** `pilot-select --source-ids` as study 127, then the NPE stage (dr4-npe-pilot-v1's head and instrument), the grid on a share as a check | rusty, GPU for NPE | cost from the NPE pilot's per-star time |
| 5 | **RV analysis**, local: per star, a periodogram and a one-orbit fit with a jitter term; the orbit's period against our LSP period and DR4's | local | |
| 6 | **Q1–Q3:** the amplitude ratio to matched controls against binary class, R/a and period; LSP–RV period ratios; the DR4 book's chapter | local | |
| 7 | **Calibration**: Kepler giants with known binary status and measured amplitudes, from the literature (eclipsing and spectroscopic binary lists), through the same stage | local or GPU | only if Q1 finds a deficit |

## First labels (2026-12-06, `dr4-binarity-labels-v0`'s `rv-merge`; the orbit tables rerunning)

- **714 038 T1 stars** outside the held-out sky; 509 084 have an RV scatter from ≥ 5 transits with single-transit
  velocities (method 1; 201 612 have only the co-added spectrum's, method 2, not used). On those, the robust RV scatter
  over its mean error has a median of 1.04; 15.0 % exceed 2 and 10.7 % exceed 3; 17.5 % have χ² p < 10⁻⁶. (First
  read on all methods: 1.07, 13.4 %, 9.2 %, 15.5 %.)
- **DR4's `non_single_star` is set for 96 731 (13.5 %).** The orbit tables will say how many of those are orbits and
  of which kind.
- **Blends are rare in T1 but common among the dimming flag's clear stars.** RUWE > 1.4: 2.2 % of T1 against 27.7 % of
  the 188 clear stars; two image peaks in > 10 % of transits: 0.9 % against 23.9 %; either, 37 %. RV scatter over 3 × its
  errors (method 1): 20.6 % of the clear stars against 10.7 % of T1. So over a third of the dimming flag's clear stars look like close
  doubles in Gaia's images, as the two scan-angle dimming stars turned out to be: the dimming flag needs a blend guard before
  any of its stars is read as obscured or eclipsed.

## The quality flags (built 2026-12-06)

`stars.quality_flags`, task `quality-flags`, run `dr4-quality-flags-v1` (study 129, `STUDY129_RUN=flags`), registered
as `dr4_inputs.QUALITY["t1-v1"]` (v0 ran before the orbit merge existed and lacks the resolved-pair bit; the task now
refuses a missing merge). The bits are no colour (the RVS/XP fit used neither XP nor Gaia's colours),
σ(A₀) > 1 mag, RUWE > 1.4, two image peaks in > 10 % of transits, and a DR4 resolved pair. The catalogue leaves out the
first two (26 stars of 714 038; the 11 without colour among them). The law (study 84, `population-fit --quality`, and
the predictive check) leaves out the first four (resolved pairs only if their photometry is affected, to check): 18 931 stars (2.7 %) before the resolved pairs, which wait for v0's orbit
merge. The dimming flag's summary (`dip-flags-summary --quality`) keeps each star's flags and counts the unflagged. The
flags cover T1 outside the held-out sky; the held-out stars need theirs before the unveil.

## RVs from the co-added spectrum (2026-12-06)

Alexandre: depending on S/N, DR4 measures the velocity per transit or on the co-added spectra, and the latter (DR4's
`rv_single_method_used = 2`) cannot be relied on. For such a star the RV scatter, its χ² and amplitude say nothing about
binarity. v0's `rv` stage did not read the column (only the two named stars have every column: the dusty star is method
2, its twin method 1). `dr4-rv-method-v0` reads it for T1; the quality flags' bit `rv_method_2` (`RV_EXCLUDE`) then
leaves those stars out of every RV-based label: the RV-excess share above (`bnl` numbers, to recompute on method 1), the
step-2 sample's RV criteria and the epoch-RV fetch. DR4's orbit solutions stand on their own fits and are kept.

## The orbit tables (2026-12-06, v0's `orbits-merge`)

For T1 outside the held-out sky (714 038 stars): 65 917 orbit solutions on 60 154 stars (8.4 %); 53 694 mass rows on
53 333 stars; 13 846 astrometric accelerations; 14 856 non-linear RV trends; resolved pairs: 85 615 stars with one, 40 434 with two or more; 22 561 RVS-only orbits; 142 093 LPVs in
DR4's LPV table (20 %); 390 743 stars with RV-variability statistics; 72 eclipsing-binary models.

- **The masses are mostly not dynamical.** In the check's sample, `m1` (the giant) comes from isochrones fitted to its
  luminosity (`m1_ref` IsocLum…, or FLAME), and every `combination_method` ends in `_M1`: DR4 assumes M1 and derives
  m2 from the mass function (and the inclination where the orbit is astrometric). Such an M1 is not independent of our
  (L, T_eff), and is weak for giants. Dynamical masses of the giant need both components: SB2 orbits, eclipsing SB2s,
  astrometric + SB2. **Over the whole table (fetched 2026-12-06) there are none:** the 65 917 solutions are
  AstroSpectroSB1 27 475, Orbital 19 724, SB1 12 329, OrbitalPoorlyConstrained 5 414, OrbitalAlternative 403,
  SB1ScanAngleK1 344 (+16 K12), Pulsation 187 (+2), EclipsingBinary 18, EclipsingSpectroSB1 5; no SB2 solution for any T1
  star (a giant outshines its companion). Every mass row assumes M1 (ASTROSPECTROSB1_M1 24 433, ORBITAL_M1 15 224, SB1_M1
  7 803, ORBITAL_SB1_M1 3 970, ORBITAL_LIA_M1 2 256, eclipsing 7), with M1 from isochrones in luminosity (IsocLum…, 45 617)
  or FLAME (7 716). Periods: median 980 d (quartiles 467–1 660 d). So DR4 gives no dynamical giant masses; the reverse is
  open: **our seismic M1 with DR4's mass functions (and inclinations, for the 27 475 astrometric + SB1 orbits) gives the
  companions' masses** for tens of thousands of binaries, and R/a for Q1. DR4's 189 "Pulsation" solutions (RV variation
  DR4 itself reads as pulsation) are LSP candidates for Q2.
- **Resolved pairs:** `NssMultiplicity` lists 126 049 T1 stars (18 %). Too many to all be blends: the flag records them
  but the law does not leave them out (`stars.quality_flags`). A neighbour leaves the law only if it changes the
  photometry: its separation against 2MASS's ~2" and its magnitude difference (a small `mirror-match` of the
  `related_sources`' positions and G, to plan).

## What it could change

- A real deficit makes binarity part of the population model: a component with suppressed amplitude, or a selection
  term that knows the binary share (T1.13, the contamination component).
- If LSPs are mostly binaries, the LSP prior's period range and its link to luminosity come from orbits, and DR4's
  orbits can test our LSP fits star by star.
- The dusty star's nature, either way.

## Risks and open questions

- **"Suppressed" against "not detected."** At S/N of a few they look the same. Q1 needs the brighter stars, where the
  controls' modes are clearly detected, and injections with dimmed modes to check that the stage separates a small
  amplitude from a poorly measured one.
- **The giants' RV jitter** is a function of luminosity and of the LSP itself (LSPs vary in RV). It must be fitted
  across the sample before any star is called a binary from RV scatter alone.
- **DR4's orbit selection** is not uniform in period or amplitude. Orbits are a label, not a census; the RV-excess
  label covers what the orbit pipeline missed.
- **The epoch RV tables' columns:** the mirror's listing (Alexandre, 2026-12-05) names them; their columns come from a
  footer-only survey (`data/dr4_mirror/mirror_survey.py` with a table list) before step 1 is built.
- **Literature numbers** in "Why" are from memory and are checked before anything is written in the book.
