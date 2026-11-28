# T1's model simplified: the decisions of 2026-11-26/27 and how they propagate

*Written 2026-11-27 by the template session (studies 72–78, lab notebook A55–A61) for Alexandre and the audit session.
Status: decisions 1–8 accepted, A–C proposed; work packages proposed, owners to agree.*

## 1. The decisions

**Accepted** (Alexandre's calls):

| # | Decision | Evidence |
|---|---|---|
| 1 | The nested template is a **measuring stick**, not a model of the star | A57: fits Kepler poorly, but at DR4's epochs lands on the ν_c of a truth that fits Kepler |
| 2 | **No calibration term**: ν_max = ν_c, Δν = c Δν_SR(ν_c) | A58 (study 75): both identities at Gaia's resolution; ν_max scatter 0.004 dex, a fifth of the per-star error |
| 3 | **No special Δν alias term**; studies judge Δν on the posterior, never on a Fisher error | A58: the scan law's Δν aliases are near-equal in likelihood (0.02 nats): an ambiguity the posterior holds and the prior resolves |
| 4 | **The template keeps three modes with c = 1 and s = 1 fixed**: free parameters ν_c, Γ, A (plus the noise and the LSP) | A59: no star constrains c or s; fixing both moves no ν_c (≤ 0.002 dex); confirmed on injections by study 77 before code changes land |
| 5 | **The single mode (s = 0) is rejected** as the measuring stick | A59: it biases ν_c high by 0.005–0.02 dex, one sign, so it would tilt the law |
| 6 | **The population fit integrates every stored cell exactly** | Audit B1 (741ff51, 02767fd); the rehearsal's approximation biased the law (A59: 108 nats below the truth under the exact term) |
| 7 | **NPE is production**; the grid is the fallback and an independent check | 2026-11-27 |
| 8 | **One model**: the template plus an LSP in every star | 2026-11-24 |

**Revised 2026-11-27 (A62, proposed):** decision 4 for c: **c stays free** in the per-star model (A59: free or fixed, ν_c
does not move), so that the light curves' weak information on Δν reaches the population, where the rehearsal measured
the Δν relation (a_ρ to ±0.07 from 388 stars, against ±0.03 with perfect data) pending the box test; s fixed at 1 or
integrated over; no hard bound on u (a soft, wide prior). G1 then leans to keeping the Δν relation, carried by anchors
(low ν_max on the rich 45° ridge) and the population.

**Proposed, not decided**:

- **A. The Δν relation leaves T1's population law.** T1 measures the ν_max relation (a_g, b_ν); Δν is a nuisance, tied to
  ν_max by a fixed Kepler-calibrated relation with its scatter. Evidence: no star carries information on Δν (A59: ≤ 1.5
  nats, against 1.0 to pin it to 0.1 dex); the grid's hard u-range then acts as spurious constraints. Cost: the density
  relation becomes Kepler's; the science case narrows.
- **B. A contamination component in the ν_max relation** (a broad mixture term), so that stars the LSP captured cannot
  inflate the mass population (A59: σ_M from 0.08 to 1.4 dex in the run). Designed after A59's exact refits.
- **C. An LSP-capture flag in the per-star output.** Candidate: ν_c within ~0.3 dex of the LSP's fitted frequency (9 of
  the rehearsal's 10 captured stars; none of the stored diagnostics caught them). Calibrated by study 78.

**Waiting on runs**: study 77 (`template-injection-v0`: decision 4 on real Kepler light curves and richer models; the
paper's template section, A60); study 78 (`lsp-injection-v0`: capture rate, ν_max bias, the flag; A61; T1.6L (f));
A59's exact refits (does the exact term alone recover the law?); a direct evaluation of the sharp stars' likelihood at
c = 1 (the stored cells resolve u to 0.11 dex only).

## 2. The gates

| Gate | Decides | Waits on | Who |
|---|---|---|---|
| G1 | A: drop the Δν relation | Alexandre (the evidence is in A59) | Alexandre |
| G2 | the NPE head: retrain with c = 1, s = 1, or hold c, s in its use | Alexandre (cost against December 2) | Alexandre |
| G3 | decision 4 confirmed | study 77's results | template session reports |
| G4 | C: the flag and its threshold | study 78's results | template session reports |
| G5 | B: the contamination term | A59's exact refits | template session reports |

## 3. The work packages

Owners proposed: **TS** = the template session (studies, the template's own code, the notebook); **AU** = the audit
session (the pipeline's plumbing it is already rebuilding). To agree with Alexandre.

| WP | What changes | Code | Gate | Owner | Before Dec 2? |
|---|---|---|---|---|---|
| 1 | The template with c = 1, s = 1 fixed: a constructor default or a fixed variant of `NestedTemplate` / `NestedTemplateLSP`; tests pinning both; the template's docstrings | `star_inference/signal_models`, `stars/solar_like`, `validation/misspecification` | G3 | TS | yes |
| 2 | The training prior and the NPE's stream: s and the orders fixed in the fitted model's prior (the simulator's truths stay richer) | `simulation/template_prior`, the v2 stream (T1.19) | G2, G3 | AU (with T1.19) | if retrain |
| 3 | The NPE head: retrain with c, s fixed, or hold them at inference; F5/F6's draws lose two dimensions (7-D → 5-D with the LSP) | study 62, `posterior_training`, F5/F6 | G2 | AU | the decision, yes |
| 4 | The grid as fallback in one dimension: cells over log ν_c only, the evaluator's u-axis gone, cells format v3 | `adaptive_grid`, `grid_evaluator`, `star_stage` | G3 | AU | no (fallback; the grid-only items wait anyway) |
| 5 | The population fit with one observable (log ν_max): the cells' term a 1-D integral, five parameters removed (a_ρ, b_Δν, f_Δν, s_Δν, γ_Δν), the Δν nuisance fixed; the rehearsal's task and tests | `population_inference/exponent_fit` (its y side; the audit's B4, the relation's reduced form), `tasks/rehearsal` | G1 | AU (it owns B1, B4) | yes if G1 |
| 6 | The contamination term in the ν_max relation | `exponent_fit` | G5 | AU, TS designs | yes if G5 says so |
| 7 | The LSP-capture flag in the stage's per-star row (from the stored LSP points: no new computation) | `star_stage`, the NPE's output (F5/F6) | G4 | AU, TS calibrates | yes |
| 8 | Rehearsal v1 (T1.21, study 66 v1): the simplified model end to end, DR4-like files, the LSP, the flag, the NPE route | study 66 | WP1–7 | AU | yes |
| 9 | Gold under the new template (gold-v2): gold-v1 compares the methods on the five-parameter template; production's reference needs the three-parameter one | study 70 | WP1 | TS | after |
| 10 | Documents: model book B2 (the template: three free parameters, the measuring-stick box), B6 (the law: ν_max only if G1), B7; the paper plan; the notation (audit G: the template's s and c leave the fitted model, easing two symbol clashes) | `notes/model`, `design/T1_paper_plan.md` | G1, G3 | TS for B2 and the paper plan, AU for B6/B7 and G | with each change |
| 11 | The DR4 assumptions register: the Kepler-calibrated Δν relation (if G1) is a calibration to register | `design/dr4_assumptions.md` | G1 | TS | yes if G1 |
| 12 | Validation across the sampling: the gold sample (v2) and the rehearsal (v1) stratified by number of epochs (sparse, typical, rich; the rich oversampled), S/N strata within, weighted back to T1's mix (A62) | study 70, study 66, `grid_refinement.select_stratified`, `tasks/rehearsal` | — | TS (gold), AU (rehearsal) | yes |
| 13 | The LSP's captures handled in the population: a physical prior on the mass spread (~0.1 dex, from isochrones and Kepler) and B's contamination term, tested on the rehearsal's stored likelihoods with the captured stars in (study 76: test (a) running, (b, c) next). Not a floor on ν_c: unphysical at T1's luminosity limit (211 d at log L 3.7; 335 d at 3.9) and circular in the law (A62) | `exponent_fit` (prior, mixture) | G5 | TS tests, AU builds | yes if it holds |

## 4. The order

1. **Now**: G1 and G2 (Alexandre). Study 77 and 78 submitted (queue permitting). A59's exact refits finish (laptop).
2. **When study 77 returns (G3)**: WP1 (TS), then WP4's design and WP2 (AU). A60 written.
3. **After G1**: WP5 (AU), WP11 (TS), WP10's B6 (AU).
4. **After G2**: WP3 (AU): the head retrained or held.
5. **When study 78 and the refits return (G4, G5)**: WP7 and WP6 (AU; TS calibrates and designs). A61 written.
6. **Then**: WP8, the rehearsal v1, on everything above. WP9 after December 2.

What does not change: the measuring stick's ν_c → ν_max identity (no calibration code); the exact cells' integral (B1);
the LSP in every star; the instrument and the thermometer; the DR4 path into the stage (D2).

## 5. Coordination

- Nothing in WP1–11 has been started in code. The template session commits only its own paths (`git commit -- <paths>`);
  shared files (PLAN.md) are staged hunk by hunk.
- The audit's queue (D2 → D6 → F5/F6 → B2 → B3 → E1, G) is unchanged in order; F5/F6 absorb WP3 and B4 (exponent_fit's y side) absorbs WP5 once G1, G2
  are taken (B2, the x side: the thermometer and each star's ℓ, τ, [Fe/H], is untouched by G1), and should not freeze the five-parameter template or the two-observable fit in new code meanwhile.
- Results come back as notebook chapters: A59 (the rehearsal, the shape), A60 (study 77), A61 (study 78).
