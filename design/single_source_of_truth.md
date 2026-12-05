# One source of truth per concept (PLAN T1.28)

Status: **accepted** 2026-12-05 (Alexandre: "Go, R1 first"). Decision 4 is **accepted** (whole sky); decisions 1–3 are
still **proposed**.

## Why

The coherence audit of 2026-12-04 (PLAN Done log, `0e0df26`) read the hand-offs between the pipeline's stages:
DR4 → clean light curves → instrument → per-star stage → law, and the training stream against the likelihood. Most
problems had one of three shapes:

- **A copy that drifted.** The noise σ² + j² was written by hand in nine places. The network's tokens dropped the error
  scale and the noise curve that the likelihood applies.
- **A default that disagreed.** `--prior` defaulted to `t1-v1` beside the networks' `t1-dr4`. Six tasks defaulted to no
  held-out sky. The fits' amplitude prior was not the one the prior module defines.
- **Two files combined unchecked.** The network-guided pilot was scored against a grid fitted with another instrument.
  The law read thermometer v4 while the first look read v5.

The prior was centralised before (`stars/seismic_prior.py`, model book B7.3). That pattern is applied here to the rest:

1. **One module defines the concept**, with named versions where it has versions.
2. **Every reader takes it from there**: no copies, no private defaults.
3. **Every output file records the version it used**, and readers that combine two files check that they match (as
   `attrs["prior"]` and `merge` now do).

## The concepts

| | Concept | Home | Copies today | Closes |
|---|---|---|---|---|
| R1 | The held-out sky: its regions, the folds, and the policy (left out unless unveiled) | `validation/held_out_sky.py` (new; it needs the simulator's lune geometry and the instrument's sky pixels, so it sits after both) | the regions in `tasks/rehearsal.py`; six tasks default to no hold-out; `instrument-fit` has no option | the defaults; audit B5 closed as intended (decision 4) |
| R2 | Which inputs are current: thermometer, instrument, clean list, network, prior | `studies/dr4_inputs.py` (new): `CURRENT` plus frozen named sets for runs already made, each input a run name plus a path | ~25 constants over studies 83, 84, 102, 106, 112, 115, 123–127 | A1, A2 |
| R3 | The noise model: a row's variance, the outlier shape | one module in `observations/` (the simulator and the likelihood both import it) | σ² + j² by hand in 9 places; the outlier shape 3 ways (the instrument fit's Gaussian, the stage's Cauchy, `amortized.exact`) | B1, B2 |
| R4 | The prior (finished) | `stars/seismic_prior.py` | the fits' amplitude prior (`GridPriors`); `X_RANGE` in 5 tasks; `LSPPrior()` defaults in `lsp_marginal`, `production_arms`, `gold_reference`, `likelihood_profile` | B4, B7 |
| R5 | The bad-time windows | `observations/common_dips.py` (cleaned files record the windows' version) | the quiet stars cleaned with older windows, unchecked; `study_support` re-exports what it no longer has | B3, C5 |

**Recording inputs.** Stage files record the instrument, the thermometer and the clean list beside the prior
(`attrs`). One helper refuses to score or join two files whose recorded inputs differ, naming the difference.

## Order and rules

The project's rules (CLAUDE.md) apply:

- Each concept is first **moved**, with every caller updated in the same commit and no shims or aliases; results do not
  change. It is **rewritten** in a separate commit.
- The regression tests stay green throughout.
- A step that changes results says so in its commit and in this note.

1. **R1.**
   - Move the held-out sky into `validation/held_out_sky.py` (callers in tasks, studies and tests).
   - Then the policy: the tasks that measure or fit DR4 stars leave the held-out sky out by default (`HELD_OUT`).
     Taking it in is explicit, for the unveil. Dry runs with a truth keep the truth's own `held_out`. The instrument
     fit takes the whole sky (decision 4).
2. **R2**, with the input records and the helper. It stops wrong comparisons before any result changes.
3. **R3.** First the move (one formula, every reader through it; no result changes), then the outlier shape (results
   change).
4. **R4.** First the copies removed (no result changes), then the amplitude prior (results change).
5. **R5.** Its last step is a cluster run: re-clean the quiet stars and refit the instrument. It is planned for
   Alexandre to submit.

**Split** (agreed with the other session, 2026-12-05):
- The other session does R2 for its studies (83, 84, 106, 115, 124, 125), after R1 lands.
- This session does R1, R3, R4, R5 and study 127.
- R1 is done (`e8317c3` the move, `11654c0` the policy; `tasks/short_lag.py` and study 124 after the other
  session's `5be484c`).

## Decisions

Decisions 1–3 are proposed; 4 is accepted.

1. **The outlier shape:** the likelihood's Cauchy (floor 0.1), with ε refitted under it. The likelihood is what was
   validated.
2. **The amplitude prior:** the fits use `t1-dr4`'s flat-in-log A, as the model book's B6.1 and B7.3 already say. Every
   star's integral changes a little, faint stars most.
3. **The prior in tasks:** no default; every run names its prior. Old studies name `t1-v1`.
4. **The base instrument and the held-out sky** (**accepted** 2026-12-05, Alexandre, against the proposal to leave it
   out): `instrument-fit` takes the whole sky (`TAKE_ALL`, its default; the option stays for a check). The fit
   calibrates the instrument (ε, the drift, the jitter map), not the stars, so nothing about the law leaks; the held-out
   pixels need their own calibration for the unveil; and the jitter map still carries some physics, which the whole
   sky helps to separate from the instrument. Audit B5 is therefore intended, not a fault. The giants' white-noise floor (study 124, `dr4-instrument-giants-v1`)
   keeps the held-out sky out (Alexandre, 2026-12-05: "keep it as is"): it is measured on the target giants themselves.
