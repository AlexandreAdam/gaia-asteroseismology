# M6 Documentation: two tracks, linear

Names (2026-11-11, your choice): Track A is the **lab notebook** (`notes/lab_notebook/`), Track B **the model and the code** (`notes/model/`); the old notes are in `notes/archive/`, the shared preamble and TikZ drawings in `notes/common/`.

Status: **accepted 2026-11-11**, with one change (your call): the present notes are kept in `notes/archive/`, not deleted. Q1–Q3 take the proposed answers.

## Problem
The notes grew by topic as the work went (`main`, `seismology`, `hierarchical`, `misspecification`,
`likelihood`, `evidence`, `compression`, `science_case`, plus small TikZ files): about 5,800 lines. Each
mixes three things: *what the model is* (explanation), *how we got there* (studies, decisions, dead
ends), and *what is open*. A topic note is hard to read front to back, and the same subject is spread
over several notes (the one-mode class is in `evidence`, `likelihood`, `compression` and
`misspecification`; the cost in four places). The design docs (`design/M*.md`) hold the decisions, but
not the reasoning or the evidence behind them.

## Decision (proposed)
Two documents, each read front to back, each with its own purpose. Nothing is deleted: every section of
the present notes gets a home in one of them (the mapping below), and the old files move to
`notes/archive/` when the mapping is complete.

### Track A, the lab notebook: how we got here
One chapter per study (or a few related studies), in the order we did them. Each chapter:
1. **Why, at the time**: what we believed, the question, what decision waited on it.
2. **What we did**: the experiment, briefly (the study script is the full method).
3. **Results**: figures and numbers (from `numbers.tex`, so they stay in sync with the studies).
4. **Discussion**: what the results mean, what surprised us, what went wrong in the study itself.
5. **Consequences**: the decisions taken (design D#, DP#, PLAN changes), each with its date.

Design choices live here, attached to the study that led to them. An appendix lists every decision
(D1–D12 of each milestone, DP1–DP16) with the chapter that motivated it. This is the document for
writing the paper and for coming back in six months.

### Track B, the model and the code: how it works now
Hierarchical, roughly following the code from the data upwards; explanation only, the current state, no
history (a sentence and a pointer to Track A where a choice needs its reason). Each chapter ends with
**In the code**: the modules, what each holds, and how they connect.

| ch. | title | what it explains | code |
|---|---|---|---|
| B0 | Overview | the problem, the graphical model end to end, notation, units, time | `conventions`, `coordinates` |
| B1 | Data | Gaia's sampling (scan law, transits, coverage, the spectral window); light curves, sources, units and photometric systems; the file contract and its validation | `observations/`, `simulation/*scanning_law`, `data_gaps`, `star_inference/window_function` |
| B2 | Signals | stars as sums of damped oscillators; the space of models (ν, Γ, σ) with its edges; the solar-like template and scaling relations; the classes and what is left out | `stars/`, `simulation/waveforms`, `star_inference/signal_models` |
| B3 | Noise and systematics | the instrument level (error scale, jitter, outliers, drift, bad epochs) and the object level (band and FoV offsets, blends); how the simulator draws them | `simulation/photometric_noise`, `systematics`, `outliers`, `star_inference/instrument_model`, `noise_models`, `object_nuisance` |
| B4 | The likelihood | the Gaussian process likelihood; nuisance columns by Woodbury; three bands reduced to one; the outlier EM; JAX on CPU and GPU | `star_inference/marginal_likelihood`, `multiband`, `noise_models`, `signal_models` |
| BB | The evidence | what an evidence is and why per class; priors (the generator, Jeffreys, physical); integrals (grids, Laplace, importance sampling, the control variate); `LikelihoodGrid` | `star_inference/class_priors`, `class_evidence`, `likelihood_grid`, `population_inference/evidence_priors` |
| B5 | The population | the hierarchical model and its EM; class fractions and the volume effect; compressing each star's likelihood for the population; selection (later) | `population_inference/` |
| BC | The pipeline and its cost | the per-star step, the output files, the run; what each piece costs; CPU and GPU | `star_inference/evidence_pipeline`, `pipeline_files` |

The science case (`science_case.tex`) stays a separate, standalone document: it argues for a goal rather
than explaining code or history.

### Format
- Each track is one LaTeX book (`notes/model/model.tex`, `notes/lab_notebook/lab_notebook.tex`), one file per
  chapter (`\include`), one PDF with a table of contents and cross-references across chapters.
- One shared preamble and set of macros (`notes/common/`): the notes now redefine `\numax`, `\Z`, colours
  and boxes each in their own way. Figures stay in `figures/`, numbers in `numbers.tex`.
- The present notes build until their content has moved; then they move to `notes/archive/` (kept, still
  buildable), in the same commit as their last section's move.

### How the content moves
**Move first, edit second** (as with code): a section is first copied into its new chapter verbatim (its
equations, figures and numbers kept), with the copy recorded in the mapping; editing for the track's
purpose (cutting history out of Track B, adding the "why at the time" to Track A) is a separate commit.
Nothing is paraphrased away on the way.

### Mapping of the present notes (draft)
| present note, sections | Track A (lab notebook) | Track B (the model and the code) |
|---|---|---|
| `main` §2–4 scan law, coverage, window | A1 study 01 (results) | B1 (sampling, window) |
| `main` §5 toy population, §6 bandpower forecast | A2 study 02 | B2 (toy oscillators, briefly) |
| `main` §1, §7–8 roadmap, conclusions, assumptions | A0 introduction; A2 | — |
| `seismology` §1 asteroseismology primer, §2 what DR4 brings | — | B2 (primer) |
| `seismology` §3 the window seen by a seismologist | A3 studies 03–04 | B1 (aliases vs Δν) |
| `seismology` §4–9 algorithms, recovery experiments, systematics, cost | A3 studies 03–04 | B4 (algorithms, briefly) |
| `hierarchical` §2–4 model, likelihood, EM, online EM | A4 studies 05–06 (why) | B5 (the model and EM) |
| `hierarchical` §5–8 experiment, results, scaling, conclusions | A4 studies 05–06 | — |
| `misspecification` §2 one generative model, one inference model | A5 study 07 (why) | B0 (generative vs inference model) |
| `misspecification` §3–10 experiments and results | A5 study 07 | — |
| `misspecification` §11 remedies proposed | A5 consequences (DP1–DP15) | B3, B4, BB (as built) |
| `likelihood` §1–2 model at a glance, target likelihood | — | B0, B4 |
| `likelihood` §3 two levels, §8 object columns (explanation) | A8–A9 (why) | B3 |
| `likelihood` §4–5 Woodbury, three bands | — | B4 |
| `likelihood` §6 noise (model), study 09 results | A7 study 09 | B3 (model) |
| `likelihood` §7 blends, study 10 | A8 study 10 | B3 (the columns as built) |
| `likelihood` §8 drift, study 11 | A9 study 11 | B3 |
| `likelihood` §9 signal models | — | B2 |
| `likelihood` §10 JAX, §12 cost (incl. study 08) | A6 study 08 | B4 (JAX), BC (cost) |
| `likelihood` §11 the pipeline, study 17 | A16 study 17 | BC |
| `evidence` §1 what an evidence is | — | BB |
| `evidence` §2 space of models (incl. Jeffreys, study 12) | A10 study 12, D10's revisions | B2 (space of models), BB (priors) |
| `evidence` §3 integrals, §4 classes, §5 overlaps | — | BB (integrals), BD (classes) |
| `evidence` §6 per-star evidences to the population | A10 (why the generator prior) | B5 |
| `evidence` §7 checks, νmax tail (study 13) | A11 study 13 | BB (the tail, as built) |
| `evidence` §8 bias sources and options (D12) | A11 consequences | BB (integration methods) |
| `evidence` §9 cost, §10 decisions | A-appendix (decisions) | BC |
| `compression` §1–8 the question, toy, Pareto, extrapolation (study 15) | A12 study 15 | B5 (compression, the √N argument) |
| `compression` §9 control variate | A13 (why) | BB (the method) |
| `compression` §10–11 realistic stars (study 16), compromise | A13 study 16 | B5 (what is stored) |
| `conceptual_model`, `hier_graph`, `misspec_graph` (TikZ) | — | B0 (one graphical model, three views) |
| `science_case` | — | stays separate |
| design docs `M1`–`M5`, PLAN decisions log | A, appendix of decisions | — (pointers only) |

Track A chapters, in order (as built, M6.1): A0 introduction and roadmap · A1 Gaia's sampling (01) · A2 the population
spectrum forecast (02) · A3 single-star methods and recovery (03–04) · A4 the hierarchical prior (05–06) ·
A5 misspecification (07) · A6 the likelihood's cost and the screen-and-refine (08) · A7 the noise model (09)
· A8 blends (10) · A9 drift (11) · A10 the space of models and its priors (12) · A11 checking the evidences
(13) · A12 compression, a toy (15) · A13 compression, realistic stars (16) · A14 the pipeline end to end
(17) · appendix: every decision, where it came from. (Study 14 only makes the science case's figures.)
The package milestones M1–M4 (core objects, the reorganisation, the data contract, the simulator) get
one chapter between A4 and A5, from their design docs: why the code was rebuilt before M5.

## The code, reviewed as the reference is written
Writing Track B chapter by chapter is a review of the code under it. Each chapter's **In the code**
section records what is unclear, and the fixes become tasks (separate commits, move before rewrite):
- **Already known:** the pre-evidence pipeline (`gaussian_process_likelihood`, `solar_like_kernel`,
  `MultiModeStar`, `star_populations`, `validation/monte_carlo`, the finufft spectral tools) sits next
  to the new code; whether it moves to its own subpackage or retires with studies 01–07 is decided when
  B4 is written. `star_inference/` holds 19 modules of three kinds (per-star likelihood, evidences,
  spectral tools); a split may read better.
  **Proposed in B4 (2026-11-11):** the spectral tools (`periodograms`, `bandpowers`, `window_function`,
  `frequency_grid`) to `spectral/`; the pre-evidence likelihoods (`gaussian_process_likelihood`,
  `sinusoid_likelihood`, `nuisance_regressors`, `grid_posterior`, `priors`) frozen with studies 01–11 in a
  `legacy/` subpackage or retired; the likelihood's entry point out of `noise_models` into its own module.
  Your call, as M6.5 tasks.
- **To look for:** modules mixing levels (instrument and object, star and population), names that no
  longer say what a module does, duplicated physics (one fixed already: `pole_to_sho`).

## Tasks
- [x] M6.0 This plan reviewed and accepted (chapter lists, mapping, format); old notes archived, not deleted.
- [x] M6.1 Skeletons: `notes/common/preamble.tex` (packages, macros, boxes), `notes/model/` and
  `notes/lab_notebook/` with every chapter (a "To fill" box: its purpose, the sections that move in, its code or
  studies); both build.
- [x] M6.2 Track B, chapter by chapter (B0 → BC), each: move, edit, its **In the code** review. The model book records
  the model as used; open questions and planned methods moved to a lab-notebook chapter A16 (2026-11-11).
- [x] M6.3 Track A, chapter by chapter (A0 → A16), each: move, write the "why at the time" from the
  design docs, PLAN and the studies' docstrings, link the decisions; appendix of every decision (2026-11-11).
- [x] M6.4 The old notes moved to `notes/archive/` once fully mapped; module docstrings' `Reference:` lines,
  README and CLAUDE.md point to the two books (2026-11-11). Chapters are numbered B0–BC and A0–A16 so
  cross-references say which book.
- [ ] M6.5 Code refactors found in M6.2, as their own tasks.

The MkDocs site of the old M6 plan (API reference from the docstrings) is kept for later; the two books
come first.

## Open questions (for you)
- **Q1.** One book per track, or one book with two parts? (Proposed: two books; they are read for
  different reasons.)
- **Q2.** Track A at one chapter per study (14 chapters), or grouped by question (about 8: sampling,
  single-star methods, the population prior, misspecification, the likelihood's pieces, the evidence,
  compression, end to end)? (Proposed: per study, with part headings grouping them.)
- **Q3.** Do the milestone design docs stay as working documents for future milestones? (Proposed: yes,
  as now; Track A tells the story after the fact, the design doc is where a decision is made.)
- 2026-11-15: the model book gains Part II, "Amortized inference" (B6–B10), Part I being the model and the exact pipeline
  (B1–BC). Part II describes what is in the code and, tagged [designed] or [not started], what is designed but not yet
  built, so that the whole architecture is visible in one place; the arguments and open questions stay in the notebook.
