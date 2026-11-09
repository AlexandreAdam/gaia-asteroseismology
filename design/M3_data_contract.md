# M3 Data contract

## Status
**Done** (tag `m3`, 2026-11-08); M3.7 (hand-off) open, the DR3 fixture moved to M5. Accepted 2026-11-08 (M3.0). Opened after M2b closed (tag `m2b`). D1–D8 were reviewed and
revised with you the same day (an exchange file that is easy to write, a separate clean-up step,
then clean data for the code); tasks in PLAN.md (M3.0–M3.7).

M3 defines the files that light curves enter and leave the pipeline through, and hands them to the
colleague for the blind test. He simulates light curves with his own code (his Gaia sampling,
waveforms and outliers), writes them in our format, and keeps the truth. We run the pipeline and
return an estimates file, and he scores it. The same format must later hold real Gaia DR4 epoch
photometry (M8) and our own simulations (M4).

## What M1 already decided (not reopened here)
- **Units** (M1 D3): files may store any `Unit` (`gaia_flux`, `vega_mag`, `ab_mag`,
  `flux_density_jy`, `relative_flux`) and declare it; the reader converts. `relative_flux` needs
  `f_ref` per source and band.
- **Identity** (M1 D4): star `source_id` (int64); measurement `(source_id, transit_id, band)`; the
  reader assigns sequential `transit_id`s when a file has none. Bands are integers 0 = G, 1 = BP,
  2 = RP. *Amended by D8:* quality cuts still set flag bits and never delete rows, but rows that
  cannot be analysed at all are removed by the clean-up step, which records each one.
- **Storage** (M1 D6): HDF5, columnar, ragged on disk (`start`/`count` per source); padding only
  per batch in memory. Data tiers 0 (raw) → 1 (ingested) → 2 (analysis) → 3 (results).
- **Objects** (M1): `Source`, `Epochs`, `LightCurve`, `LightCurveSet` in `observations/` are what
  a reader returns and a writer takes.

## Problems

| # | problem | decision |
|---|---|---|
| P1 | M2b left open where the file code lives | D1 |
| P2 | M1's tier design (VDS master over shards, sorted tier 2, `lineage`, `load_full`) is sized for 10⁸ DR4 stars. Round 1 of the blind test is about 10³–10⁴ stars in one file, and building all of it first would delay the hand-off by weeks | D2 |
| P3 | Three producers (the colleague, our simulator, a DR4 converter) must write the same file, from any code, without our private package; what is easy to write is not what our code wants to read | D3 |
| P4 | His time stamps may not be TCB days since 2010.0 | D4 |
| P5 | Nothing fixes yet what goes in the truth file, what we report back, or what the flag bits mean | D5, D6 |
| P6 | A spec written as prose drifts from the code that reads it | D7 |
| P7 | Raw data contain rows no analysis can use (NaN, non-positive errors or fluxes, duplicates); every downstream module would otherwise have to defend against them | D8 |

## Decisions
D1–D8 **accepted** 2026-11-08 (M3.0).

- **D1 · Placement: flat files in `observations/`** (answers M2b Q1).
  - `file_schema.py`: the schema as data (tables, columns, kinds, units, attributes, flag bits)
    for the light-curve, truth and estimates files;
  - `cleaning.py`: the clean-up rules (D8), on plain arrays;
  - `file_validation.py`: structural checks and the CLI `gaia-seismo validate FILE`;
  - `hdf5_files.py`: read and write.
  They import only the foundations and `observations/` (layering test).

- **D2 · Two layouts of one light-curve file in M3; the scale-out parts move to M8.**
  - **Exchange layout** (tier 0): what any producer writes. Two flat tables, like two CSVs, plus
    a header. Easy to write; rows may be in any order and may be messy. Kept as delivered, with
    its sha256.
  - **Clean layout** (tier 1): what we write after validation and clean-up. Same groups and
    columns, plus guarantees: rows grouped by star in `/sources` order with `start`/`count`,
    times sorted, every row usable, `transit_id`, `fov` and `flag` present, time in our TCB
    origin; a `/cleaning` report links every row back to the exchange file. A clean file is also
    a valid exchange file.
  - M8 (DR4 readiness): tier 2 (compact, sorted by row count, fast codec, batch-aligned chunks),
    the VDS master over shards, `lineage(source_id)`, `load_full(source_id)`, and M1's Q5–Q7.
    Tier 2 is the clean layout with fewer columns, re-ordered.

- **D3 · Exchange layout, schema v1: a long table, forgiving types.**

  ```
  /                     attrs: file_kind = "lightcurves", schema_version = 1, unit, photometric_system,
                               time_scale, time_reference_jd, producer; optional: layout, created
  /sources/             one row per star (columns as 1-D datasets of equal length)
     source_id   integer   required, unique
     ra, dec     float     required [deg, ICRS]
     G, bp_rp, parallax, parallax_error, L, L_error, Teff, Teff_error     optional, NaN if unknown
     f_ref_G, f_ref_BP, f_ref_RP      required only when unit = relative_flux [gaia_flux]
     start, count                     clean layout only
  /lightcurves/         one row per measurement, in any order
     source_id   integer   required; every value appears in /sources
     time        float64   required [d since time_reference_jd, in time_scale]
     value       float     required [unit]
     error       float     required [unit]
     band        integer   required: 0 = G, 1 = BP, 2 = RP
     transit_id  integer   optional
     fov         integer   optional: 1, 2, or −1 unknown
     psi         float     optional, scan angle [rad]
     flag        integer   optional, bit mask (D6); 0 = good
  ```

  - The validator checks the *kind* of each column (integer, float, bool, string), not its width,
    except `time`, which must be float64 (float32 loses ≈ 20 s at t ≈ 3000 d).
  - Bands are integer codes only (no strings), so there is one encoding.
  - A `units` attribute on a dataset is optional; if present it must match the schema.
  - Extra columns and attributes are allowed and kept (`Source.extra`).
  - Cost of the per-row `source_id`: 8 B per row; tier 2 (M8) drops it.

- **D4 · Time: TCB or TDB days since a declared origin.** The root attribute `time_scale` is
  `"TCB"` or `"TDB"`; `time_reference_jd` is the Julian date of t = 0 in that scale (ours is
  2455197.5, 2010.0; a file in BJD uses 0.0). The reader converts to TCB days since 2010.0 with
  the exact linear relation of IAU 2006 Resolution B3 (TCB − TDB = 18–21 s over the mission). Other
  scales (UTC, TT) are rejected. Simulated times with no physical clock declare TCB and our origin.

- **D5 · Truth and estimates files: flat tables keyed by `source_id`, frequencies in µHz.**
  - These are the files people read and compare by hand, so νmax and Δν are in µHz there; each
    such column may carry `units = "uHz"`, and the reader converts to d⁻¹.
  - **Truth** (written by the colleague, opened only at scoring): `/truth/` with `source_id`,
    `variability_class` (string: `solar_like`, `coherent`, `long_period`, `constant`, or his own
    labels), and `numax`, `dnu` where they apply (NaN otherwise). Any other parameter is an extra
    column. Optional `/truth_rows/` lists injected outliers: `row` (index in `/lightcurves` of the
    exchange file) and `outlier_type`. Root attrs: `file_kind = "truth"`, `schema_version`,
    `lightcurve_sha256`; optional `lightcurve_file`, `producer`.
  - **Estimates** (written by us): `/estimates/` with `source_id`, `detected` (bool),
    `log_bayes_factor`, `numax`, `numax_lo`, `numax_hi` (16th and 84th percentiles), `dnu`,
    `dnu_lo`, `dnu_hi` (NaN where not measured), `n_rows_used`. Root attrs: `file_kind =
    "estimates"`, `schema_version`, `pipeline_version` (git hash), `lightcurve_sha256`; optional
    `lightcurve_file`. Every star of the exchange file gets a row, including stars the clean-up
    emptied (`detected = False`).
  - Classes we do not model are scored on detection only. Full posteriors may be added in a later
    round as extra columns or groups.

- **D6 · Flag bits v1.**

  | bits | meaning | set by |
  |---|---|---|
  | 0 | producer marks the row unusable (the clean-up drops it) | producer (Gaia or the colleague) |
  | 1–7 | reserved for the producer's own reasons (DR4 flags map here, M1 Q8) | producer |
  | 8–15 | our quality cuts (rows kept, flagged) | our pipeline, at tier 2 |

  The colleague's injected outliers are part of the test, so his files must not flag them;
  `/truth_rows/` may record them.

- **D7 · The schema is code, self-contained, and the docs are generated from it.**
  `file_schema.py` imports only the standard library: it lists the band codes, units and time
  origin itself, and a test checks they match `Band`, `Unit` and `conventions`. The validator
  reads it; `docs/data_format.md` embeds tables rendered from it (a test checks they match). The
  standalone kit for the colleague is the schema, the clean-up rules and the validator, which
  need only numpy and h5py (answers Q1).

- **D8 · A clean-up step between the file and the code; downstream assumes clean data.**
  - Three steps with separate jobs:
    1. **validate** (structure; rejects the file): required columns and attributes, kinds,
       equal lengths, unit and time scale declared, band and FoV codes, every row's `source_id`
       in `/sources`, unique `source_id`s, valid positions, `start`/`count` consistent if given.
       Row-level problems are only reported as counts of rows the clean-up will drop.
    2. **clean** (rows; never rejects): drops each unusable row with one reason, in this order:

       | code | reason | rule |
       |---|---|---|
       | 1 | `nonfinite` | time, value or error not finite |
       | 2 | `nonpositive_error` | error ≤ 0 |
       | 3 | `nonpositive_flux` | implied flux ≤ 0: value ≤ 0 (absolute flux units), ≤ −1 (relative flux) |
       | 4 | `flagged_unusable` | flag bit 0 set |
       | 5 | `duplicate` | repeats `(source_id, transit_id, band)`, or `(source_id, band, time)` without `transit_id`; the first in file order is kept |

       It then groups rows by star in `/sources` order and sorts each star by time, assigns
       `transit_id` (0, 1, … in time order per star, over all raw rows) when the file has none,
       and drops stars with no rows left. It returns the clean columns, `start`/`count`, the raw
       row index of every kept row, and a report (dropped rows with reasons; counts per star).
    3. **analyse**: `LightCurveSet` and everything after it assume clean data.
  - `cleaning.py` works on plain arrays (numpy only), so it can be called on any data, not only
    our files.
  - Amends M1 D4: deletion is for rows no analysis can use; judgements about outliers stay flags
    (bits 8–15), because the robust likelihood (M5) and the blind test need those rows.

## Open questions
- **Q1 · What does the colleague get?** *Answered (D7):* the docs, example files, a standalone
  writer, and standalone copies of the schema, clean-up and validator (numpy + h5py). No repo
  access.
- **Q2 · Round-1 scope** (decided with him in M3.7): number of stars, waveform classes, outlier
  types, magnitude range, whether BP/RP are included, what is scored.
- **Q3 · Does his code produce Gaia fluxes or magnitudes, and which time scale?** Either works
  (D3, D4); knowing it lets the example file match his habit.
- **Q4** (carried from M1 Q8) DR4 flags and `transit_id` in all bands: still unknown; bits 1–7 are
  reserved for them.

## Forward constraints (what later milestones need from M3)
- **M4 (simulator):** writes light-curve and truth files through `hdf5_files`; the self-challenge
  uses the validator and the clean-up exactly as the colleague's files will.
- **M5 (single-star pipeline):** reads a light-curve file into a clean `LightCurveSet` and writes
  an estimates file with a row for every star of the exchange file.
- **M7 (blind challenge):** `validation/blind_challenge.py` joins estimates and truth on
  `source_id`, after checking both carry the same `lightcurve_sha256`.
- **M8 (DR4):** tier 2, the VDS master, `lineage`, `load_full`, sharding; a DR4 reader maps the
  archive's columns and flags onto schema v1 and goes through the same clean-up. Any change to
  required columns bumps `schema_version`, and the reader keeps reading v1.
  Tier 2 is also the fast-read tier for ML training (M10): uncompressed or a fast codec, chunks
  aligned with batches. M3's gzip files are read once at ingest, so their codec does not bind this.
- **M10 (SBI / ML training):** the clean layout stays framework-free (plain columns + `start` /
  `count`); conversion to torch / JAX tensors happens on `Batch` (float32 cast, per-batch time
  reference, `psi` included), and `start` / `count` serve a packed loader without padding.

## Log
- 2026-11-08: document opened; P1–P6, decisions D1–D7 proposed, questions Q1–Q4.
- 2026-11-08: M3.0 done. Reviewed with you: exchange layout (forgiving) vs clean layout (ours);
  new D8 (clean-up step, amends M1 D4); D4 accepts TDB; D5 frequencies in µHz; D7 schema
  self-contained; Q1 answered. D1–D8 accepted.
- 2026-11-08: M3.1–M3.5 done; M3 closed (tag `m3`). The DR3 epoch fixture (old M3.6) moves to M5: the
  archive returned HTTP 429 to anonymous queries, and it belongs with the pipeline validation.
  The hand-off kit (M3.7) is built; sending it is open and blocks nothing.
