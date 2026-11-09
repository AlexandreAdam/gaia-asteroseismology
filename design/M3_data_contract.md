# M3 Data contract

## Status
**Proposed** (2026-11-08). Opened after M2b closed (tag `m2b`). Decisions D1–D7 below wait for
review; tasks in PLAN.md (M3.0–M3.6) assume they are accepted as written.

M3 defines the files that light curves enter and leave the pipeline through, and hands them to the
colleague for the blind test. He simulates light curves with his own code (his Gaia sampling,
waveforms and outliers), writes them in our format, and keeps the truth. We run the pipeline and
return an estimates file, and he scores it. The same format must later hold real Gaia DR4 epoch
photometry (M8).

## What M1 already decided (not reopened here)
- **Units** (M1 D3): files may store any `Unit` (`gaia_flux`, `vega_mag`, `ab_mag`,
  `flux_density_jy`, `relative_flux`) and declare it; the reader converts. `relative_flux` needs
  `f_ref` per source and band.
- **Identity** (M1 D4): star `source_id` (int64); measurement `(source_id, transit_id, band)`; the
  reader assigns sequential `transit_id`s when a file has none. Bands are integers 0 = G, 1 = BP,
  2 = RP. Quality cuts set flag bits and never delete rows.
- **Storage** (M1 D6): HDF5, columnar, ragged on disk (`start`/`count` per source); padding only
  per batch in memory. Data tiers 0 (raw) → 1 (ingested) → 2 (analysis) → 3 (results).
- **Objects** (M1): `Source`, `Epochs`, `LightCurve`, `LightCurveSet` in `observations/` are what
  a reader returns and a writer takes.

## Problems

| # | problem | decision |
|---|---|---|
| P1 | M2b left open where the file code lives | D1 |
| P2 | M1's tier design (VDS master over shards, sorted tier 2, `lineage`, `load_full`) is sized for 10⁸ DR4 stars. Round 1 of the blind test is about 10³–10⁴ stars in one file, and building all of it first would delay the hand-off by weeks | D2 |
| P3 | The colleague should be able to write a valid file in an afternoon, from any code, without our (private) package. CSR offsets (`start`/`count`) are an easy place for an outside writer to make mistakes | D3 |
| P4 | His time stamps may not be TCB days since 2010.0 | D4 |
| P5 | Nothing fixes yet what goes in the truth file, what we report back, or what the flag bits mean | D5, D6 |
| P6 | A spec written as prose drifts from the code that reads it | D7 |

## Decisions (proposed)

- **D1 · Placement: flat files in `observations/`** (answers M2b Q1). M2b keeps two levels; three
  modules do not need a subfolder:
  - `observations/file_schema.py`: the schema as data (columns, dtypes, units, required or
    optional, attributes, flag bits) for the light-curve, truth and estimates files;
  - `observations/hdf5_files.py`: read and write;
  - `observations/file_validation.py`: checks and the CLI `gaia-seismo validate FILE`.
  They import only the foundations and `observations/` (layering test).

- **D2 · M3 builds one file type for light curves, a single-file tier 1; the scale-out parts move
  to M8.**
  - M3: one HDF5 file holds a set of stars (or one shard of a larger set). It is both what the
    colleague delivers (tier 0, kept as delivered with its checksum) and what we ingest into
    (tier 1: the same layout plus `/provenance`).
  - M8 (DR4 readiness): tier 2 (compact, sorted by row count, `tier1_index`), the VDS master over
    shards, `lineage(source_id)`, `load_full(source_id)`, and M1's Q5–Q7 (VDS caveats, sharding by
    HEALPix, float32 time). The M3 layout is chosen so these are additions, not changes: tier 2 is
    the same columns, fewer of them, re-ordered.
  - The design of M1 D4/D6 stands; only its build is split.

- **D3 · Light-curve file layout, schema v1: a long table, with optional offsets.**

  ```
  /                     attrs: schema_version = 1, file_kind = "lightcurves", unit, photometric_system,
                               time_reference_jd, producer, created
  /sources/             one row per star (columns as 1-D datasets of equal length)
     source_id   int64     required, unique
     ra, dec     float64   required [deg, ICRS]
     G, bp_rp, parallax, parallax_error, L, L_error, Teff, Teff_error     optional, NaN if unknown
     f_ref_G, f_ref_BP, f_ref_RP      required only when unit = relative_flux [gaia_flux]
     start, count                     optional (written by our writer; checked if present)
  /lightcurves/         one row per measurement
     source_id   int64     required; every value appears in /sources
     time        float64   required [d since time_reference_jd, TCB]
     value       float64   required [unit]
     error       float64   required [unit], > 0
     band        int8      required: 0 = G, 1 = BP, 2 = RP
     transit_id  int64     optional; (source_id, transit_id, band) unique
     fov         int8      optional: 1, 2, or −1 unknown
     psi         float64   optional, scan angle [rad]
     flag        uint16    optional, bit mask (D6); 0 = good
  /provenance/          optional for outside producers; our ingest always writes it
  ```

  - **Why a per-row `source_id`:** an outside writer only has to append rows; rows of one star need
    not be contiguous. The reader groups them (a stable sort by `source_id`) and builds the CSR
    offsets of M1 D6. Our own writer also stores `start`/`count`, so our files are sliceable
    without the sort; the validator checks the two agree.
  - **Why columns, not a compound table:** any language writes 1-D arrays; each column is chunked
    and compressed on its own (gzip + shuffle, as benchmarked in M1 D6).
  - Extra columns are allowed in both groups and kept (`Source.extra`, tier 1 keeps every raw
    column). Unknown attributes are kept too.
  - Cost of the per-row `source_id`: 8 B per row, about 40 % of a tier-2 row. Acceptable for tiers
    0–1; tier 2 (M8) drops it.

- **D4 · Time: TCB days since a declared origin.** The root attribute `time_reference_jd` gives the
  Julian date (TCB) of t = 0. Ours is 2455197.5 (2010.0); a file in BJD_TCB uses 0.0. The reader
  shifts to our origin. Other time scales (TDB, UTC) are rejected by the validator: the difference
  to TCB is ≤ 20 s (TDB) and irrelevant for periods of days, but the file must say what it is.

- **D5 · Truth and estimates files: flat tables keyed by `source_id`.**
  - **Truth** (written by the colleague, opened only at scoring): `/truth/` with `source_id`
    (required), `variability_class` (string: `solar_like`, `coherent`, `long_period`,
    `constant`, or his own labels), and `numax`, `dnu` [d⁻¹] where they apply (NaN otherwise).
    Any other parameter of his model is an extra column, free-form, with a `units` attribute.
    Root attrs: `file_kind = "truth"`, `schema_version`, `lightcurve_file` (name and sha256 of
    the file it describes).
  - **Estimates** (written by us): `/estimates/` with `source_id`, `detected` (bool),
    `log_bayes_factor`, `numax`, `numax_lo`, `numax_hi` (16th and 84th percentiles) [d⁻¹], and
    the same for `dnu` where measured; NaN when not detected. Root attrs: `file_kind =
    "estimates"`, `pipeline_version` (git hash), `lightcurve_file` (name and sha256).
  - Frequencies in these files are in d⁻¹, like everywhere in the code. The docs show µHz
    alongside.
  - What round 1 actually scores is agreed with the colleague in M3.6 and may add columns; it
    cannot remove these.

- **D6 · Flag bits v1.**

  | bits | meaning | set by |
  |---|---|---|
  | 0 | producer marks the row unusable | producer (Gaia or the colleague) |
  | 1–7 | reserved for the producer's own reasons (DR4 flags map here, M1 Q8) | producer |
  | 8–15 | our quality cuts | our pipeline, at tier 2 |

  The colleague's injected outliers are part of the test, so his files must not flag them; the
  truth file may record which rows they are (an optional `/truth_rows/` table of `source_id`,
  `transit_id`, `band`, `outlier`).

- **D7 · The schema is code, and the docs are generated from it.** `file_schema.py` holds the
  tables above as data. The validator reads it, and `docs/data_format.md` embeds tables rendered
  from it (a test checks the rendered tables match the file), so the spec, the reader and the docs
  cannot drift apart. The prose (why, examples, units, time) is written by hand.

## Open questions (for you)
- **Q1 · What does the colleague get?** (a) only the docs, an example file and a standalone writer
  script (`numpy` + `h5py`, no package), and we validate on receipt; or (b) also read access to
  the private repo, so he can run `gaia-seismo validate` himself. *Lean:* (a) plus a standalone
  copy of the validator (it needs only `numpy`, `h5py` and the schema module), so the repo stays
  private and he still gets checks before sending.
- **Q2 · Round-1 scope** (decided with him in M3.6): number of stars, waveform classes, outlier
  types, magnitude range, whether BP/RP are included, what is scored. Our proposal goes in the
  hand-off note.
- **Q3 · Does his code produce Gaia fluxes or magnitudes, and which time scale?** Either works
  (D3, D4); knowing it lets the example file match his habit.
- **Q4** (carried from M1 Q8) DR4 flags and `transit_id` in all bands: still unknown; bits 1–7 are
  reserved for them.

## Forward constraints (what later milestones need from M3)
- **M4 (simulator):** writes light-curve and truth files through `hdf5_files`; the self-challenge
  uses the validator exactly as the colleague's files will.
- **M5 (single-star pipeline):** reads a light-curve file into a `LightCurveSet` and writes an
  estimates file.
- **M7 (blind challenge):** `validation/blind_challenge.py` joins estimates and truth on
  `source_id`, after checking both name the same `lightcurve_file` checksum.
- **M8 (DR4):** tier 2, the VDS master, `lineage`, `load_full`, sharding; a DR4 reader maps the
  archive's columns and flags onto schema v1. Any change to required columns bumps
  `schema_version`, and the reader keeps reading v1.
  Tier 2 is also the fast-read tier for ML training (M10): uncompressed or a fast codec, chunks
  aligned with batches. M3's gzip files are read once at ingest, so their codec does not bind this.
- **M10 (SBI / ML training):** the tier-1 layout stays framework-free (plain columns + `start` /
  `count`); conversion to torch / JAX tensors happens on `Batch` (float32 cast, per-batch time
  reference, `psi` included), and `start` / `count` serve a packed loader without padding.

## Log
- 2026-11-08: document opened; P1–P6, decisions D1–D7 proposed, questions Q1–Q4.
