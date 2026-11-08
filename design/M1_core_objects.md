# M1 Conventions and core objects

## Status
**Done.** Closed 2026-11-07 (tag `m1`). D8 (`LikelihoodGrid` / `Posterior`) was not decided; it
moved to [M2_reorganization.md](M2_reorganization.md) with task M1.8, now part of M2.5.

M1 defines the objects every later milestone passes around: epochs, sources, light curves, star
models and posteriors. Mistakes here are expensive later, so this document records the reasoning,
including what JAX acceleration and simulation-based inference (SBI) will need.

| # | problem | decision | status |
|---|---|---|---|
| P1 | `LightCurve` planned before the `Epochs` it is built on | D1 | **accepted** |
| P2 | The sampler hides its random generator; callers swap it from outside (`seismo_mc.py:22`, `01_gaia_window.py:254`) | D2 | **accepted** |
| P3 | Physical units of the values are not tracked | D3 | **accepted** |
| P4 | Multi-band data and star identity through processing | D4 | **accepted** |
| P5 | Star properties had no home (untyped `meta`) | D5 | **accepted** |
| P6 | Dataset size and batch access | D6 | **accepted** (ragged storage, per-batch padding) |
| P7 | `UHZ` is approximate and its name is unclear | D7 | **accepted** |
| P8 | `LikelihoodGrid` / `Posterior` underspecified | D8 | **moved to M2** |
| P9 | "Done when" did not include documentation | D9 | **accepted** |

General principle (accepted with P1/P2): **objects hold data; functions compute.** Dataclasses are
containers. Likelihoods, simulators and conversions are pure functions of arrays, plus `rng`. A JAX
backend can then reimplement a module without touching the objects.

---

## D1 · Build order — accepted
conventions → `Epochs` → `Source` → photometry conversions → `LightCurve` → `LightCurveSet` →
`StarModel` → (`Posterior`, pending P8). A `LightCurve` contains an `Epochs`, so `lc.epochs` is what a
simulator receives.

## D2 · Explicit randomness — accepted
`GaiaDR4Sampler()` holds only the scan law and the gap list. `epochs(source, rng)` takes the
generator as an argument; no object owns a generator. Each script creates one
`rng = np.random.default_rng(seed)` and passes that object everywhere, so the draws come out in
the same order and the golden numbers are unchanged. This matches JAX's explicit PRNG keys.

## D3 · Physical units and conversions — accepted
**Requirement (from review):** values keep their physical units at every stage. Gaia's native
units and AB magnitudes must both be supported. Conversions live in one module, are tested
individually, and are reversible at any point in the pipeline. The colleague declares the units of
his data, and we convert from them.

**New subpackage `photometry/`:**
```
photometry/
  photometric_systems.py   Band and PhotometricSystem dataclasses; zero points with provenance
  unit_conversions.py      pure, vectorised conversion functions (NumPy now, JAX-compatible later)
  noise_model.py           per-transit σ(G) (moved here from physics/photometric_noise.py)
```

**Units we support** (each one is an enum value of `Unit`):

| unit | meaning |
|---|---|
| `gaia_flux` | Gaia native flux, e⁻ s⁻¹ (what the Gaia archive publishes per transit) |
| `vega_mag` | Gaia magnitude, Vega system: m = −2.5 log₁₀ F + ZP_Vega |
| `ab_mag` | AB magnitude: m = −2.5 log₁₀ F + ZP_AB |
| `flux_density_jy` | f_ν in Jy, from AB: f_ν = 3630.78 Jy × 10^(−0.4 m_AB) (exact AB definition, −48.60 in cgs) |
| `relative_flux` | y = F / F_ref − 1, dimensionless; what inference uses |

- **Zero points** come from a `PhotometricSystem`, one per data release, with the reference. The
  first is the Gaia (E)DR3 system of Riello et al. (2021): ZP_Vega(G, BP, RP) ≈ 25.6874, 25.3385,
  24.7479 and ZP_AB ≈ 25.8010, 25.3540, 25.1040. These values must be checked against the Gaia
  documentation when implemented. DR4 will add its own system without changing the code.
- **Canonical stored unit: `gaia_flux`.** Flux handles faint, low-S/N and even negative
  measurements, which magnitudes cannot. Files may store any unit; the reader converts to flux and
  the file's declared unit is remembered.
- **Relative flux keeps its reference.** `F_ref` (per source and band: the error-weighted median
  flux) is stored with the light curve, so y → F → magnitude always round-trips.
- **Errors:**
  - Flux ↔ relative flux conversions are exact (linear).
  - Flux ↔ magnitude errors use first-order propagation, σ_m = (2.5 / ln 10) σ_F / F, and are
    flagged as approximate when σ_F / F > 0.1.
- **Every value array travels with its unit.** `LightCurve` has `value`, `error`, `unit`,
  `system`, `F_ref`. `lc.to(Unit.ab_mag)` returns a converted copy.
  - Plain NumPy inside, not `astropy.units`: the arrays have to work in JAX later.
  - astropy is used only in the tests, as an independent check.
- **Tests:**
  1. Round trips for every pair of units, on random values, to 1e-12.
  2. Vega↔AB offsets equal ZP_AB − ZP_Vega.
  3. A Jy check against an independent astropy calculation.
  4. Validation against real Gaia DR3 epoch photometry, where the archive publishes both flux and
     magnitude per transit: our conversion must reproduce the archive magnitudes to < 1e-4 mag.
     A small fixture file, a few stars, goes in `tests/data/`.

## D4 · Multi-band data and star identity — accepted
**Requirement (from review):** every star and every measurement keeps its identity from the raw
files through every processing step, so the full original information can always be pulled back.

**Identity keys** (never change, present at every tier):
- **Star:** `source_id` (int64). The Gaia DR4 `source_id`, or the colleague's id in his files.
- **Measurement:** `(source_id, transit_id, band)`. `transit_id` is Gaia's per-FoV-transit id. If
  a file has none, the reader assigns a sequential id per source, so the triple stays unique.

**Data tiers:**

| tier | what | format | mutable? |
|---|---|---|---|
| 0 · raw | Files exactly as delivered: Gaia archive bulk files, the colleague's files | as delivered | never; a sha256 manifest is recorded on ingest |
| 1 · ingested | Lossless conversion to our HDF5 schema: every raw column kept, plus canonical units | HDF5 shards + VDS master (D6) | rebuilt only if the ingest code changes |
| 2 · analysis | Compact: only the columns inference needs, quality-filtered by mask, sorted by row count within each shard | HDF5 ragged CSR (D6) | rebuilt freely |
| 3 · results | Per-star posteriors and estimates | HDF5 keyed by `source_id` | one file per pipeline run |

**Links between tiers (the "pull back the full information" part):**
- Tier 1 `/sources` rows record `raw_file` (an index into a `/provenance/raw_files` table of names and
  checksums) and `raw_row_start`, `raw_row_count`.
- Tier 2 rows keep `source_id` and `transit_id` per measurement, plus `tier1_file` and
  `tier1_start`, `tier1_count` per source.
- Tier 3 rows keep `source_id`, plus the tier-2 file name and the `pipeline_version` (a git hash).
- `io.lineage(source_id)` returns where a star lives at every tier; `io.load_full(source_id)`
  returns its tier-1 record with all raw columns.
- **Nothing is deleted between tiers.** Quality cuts set flag bits or the mask, and every tier
  stores a `/provenance` group: the code version, the date, the inputs with checksums, and the row
  counts in and out.

**Multi-band inside an object:** one `LightCurve` per star holds all bands, with a `band` column
(0 = G, 1 = BP, 2 = RP). `lc.in_band("G")` returns a single-band light curve (renamed from
`band()`, which clashed with the `band` column). All three bands are measured at
the same transit, and later checks of BP/RP amplitude ratios need them together.

## D5 · `Source` dataclass — accepted
`Source(source_id, ra, dec, *, G, bp_rp, parallax, parallax_error, L, L_error, Teff, Teff_error,
extra)`. Only `source_id, ra, dec` are required; the rest default to NaN. `extra: dict` holds
anything else a file provides; a field our code relies on must become a real field. It maps
one-to-one onto `/sources` in every tier. The sampler takes a `Source` (it needs the position) and
priors take a `Source` (they need L and Teff).

## D6 · Dataset size and batch access — accepted
**Size estimate** (to be refined when DR4's format is known):
- Rows per star: about 80 FoV transits × 3 bands ≈ 240.
- Tier-2 row: time (8 B) + value (4 B) + error (4 B) + band (1 B) + fov (1 B) + flag (2 B) ≈ 20 B.
- Per star: ≈ 5 kB before compression.
- **10⁸ luminous giants ≈ 0.5 TB in tier 2.** All of DR4 (≈ 2×10⁹ sources) ≈ 10 TB, plus tier 1,
  which is larger because it keeps every raw column.

**Decision: ragged on disk, padded per batch in memory.**
- **Storage (tiers 1 and 2): ragged CSR.** Each column is concatenated across stars; `/sources`
  holds `start`/`count`. No padding is ever written to disk.
  - Tier 1 is ordered as ingested.
  - Tier 2 is sorted, within each shard, by number of rows, so a batch of stars of similar length
    is **one contiguous read**. The sort order is stored (`/sources/tier1_index`), so identity and
    lineage are unaffected (D4).
- **Padding is a loader detail.** `LightCurveSet.batches(B)` reads B consecutive stars and pads
  them to the batch's longest star, rounded up to a multiple of 32.
  - The result is `(t, y, sigma, band, mask, source_id)` arrays of shape `[B, width]`.
  - Rounding to multiples of 32 bounds the number of distinct shapes, so JAX recompiles only a
    few dozen times.
- **Null convention** (padding exists only in memory):
  - padding is at the end of each row, and `mask` is the only authority;
  - padded cells hold `value = 0`, `error = 1`, `time` = the star's last valid time;
  - not NaN, because NaN propagates through JAX gradients even under a mask;
  - every likelihood takes `mask`, and a test checks that padding never changes a result.

**Benchmark** (2026-11-07, 50,000 synthetic stars, about 255 rows each, gzip + shuffle):

| | result |
|---|---|
| ragged on disk | 141 MB (uncompressed 204 MB) |
| bucketed padded on disk, for comparison | 145 MB (+3%: padding compresses away) |
| memory waste, per-batch padding | ≈ 5% (multiple-of-32 rounding) to 27% (coarse fixed widths) |
| pad one 4096-star batch in RAM | ≈ 11 ms |
| read one contiguous 4096-star batch | ≈ 11 ms |

For comparison, the template GP costs about 0.4 s per star, so loading is negligible on CPU.

**Throughput with JAX (M9):**
- A background thread prefetches and pads the next batch while the device computes the current
  one, and `jax.device_put` copies it asynchronously.
- h5py serialises reads behind a global lock. One prefetch thread is enough for GP likelihoods
  (milliseconds of I/O against seconds of compute).
- For fast GPU workloads (SBI training), use several loader processes, each with its own file
  handle, reading different shards.

**Rejected alternatives:**
- Bucketed padding on disk: a second layout to maintain, for the same batches.
- One fixed width: about 3× the memory.
- Packed rows (several stars per fixed-length row, with segment ids): about 1% waste, but every
  likelihood must respect segment boundaries. It can be added in M10 as an extra loader on top of
  the ragged storage, if SBI embeddings need it.

## D7 · The µHz ↔ d⁻¹ conversion — accepted
- **What `UHZ` is.** Asteroseismology quotes frequencies in **microhertz** (µHz). For example,
  νmax ≈ 3090 µHz for the Sun and ≈ 1 µHz for luminous giants. Our time stamps are in **days**, so
  the code works in **cycles per day** (d⁻¹). `UHZ` is the number of cycles per day in one µHz:
  1 µHz = 10⁻⁶ cycles/s × 86 400 s/day = **0.0864 d⁻¹**, exactly.
- **What is wrong.**
  - `seismo.py:23` writes it as `1/11.574074`, i.e. the inverse of "1 d⁻¹ = 11.574074 µHz",
    rounded. That agrees with 0.0864 to about 1 part in 10⁸, so the effect is negligible, but it
    is a rounded number where an exact one exists.
  - The name `UHZ` breaks the naming rules: it reads as "µHz" but means "d⁻¹ per µHz".
- **Proposal:** in `conventions.py`, define `PER_DAY_PER_MICROHERTZ = 0.0864` and the two functions
  `microhertz_to_per_day(nu)` and `per_day_to_microhertz(f)`. The code calls the functions
  instead of multiplying by a constant. The golden test confirms the quoted numbers do not change.

## D8 · `LikelihoodGrid` and the `Posterior` protocol — moved to M2
Undecided. Candidate design kept for the next review:
- `LikelihoodGrid(axes, log_like, param_names, profiled, method)`; priors are log densities per unit
  of each axis variable (as `lognormal_prior` already is); `grid + logprior` returns a new grid.
- A minimal `Posterior` protocol (`log_prob`, `sample`, `map`, `summary`) that MCMC samples and SBI
  posteriors would also implement.
- Questions to settle:
  - Is the protocol introduced now or in M5?
  - Do grids stay the per-star output once a JAX sampler exists?
  - Is float32 enough for stored log likelihoods?

Not decided in M1. Moved to the M2 design document (as M2-D1), to be decided in M2.5.

## D9 · Documentation is part of done — accepted
Every new module docstring has:
1. a one-sentence purpose;
2. the equations it implements;
3. a **Symbols** table mapping code names to math;
4. a pointer to its LaTeX reference section, as a placeholder until M6.

A test checks that every public module docstring has a Symbols section.

---

## Open questions
- **Q1** Which unit do the colleague's files use? *Answer:* whatever he declares in the file's
  `unit` attribute (D3); the reader converts.
- **Q2** Which `Source` fields are required? *Answer:* only `source_id, ra, dec` (D5).
- **Q3** Are per-band amplitude ratios modelled in the objects or in the likelihoods? *Lean:* in the
  likelihoods (M5); objects only carry the bands.
- **Q4** Is float32 enough for stored log likelihoods? Part of D8.
- **Q5** VDS caveats to check in M3:
  - shards are referenced by path, so keep relative paths;
  - the global offsets must be rebuilt when a shard is added;
  - VDS read throughput vs direct shard reads is unmeasured.
- **Q6** Shard by source-id range or by HEALPix pixel? Gaia source IDs encode a HEALPix level-12
  index, so sorting by `source_id` may give both.
- **Q7** Time in tier 2: float64 (8 B) or float32 offset from mission start (4 B)? float32 gives
  ≈ 20 s precision over 5.5 yr. That is fine for periods of days, but it saves only ~20% of the
  space. *Lean:* float64.
- **Q9** Should we use full-precision zero points? The archive reproduces exactly with
  ZP_Vega ≈ 25.6873669 (G), 25.3385422 (BP), 24.7478955 (RP), inferred from the constant offsets
  in M1.4b. These match the precision given in the EDR3 passband README, which we have not
  downloaded. The AB values cannot be checked against the archive the same way. *Lean:* adopt
  full precision once the README values are confirmed. The difference (< 5e-5 mag) is far below
  the zero-point uncertainty (2.8e-3 mag).
- **Q8** Does DR4 epoch photometry come with `transit_id` and per-transit flags in all bands? This
  decides how much of D4's identity scheme comes for free. Check when the DR4 data model is public.

## Forward constraints (what later milestones need from M1)

### JAX backend (performance, gradient-based sampling)
- Pure functions with explicit `rng` (D2); JAX's PRNG keys map onto the same signatures.
- Batches padded per batch to a multiple of 32, with a mask (D6), so `jit` and `vmap` see a bounded set of shapes; prefetching hides the I/O.
- GP likelihoods have JAX equivalents to evaluate: `celerite2.jax` and `tinygp`. `StarModel` must
  expose its kernel *parameters*, not only a built celerite2 kernel, so another backend can rebuild
  the kernel.
- Unit conversions are pure array functions (D3), so they run inside `jit`.
- HMC/NUTS (NumPyro, BlackJAX) needs differentiable log densities in continuous parameters; this
  bears on D8.

### Simulation-based inference (later version)
- **Simulator** as a vectorisable function `simulate(theta, epochs, rng) -> y`, with no hidden
  state (M4).
- **Priors** must be samplable distributions, not only log densities on a grid (M2.6).
- **One parameter schema** for simulator inputs, truth tables and training labels, so the
  blind-challenge truth file is also an SBI test set.
- **Embeddings** of irregular light curves take the padded batches from the loader (D6); packed rows are an optional extra loader.
- **SBI posteriors** must be comparable with grid and GP posteriors in `validation/` (D8).

## Log
- 2026-11-07: **M1 closed** (tag `m1`). M1.0–M1.7 done; M1.8 and D8 moved to M2.5.
- 2026-11-07: M1.7 done (`stars/star_model.py`).
  - Every star model is a sum of SHO modes. `kernel_terms()` returns them as `SHOMode(sigma,
    period, Q)`: backend-neutral numbers a JAX backend or a truth table can use.
  - `kernel()` is built from them by `kernel_from_modes`, so the parameters and the kernel object
    cannot drift apart.
  - `params` gives the model's own parameters; `Star(**params)` and `SeismicStar(**params)`
    round-trip.
  - Kernels are bit-identical to before: golden numbers unchanged, Monte Carlo stars match the
    cache, and `seismo.seismic_kernel` (the likelihood template) equals `SeismicStar.kernel()`.
  - The likelihood hot loops still build celerite2 terms directly; they move in M2.5.
- 2026-11-07: M1.6 done (`lightcurve_set.py`).
  - Ragged CSR columns, contiguous `start`, one unit per set, `f_ref` as `[n_stars, 3]`.
  - `take`/`sorted_by_length` move rows with the stars and compose `original_index`.
  - `batch`/`batches` pad to a multiple of 32 with a mask; the padding convention is as in D6.
  - Measured on 50,000 synthetic stars (≈ 255 rows each):
    - build 0.09 s, sort 0.25 s;
    - all 34 batches of ≤ 4096 stars in 0.26 s (≈ 49 M rows/s), 28 distinct widths;
    - padding overhead 6.1%.
  - Our first version had 16% padding overhead. A sorted batch of 4096 stars spans many lengths,
    and its longest star sets the width for all. Fix: on a length-sorted set, a batch also ends
    where the width would change (`split_on_width`, automatic when the set is sorted).
  - Tests prove the mask makes padding invisible: overwriting every padded cell with garbage
    leaves a masked likelihood bit-identical, and batched results equal per-star results.
- 2026-11-07: M1.5 done.
  - `LightCurve` holds all bands, one row per `(transit_id, band)`, and that pair must be unique.
    The three bands of a transit share its id. Ids are assigned sequentially if a file has none.
  - Values may be NaN (e.g. magnitudes of negative-flux transits), and the row is kept.
  - `.to(unit)` converts through flux. A missing reference flux defaults to the weighted median
    per band, and once set it is kept through later conversions.
  - `.without_flags(bits)` filters without deleting; `.in_band()` replaces the planned `.band()`
    (name clash with the column).
  - Selections return new immutable `LightCurve`s (copies, not memory views); fine at
    single-star scale. Zero-copy access at scale is `LightCurveSet`'s job (M1.6).
- 2026-11-07: M1.4b done.
  - The DataLink (per-star epoch) download returned 503, but the TAP service works. We validated
    with one TAP query on `gaia_source` mean photometry (20 random sources) instead.
  - Our flux → Vega magnitude reproduces the archive to < 1e-4 mag: max 3.4e-5 (G), 4.3e-5 (BP),
    5.3e-6 (RP).
  - The residual is a constant offset per band. It equals the rounding of the documentation's
    4-decimal zero points: the archive uses full-precision values (G ≈ 25.687367). See Q9.
- 2026-11-07: M1.4a done.
  - Zero points checked against the Gaia DR3 documentation (§5.4.1, Table 5.4); they match.
  - The astropy cross-check found that "3631 Jy" is a rounded AB reference. We now use the exact
    definition, m_AB = −2.5 log₁₀ f_ν − 48.60 (cgs), i.e. 3630.78 Jy, a 0.06 mmag difference.
  - The validation against archive DR3 epoch photometry is written but skipped: the Gaia archive
    returned 503. This is M1.4b.
- 2026-11-07: M1.3 done.
  - `Source` is frozen and validated: integer id, ra in [0, 360), dec in [−90, 90], non-negative
    errors, L and Teff.
  - Negative parallaxes are allowed, because they are real measurements.
  - `extra` is a read-only copy and may not repeat a real field.
  - `to_record`/`from_record` round-trip, with `extra` merged in.
  - Samplers now accept a `Source` or an ecliptic unit vector (`position_unit_vector`).
  - Units chosen: L in L☉ and Teff in K (linear). The hierarchical model takes logs itself.
- 2026-11-07: M1.2 done.
  - `Epochs` is immutable (copied, read-only arrays) and validated.
  - The `Sampler` protocol is `epochs(u, rng, *, scan_angle=False)`. It takes an ecliptic unit
    vector until `Source` exists (M1.3). ψ is computed only on request, because it costs time.
  - Scripts pass one `epoch_rng`, seeded as before, so the golden numbers are unchanged, and
    regenerated Monte Carlo stars match the cache exactly.
- 2026-11-07: M1.1 done. The √(8π) PSD factor is confirmed numerically: ∫P(f)df = k(0) to 1e-3
  for three star models. The exact µHz factor changed none of the 85 golden numbers or the
  331 numbers from steps 04 and 06.
- 2026-11-07: D3, D4, D7 and D9 accepted (M1.0). Only D8 remains open.
- 2026-11-07: D6 accepted. Ragged CSR on disk in both tiers, tier 2 sorted by row count
  within each shard, padding only per batch in memory. Benchmarked; bucketed on-disk padding
  rejected.
- 2026-11-07: first review. P1, P2 and P5 accepted. P3, P4 and P6 revised after your
  requirements: units tracked everywhere through a `photometry/` subpackage; star identity kept
  across tiers 0–3; size estimate and bucketed padding. P7 explained. P8 left open.
- 2026-11-07: D9 storage (old numbering) changed from Parquet to sharded HDF5 with a VDS master
  file. Its content now lives in D4 and D6.
- 2026-11-07: document opened. Problems P1–P9 proposed; forward constraints for JAX and SBI recorded.
