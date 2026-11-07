# M1 Conventions and core objects

## Status
**In design.** Started 2026-11-07. Tasks are in PLAN.md (M1.1–M1.7).

M1 defines the objects that every later milestone passes around: epochs, sources, light curves,
star models and posteriors. Mistakes here are expensive later, so this document records the
reasoning, including what JAX acceleration and simulation-based inference (SBI) will need.

## Problems found in the first M1 draft

| # | problem | where it shows | resolution |
|---|---|---|---|
| P1 | `LightCurve` came before the `Epochs` it is built on | PLAN.md M1 order | D1 |
| P2 | The sampler hides its random generator, and callers swap it from outside | `common.Sampler.rng`, `seismo_mc.py:22` | D2 |
| P3 | What `y` means is unspecified (toy: dimensionless amplitude, σ = 1/(S/N); DR4: mag and flux) | `seismo.simulate`, `population.simulate` | D4 |
| P4 | Multi-band (G, BP, RP) handling is undecided, though BP/RP ratios are on the roadmap | `LightCurve.band` | D4 |
| P5 | Star properties (position, G, parallax, colour) were to live in an untyped `meta` dict | PLAN.md M1.2 draft | D3 |
| P6 | A list of Python objects does not scale to 10⁸ stars | PLAN.md M1.3 draft | D5 |
| P7 | `UHZ = 1/11.574074` is approximate; exactly 1 µHz = 0.0864 d⁻¹ | `seismo.py:23` | D0 |
| P8 | `LikelihoodGrid` is underspecified: 1D vs 2D, profiled nuisance parameters, density convention | PLAN.md M1.6 draft | D7 |
| P9 | "Done when" did not include documentation | all M1 tasks | D8 |

## Decisions
Status: **proposed** until you accept them.

- **D0 Conventions.** `conventions.py` holds `UHZ = 0.0864` (exact), the one-sided PSD
  normalisation `PSD_NORM = √(8π)` with its derivation, and the time system (TCB days since
  2010.0). The golden test must confirm that the exact `UHZ` changes no quoted number.
- **D1 Order.** conventions → `Epochs`/`Sampler` → `Source` → `LightCurve` → `LightCurveSet` →
  `StarModel` → `Posterior`/`LikelihoodGrid`.
- **D2 Explicit randomness.** Every stochastic function takes `rng` as an argument; no object owns
  a generator. `GaiaDR4Sampler.epochs(source, rng)` keeps the current random stream when given the
  same generator, so the golden numbers hold.
- **D3 `Source`.** A typed dataclass: `source_id, ra, dec`, plus optional `G, bp_rp, parallax,
  parallax_error, L, Teff` and their errors. It maps one-to-one onto the `/sources` group of the HDF5 file (D9).
- **D4 `LightCurve`.** It is `Epochs` plus `y, sigma, band, flag`. `value_kind` is one of
  `relative_flux` or `magnitude`, with conversions between them. Internally, inference works in
  relative flux (y = F/⟨F⟩ − 1). It holds all bands; `.band("G")` returns a single-band view.
- **D5 `LightCurveSet`.** Columnar storage: concatenated arrays plus per-source `offsets`, the same
  layout as the HDF5 `/epochs` group (D9). `LightCurve` objects are views made on demand.
  `.to_padded(n_max)` returns `(t, y, sigma, mask)` arrays of shape `[N, n_max]` for batched
  backends (JAX, SBI).
- **D6 Objects hold data; functions compute.** Dataclasses are containers. Likelihoods, simulators
  and transforms are pure functions of arrays (plus `rng`). A JAX backend can then reimplement a
  module without touching the objects.
- **D7 `Posterior` protocol, with `LikelihoodGrid` as the first implementation.**
  - The protocol: `log_prob(theta)`, `sample(n, rng)`, `summary()`, `param_names`.
  - `LikelihoodGrid` has 1D or 2D axes (νmax, or νmax × Δν factor), a float32 `log_like`, and a
    record of which nuisance parameters were profiled or marginalised (Q today).
  - Priors are log densities per unit of the axis variable on the stored grid; `grid + logprior`
    returns a new grid.
  - Later, MCMC samples and SBI posteriors implement the same protocol, so the hierarchical
    stage never needs to know which one produced a star's posterior.
- **D9 Storage: HDF5, columnar, sharded, stitched with virtual datasets.** *(replaces the earlier
  Parquet choice)*
  - Why HDF5: the team already uses it; chunked, compressed datasets are sliced straight into
    NumPy and padded batches; and **virtual datasets (VDS)** present many shard files, possibly on
    different disks, as one dataset, which is how we reach TB scale.
  - One file per shard (a source-id range or HEALPix pixel), written by one process each, so
    writing parallelises across shards without parallel HDF5.
  - Layout of each shard (all 1D column datasets, so they can be concatenated by VDS):
    ```
    /                       attrs: schema_version, time_system, value_kind, created_by
    /sources/source_id      int64   [n_src]       one row per source (Source fields, D3)
    /sources/ra, dec, …     float64 [n_src]
    /sources/start, count   int64   [n_src]       row range of the source in /epochs
    /epochs/time            float64 [n_obs]       TCB days since 2010.0
    /epochs/value, error    float64 [n_obs]
    /epochs/band            uint8   [n_obs]       0=G, 1=BP, 2=RP (enum stored as attr)
    /epochs/fov             int8    [n_obs]       1, 2; −1 if unknown
    /epochs/scan_angle      float32 [n_obs]       rad; NaN if unknown
    /epochs/flag            uint16  [n_obs]       bit mask, documented in the schema
    /epochs/transit_id      int64   [n_obs]       optional
    ```
  - A **master file** holds VDS views of every column across shards, plus a recomputed global
    `/sources/start` (shard-local offsets + cumulative shard sizes). The master is tiny and is
    rebuilt by `io.build_master(shards)`; shards are never rewritten.
  - Chunks of about 1 MB, compressed with gzip or lzf, so reading one source touches one or two
    chunks.
  - Truth and estimates are separate files with the same `/sources` keying, so the truth can stay
    with the colleague.
- **D8 Documentation is part of done.** Every new module docstring states what it computes, its
  equations, a table of symbols, and the section of the LaTeX reference it belongs to.

## Open questions
- **Q1** Should `y` default to relative flux or magnitude in files? This depends on what DR4
  publishes and what the colleague prefers; decide by M3.1. *Lean:* store what the source gives,
  with `value_kind`, and convert on read.
- **Q2** Which `Source` fields are required and which optional? *Lean:* only `source_id, ra, dec`
  are required.
- **Q3** Do we model per-band amplitude ratios in M1 objects, or leave that to likelihoods (M5)?
  *Lean:* likelihoods only. Objects just carry the bands.
- **Q5** VDS caveats to check in M3: source files are referenced by path (use relative paths and
  keep shards beside the master); the master's global offsets must be rebuilt whenever a shard is
  added; how h5py's VDS read throughput compares to direct shard reads.
- **Q6** Shard by source-id range or by HEALPix pixel? HEALPix groups stars by sky position, so the
  ones sharing a scanning pattern sit together, which helps batching. Source-id range is simpler.
  Gaia source IDs already encode a HEALPix level-12 index, so we may get both.
- **Q4** Is float32 enough for `log_like` once SBI and JAX arrive? The current grids are float32
  and the caches rely on that.

## Forward constraints (what later milestones need from M1)

### JAX backend (performance, gradient-based sampling)
- Pure functions with explicit `rng` (D2, D6). JAX's functional PRNG keys then map onto the same
  call signatures.
- Fixed-shape batches: ragged light curves become padded arrays plus a mask (D5). `jit` and `vmap`
  need static shapes, so we bucket stars by `n_max`.
- GP likelihoods have JAX equivalents to evaluate: `celerite2.jax` and `tinygp` (quasiseparable
  kernels). The `StarModel` protocol must expose its kernel *parameters*, not only a built
  celerite2 kernel object, so that another backend can rebuild the kernel.
- Sampling with HMC/NUTS (NumPyro or BlackJAX) needs differentiable log densities in continuous
  parameters, not just grids. The `Posterior` protocol (D7) leaves room for that.

### Simulation-based inference (later version)
- **Simulator** as a vectorisable function: `simulate(theta, epochs, rng) -> y`, separate from
  the `StarModel` classes that wrap it. This is the M4 simulator and must not grow hidden state.
- **Priors** must be *samplable* distributions, not only log densities on a grid. A prior object
  with both `log_prob` and `sample` belongs in `inference/priors.py` (M2.6).
- **Parameters** carry one schema for simulator inputs, `Truth` tables and SBI training labels, so
  the blind-challenge truth file is also a valid SBI test set.
- **Summary statistics or embeddings** of irregular light curves are needed: a periodogram on a
  fixed grid, or a learned set or transformer embedding over `(t, y, sigma)`. Padded batches (D5)
  feed both.
- **Posteriors** from SBI implement the same `Posterior` protocol (D7), so SBI can be compared
  directly with the grid and GP approaches in `validation/`.

## Log
- 2026-11-07: D9 added. Storage changes from Parquet to sharded HDF5 with a VDS master file
  (team experience; VDS spans files and disks).
- 2026-11-07: document opened. Problems P1–P9 and decisions D0–D8 proposed; forward constraints
  for JAX and SBI recorded.
