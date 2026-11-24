# December 2: the DR4 checklist

What to do, in order, when DR4 is released, so that nothing built on DR3 or on the pre-DR4 simulation runs on DR4
data unchanged. Each step names the rows of the register (`design/dr4_assumptions.md`) it closes. Steps marked
**guarded** raise until done; the others rely on this list. Tick each with the date and the commit.

Every item below becomes a prepared run of the DR4 campaign (PLAN T1.18), chained and submitted on the release day.

## 1. Before reading any DR4 data

- [ ] **The final data model.** Compare DR4's published `epoch_photometry` columns, flag bits and time origin with the
  draft the reader follows (`observations/gaia_epochs.py`, `RELEASES`, `DR4_FLAG_COLUMNS`, `FLAG_MAP`): A3, A4, A5.
  A renamed or missing flag column raises (**guarded**, A1, A2); a reassigned bit does not.
- [ ] **A real fixture.** A few hundred stars' DR4 epoch rows, saved under `tests/data/`, read by a test, replacing
  the circular tests on our own simulated DR4 files: A8.
- [ ] **DR4's photometric zero points and pivots** into `photometric_systems.GAIA_DR4` (from DR4's documentation);
  until then every DR4 magnitude or jansky conversion raises (**guarded**, B1, B2). Then the band-ratio pivots: B4.
- [ ] **Archive limits** (DataLink sources per call, rows per job) after the archive reopens: A7.

## 2. The star list and its identity

- [ ] **DR3 → DR4 source_ids** for the December list through DR4's `dr3_neighbourhood`
  (`observations.source_identity`): the stars mapped, the unmatched and the ambiguous counted; every product keyed by
  DR3 source_id (the dust priors, the infrared match) re-keyed before a join: D1.
- [ ] **The final selection on DR4's own values**: parallaxes (with DR4's zero point, below), photometry, ŝ_G and the
  number of G rows (`amortized.domain.T1`), from the DR3 superset (study 50): G2, C3.
- [ ] **Table names** in any query: `gaiadr4.*`; `has_epoch_photometry` from `all_source_flags`; DR4's row count for
  `random_index`: D2, D3; source_id's HEALPix encoding checked: D4.

## 3. Astrometry

- [ ] **DR4's parallax zero point** (its own recipe, not `gaiadr3_zeropoint`): every parallax-using step states its zero
  point (**guarded**: the thermometer needs `zero_point_applied=True`, the dust prior a stated `--zero-point`): C1, C2.
- [ ] **Recompute on DR4 parallaxes**: distances, the dust priors (study 49's task on the DR4 list), the luminosities:
  C3.
- [ ] **The reference epoch**: the crossmatch reads a table's `ref_epoch` (**guarded** where the column is present):
  include `ref_epoch` in every DR4 query: C4.

## 4. Photometry for the thermometer

- [ ] **Passbands.** If DR4's G, BP, RP passbands differ from EDR3's, new MARCS columns and colour–temperature
  relations (or a published transformation) before the thermometer runs on DR4 magnitudes; it refuses any system but
  Gaia DR3 (**guarded**, B6, B7). Then the floors: B8.

## 4b. Metallicity

- [ ] **DR4's metallicities** (its RVS and XP parameters: T1's source, decided 2026-11-24) fetched for the list and
  validated against APOGEE and GALAH with the validation rehearsed on DR3's GSP-Spec (A47), below 4000 K above all, their
  errors and offset modelled (PLAN T1.17), before the thermometer and the population fit use them; where DR4's fail, the
  fallback ladder (DR3's GSP-Spec from study 60, an XP catalogue, the population's prior): H1, H2.

## 5. The noise model and the pipeline

- [ ] **Fit the instrument on DR4** (jitter, outliers, drift; no error scale since 2026-11-24) before the pipeline runs, j and d(t) on DR4's
  quiet dwarfs and subgiants by G (and sky) bins (PLAN T1.16); it refuses real Gaia epochs with the neutral model
  (**guarded**, F1).
- [ ] **Measure the outlier rate and widths** on DR4 and set them where the simulator's are used: F2.
- [ ] **The per-transit errors and systematics** for the simulator from DR4: F3; the blend prior's column carried and
  re-checked: F4.
- [ ] **T1's thresholds** (≥ 30 rows, ŝ_G ≤ 0.1) re-derived on DR4's sampling and noise: G1.

## 6. The simulator and the networks

- [ ] **DR4's gaps and losses** into `simulation.data_gaps` and `GaiaDR4Sampler` (today DR3's gaps only, none after
  2017-05-28): E1, E2; drift steps at DR4's calibration breaks: E3; OBMT → TCB checked: E4.
- [ ] **The encoder's row statistics** against real DR4 counts: E5. Training sets and networks rebuilt on the new
  window function if they are used.
