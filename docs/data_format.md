# Light-curve data format, schema v1

This document specifies the files we exchange for the blind test: the **light-curve file** you
write, the **truth file** you keep, and the **estimates file** we send back. Everything here can be
written with `numpy` and `h5py`; see `write_lightcurve_file.py` for a complete example, and check
your files with

```
python -m gaia_seismo_files validate lightcurves.h5 truth.h5
```

The tables below are generated from the schema code, so they are exactly what the validator
checks.

## In short

- One HDF5 file holds a set of stars. It is like two CSV tables plus a header:
  - `/sources`: one row per star (`source_id`, `ra`, `dec`, optional extras);
  - `/lightcurves`: one row per measurement (`source_id`, `time`, `value`, `error`, `band`,
    optional extras), **in any order**: you only append rows.
- Each column is a 1-D dataset; all columns of a table have the same length.
- The root attributes say what the numbers mean: the `unit` of `value` and `error`, the
  `time_scale` and `time_reference_jd` of `time`, and who wrote the file (`producer`).
- Extra columns and attributes are welcome and are kept.
- Rows do not need to be clean: rows with NaN, zero error or non-positive flux, rows you flag as
  unusable (flag bit 0), and repeated rows are dropped by our clean-up step and reported. Only the
  structure must be right.

## Units

`unit` is one of:

| unit | `value` | notes |
|---|---|---|
| `gaia_flux` | photo-electron rate [e⁻ s⁻¹] | as in Gaia epoch photometry |
| `vega_mag` | magnitude, Gaia Vega system | |
| `ab_mag` | AB magnitude | |
| `flux_density_jy` | AB-equivalent flux density [Jy] | |
| `relative_flux` | F / F_ref − 1 | needs `f_ref_G`, `f_ref_BP`, `f_ref_RP` [gaia_flux] in `/sources` |

`error` is the 1σ uncertainty in the same unit. Zero points are those of `photometric_system`
(`"Gaia DR3"`).

## Time

`time` is a float64 number of days since `time_reference_jd`, a Julian date in `time_scale`:

- `time_scale` is `"TCB"` (Gaia's) or `"TDB"` (barycentric dynamical time, as in BJD_TDB). We
  convert TDB to TCB exactly (they differ by about 20 s).
- `time_reference_jd = 2455197.5` means days since 2010.0, the Gaia convention;
  `time_reference_jd = 0.0` means `time` is a plain (B)JD.
- Simulated times with no physical clock: declare `"TCB"` and 2455197.5.

## Bands and codes

`band` is an integer: 0 = G, 1 = BP, 2 = RP. `fov` (optional) is 1, 2, or −1 when unknown.
`transit_id` (optional) identifies a transit; `(source_id, transit_id, band)` then identifies a
measurement. Without it we number each star's rows in time order.

## Flags

`flag` (optional) is a 16-bit mask; 0 means good. **Do not flag the outliers you inject**: they
are part of the test. List them in `/truth_rows` of the truth file instead.

<!-- generated from file_schema: flag-bits -->
| bits | meaning | set by |
|---|---|---|
| 0 | the producer marks the row unusable; the clean-up drops it | producer (Gaia or the provider) |
| 1–7 | reserved for the producer's own reasons (DR4 flags map here) | producer |
| 8–15 | our quality cuts; rows are kept and flagged | our pipeline |
<!-- end generated -->

## What our clean-up does

After validation, every row gets one reason, the first that applies:

| code | reason | rule |
|---|---|---|
| 1 | `nonfinite` | `time`, `value` or `error` is NaN or infinite |
| 2 | `nonpositive_error` | `error` ≤ 0 |
| 3 | `nonpositive_flux` | the implied flux is ≤ 0: `value` ≤ 0 for `gaia_flux` and `flux_density_jy`, `value` ≤ −1 for `relative_flux` |
| 4 | `flagged_unusable` | flag bit 0 is set |
| 5 | `duplicate` | same `(source_id, transit_id, band)` as an earlier row, or same `(source_id, band, time)` when there is no `transit_id`; the first is kept |
| 6 | `same_time` | same `(source_id, band, time)` as another kept row under another `transit_id` (one transit read twice): the row of the smaller error is kept; applied by the reader, to clean files too |

Rows with a reason are dropped and recorded; stars left with no rows get an estimate with
`detected = False`. The validator prints how many rows each reason will drop.

## Frequencies

In truth and estimates files, νmax and Δν are in **µHz** (the columns may carry
`units = "uHz"`).

## The files

### Light curves (what you write)

<!-- generated from file_schema: lightcurves-exchange -->
#### lightcurves (exchange layout)

Light curves as any producer writes them: two flat tables, rows in any order.

Header (root attributes):

| attribute | kind | required | description |
|---|---|---|---|
| `file_kind` | string | yes | what the file holds; = lightcurves |
| `schema_version` | integer | yes | version of this contract; = 1 |
| `unit` | string | yes | unit of `value` and `error`; one of gaia_flux, vega_mag, ab_mag, flux_density_jy, relative_flux |
| `photometric_system` | string | yes | zero points used for magnitudes, e.g. "Gaia DR3" |
| `time_scale` | string | yes | time scale of `time`; one of TCB, TDB |
| `time_reference_jd` | float | yes | Julian date of t = 0 in `time_scale` (ours: 2455197.5; BJD: 0.0) |
| `producer` | string | yes | who or what wrote the file (name, code, version) |
| `gaia_release` | string | no | the Gaia data release the epochs come from; one of DR3, DR4 |
| `layout` | string | no | exchange (default) or clean; one of exchange, clean |
| `created` | string | no | ISO 8601 date and time of writing |

`/sources`: one row per star.

| column | kind | required | unit | description |
|---|---|---|---|---|
| `source_id` | integer | yes |  | star identity; unique |
| `ra` | float | yes | deg | right ascension, ICRS, in [0, 360) |
| `dec` | float | yes | deg | declination, ICRS, in [−90, 90] |
| `G` | float | no | mag | mean G magnitude, Gaia Vega system |
| `bp_rp` | float | no | mag | colour G_BP − G_RP |
| `parallax` | float | no | mas | parallax |
| `parallax_error` | float | no | mas | parallax uncertainty |
| `L` | float | no | Lsun | luminosity |
| `L_error` | float | no | Lsun | luminosity uncertainty |
| `Teff` | float | no | K | effective temperature |
| `Teff_error` | float | no | K | effective temperature uncertainty |
| `f_ref_G` | float | no | gaia_flux | reference flux in G; required when unit = relative_flux |
| `f_ref_BP` | float | no | gaia_flux | reference flux in BP; required when unit = relative_flux |
| `f_ref_RP` | float | no | gaia_flux | reference flux in RP; required when unit = relative_flux |

`/lightcurves`: one row per measurement, in any order.

| column | kind | required | unit | description |
|---|---|---|---|---|
| `source_id` | integer | yes |  | star of this row; must appear in /sources |
| `time` | float64 | yes | d | days since `time_reference_jd`, in `time_scale` |
| `value` | float | yes | (file unit) | measurement, in the file's `unit` |
| `error` | float | yes | (file unit) | 1σ uncertainty of `value` |
| `band` | integer | yes |  | 0 = G, 1 = BP, 2 = RP |
| `transit_id` | integer | no |  | transit identity; (source_id, transit_id, band) identifies a measurement |
| `fov` | integer | no |  | field of view: 1, 2, or −1 unknown |
| `psi` | float | no | rad | scan angle |
| `flag` | integer | no |  | bit mask; 0 = good (see flag bits) |
<!-- end generated -->

### Truth (what you keep until scoring)

`lightcurve_sha256` ties the truth to one light-curve file: the sha256 of its bytes
(`hashlib.sha256(open(path, "rb").read()).hexdigest()`). Any other parameter of your model is
welcome as an extra column; give it a `units` attribute.

<!-- generated from file_schema: truth -->
#### truth

The answers, written by whoever simulated the light curves; opened only to score.

Header (root attributes):

| attribute | kind | required | description |
|---|---|---|---|
| `file_kind` | string | yes | what the file holds; = truth |
| `schema_version` | integer | yes | version of this contract; = 1 |
| `lightcurve_sha256` | string | yes | sha256 of the light-curve file described |
| `lightcurve_file` | string | no | name of that file |
| `producer` | string | no | who or what wrote the file |

`/truth`: one row per star; extra columns allowed (give them a `units` attribute).

| column | kind | required | unit | description |
|---|---|---|---|---|
| `source_id` | integer | yes |  | star identity |
| `variability_class` | string | yes |  | solar_like, mode, constant (the model's classes); sinusoid, long_period (misspecification tests); or the producer's own label |
| `numax` | float | no | uHz | frequency of maximum power; NaN if not solar-like |
| `dnu` | float | no | uHz | large frequency separation; NaN if not solar-like |

`/truth_rows`: injected outliers (optional) (optional table).

| column | kind | required | unit | description |
|---|---|---|---|---|
| `row` | integer | yes |  | row index in /lightcurves of the light-curve file |
| `outlier_type` | string | no |  | the producer's label |
<!-- end generated -->

### Estimates (what we send back)

One row per star of your light-curve file.

<!-- generated from file_schema: estimates -->
#### estimates

Our results, one row per star of the light-curve file.

Header (root attributes):

| attribute | kind | required | description |
|---|---|---|---|
| `file_kind` | string | yes | what the file holds; = estimates |
| `schema_version` | integer | yes | version of this contract; = 1 |
| `lightcurve_sha256` | string | yes | sha256 of the light-curve file analysed |
| `pipeline_version` | string | yes | git hash of the pipeline |
| `lightcurve_file` | string | no | name of that file |

`/estimates`: one row per star; NaN where not measured.

| column | kind | required | unit | description |
|---|---|---|---|---|
| `source_id` | integer | yes |  | star identity |
| `detected` | bool | yes |  | solar-like oscillations detected |
| `log_bayes_factor` | float | yes |  | ln Bayes factor, oscillations vs none |
| `numax` | float | yes | uHz | numax posterior median |
| `numax_lo` | float | yes | uHz | numax 16th percentile |
| `numax_hi` | float | yes | uHz | numax 84th percentile |
| `dnu` | float | yes | uHz | dnu posterior median |
| `dnu_lo` | float | yes | uHz | dnu 16th percentile |
| `dnu_hi` | float | yes | uHz | dnu 84th percentile |
| `n_rows_used` | integer | yes |  | rows used after the clean-up |
<!-- end generated -->

### Clean light curves (our internal layout, for reference)

What we write after the clean-up: the same tables, grouped by star with `start`/`count`, sorted
by time, every row usable, in TCB days since 2010.0, with a record of what was dropped.

<!-- generated from file_schema: lightcurves-clean -->
#### lightcurves (clean layout)

Light curves after validation and clean-up: grouped by star, sorted by time, every row usable, time in TCB days since 2010.0.

Header (root attributes):

| attribute | kind | required | description |
|---|---|---|---|
| `file_kind` | string | yes | what the file holds; = lightcurves |
| `schema_version` | integer | yes | version of this contract; = 1 |
| `unit` | string | yes | unit of `value` and `error`; one of gaia_flux, vega_mag, ab_mag, flux_density_jy, relative_flux |
| `photometric_system` | string | yes | zero points used for magnitudes, e.g. "Gaia DR3" |
| `time_scale` | string | yes | time scale of `time`; one of TCB, TDB |
| `time_reference_jd` | float | yes | Julian date of t = 0 in `time_scale` (ours: 2455197.5; BJD: 0.0) |
| `producer` | string | yes | who or what wrote the file (name, code, version) |
| `gaia_release` | string | no | the Gaia data release the epochs come from; one of DR3, DR4 |
| `layout` | string | no | exchange (default) or clean; one of exchange, clean |
| `created` | string | no | ISO 8601 date and time of writing |
| `source_file` | string | yes | name of the exchange file cleaned |
| `source_sha256` | string | yes | sha256 of the exchange file |

`/sources`: one row per star with at least one usable row.

| column | kind | required | unit | description |
|---|---|---|---|---|
| `source_id` | integer | yes |  | star identity; unique |
| `ra` | float | yes | deg | right ascension, ICRS, in [0, 360) |
| `dec` | float | yes | deg | declination, ICRS, in [−90, 90] |
| `G` | float | no | mag | mean G magnitude, Gaia Vega system |
| `bp_rp` | float | no | mag | colour G_BP − G_RP |
| `parallax` | float | no | mas | parallax |
| `parallax_error` | float | no | mas | parallax uncertainty |
| `L` | float | no | Lsun | luminosity |
| `L_error` | float | no | Lsun | luminosity uncertainty |
| `Teff` | float | no | K | effective temperature |
| `Teff_error` | float | no | K | effective temperature uncertainty |
| `f_ref_G` | float | no | gaia_flux | reference flux in G; required when unit = relative_flux |
| `f_ref_BP` | float | no | gaia_flux | reference flux in BP; required when unit = relative_flux |
| `f_ref_RP` | float | no | gaia_flux | reference flux in RP; required when unit = relative_flux |
| `start` | integer | yes |  | first row of the star |
| `count` | integer | yes |  | number of rows of the star |

`/lightcurves`: rows of each star together, in /sources order, sorted by time.

| column | kind | required | unit | description |
|---|---|---|---|---|
| `source_id` | integer | yes |  | star of this row; must appear in /sources |
| `time` | float64 | yes | d | days since `time_reference_jd`, in `time_scale` |
| `value` | float | yes | (file unit) | measurement, in the file's `unit` |
| `error` | float | yes | (file unit) | 1σ uncertainty of `value` |
| `band` | integer | yes |  | 0 = G, 1 = BP, 2 = RP |
| `transit_id` | integer | yes |  | transit identity; (source_id, transit_id, band) identifies a measurement |
| `fov` | integer | yes |  | field of view: 1, 2, or −1 unknown |
| `psi` | float | yes | rad | scan angle |
| `flag` | integer | yes |  | bit mask; 0 = good (see flag bits) |
| `raw_row` | integer | yes |  | row index in /lightcurves of the exchange file |

`/cleaning`: rows of the exchange file the clean-up dropped.

| column | kind | required | unit | description |
|---|---|---|---|---|
| `row` | integer | yes |  | row index in /lightcurves of the exchange file |
| `reason` | integer | yes |  | why it was dropped (clean-up reason code) |

`/cleaning_sources`: stars of the exchange file left with no usable row.

| column | kind | required | unit | description |
|---|---|---|---|---|
| `source_id` | integer | yes |  | star identity |
<!-- end generated -->
