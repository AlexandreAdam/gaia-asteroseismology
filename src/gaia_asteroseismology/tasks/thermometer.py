"""The thermometer as tasks: each listed star's (ℓ, τ, [Fe/H]) and their covariance, the population fit's measurements
(T1.14c, T1.7, T1.17; audit B2; study 83).

* ``thermometer --sources S --list-file L --match M --dust D --metallicity V --zero-point Z --bc-grid B``: index i of
  N takes the stars i, i + N, … of S (the campaign's ``precut.npz``: DR4's rows, ``dr3_source_id``) and fits each with
  ``stars.thermometer.fit_star_metallicity``:

  - **G, BP, RP in DR3's system**: with ``--photometry P`` (study 105's ``photometry.npz``, decided 2026-12-02), every
    star's by its DR4 id, from the list, read from DR3, or bridged from DR4 for the new sources, each with its error
    (at least ``GAIA_MEAN_ERRORS``); without it, L's mean magnitudes (study 50's list), joined by the DR3 id, in the
    system the relations are calibrated on (``check_inputs``: DR4's passbands refused until their own are in, register
    B6, B7), each with ``GAIA_MEAN_ERRORS`` (Gaia's mean magnitudes at G < 13 are good to a few mmag; the floors,
    0.02–0.08 mag, dominate);
  - **J, H, K_s** from M (``infrared-match``'s ``match.npz`` on S: 2MASS through AllWISE), each with its own error, a
    band left out where 2MASS has none;
  - **the prior on A₀** from D (``dust-prior-summary``'s ``dust_prior.npz``, by DR4 id; flat where none);
  - **the parallax**, DR4's less the stated zero point Z [mas] (register C2);
  - **the variability** r in G from DR4's mean flux, its error and the number of CCD observations,
    r = 1.0857 √n σ_F / F [mag] (the 2MASS bands' single epochs: ``VARIABILITY``), 0 where they are missing;
  - **the spectra's labels** (``--labels``; thermometer v4, T1.23, 2026-12-03): with ``labels-cut``'s ``labels.npz``,
    every usable star's T_eff (σ 30 K) and [M/H] (σ 1.2 × reported, ≥ 0.03 dex) from the RVS and XP fits
    (``stars.spectral_labels``): T_eff taken from them alone, the photometry giving A₀ and L at each T_eff
    (``fit_star``'s ``teff_obs``); [M/H] before GSP-Spec. A star without usable labels keeps the photometric T_eff and the
    ladder below; a star the spectra put off the T_eff grid takes status 6;
  - **[Fe/H]**: DR4's GSP-Spec with its first 13 flags zero, its error half its 16th–84th percentile range inflated
    by its pull against APOGEE (else GALAH) in V (``metallicity-validation``'s summary; at least 1); else no
    measurement, and the fit is made at the population's mean and width (``FEH_PRIOR``, A47) so that (ℓ, τ) carry its
    spread, φ̂ recorded as missing. GSP-Phot is not used (decided 2026-12-02 by Alexandre: on DR4's band stars it
    reads 0.24 dex above GSP-Spec with 0.26 dex scatter, and piles at its grid's edge, +0.8; the ladder of 2026-11-24,
    T1.17 (a), took it after GSP-Spec).

  Writes ``thermometer_<i>.npz``: per star source_id, ℓ, τ (absolute log₁₀ T_eff), φ (the value used), ``feh_measured``
  (NaN where none), ``feh_source`` (0 none, 1 GSP-Spec, 3 the spectra's labels; 2, GSP-Phot, in files before 2026-12-02),
  ``teff_source`` (0 photometry, 1 the spectra) and ``teff_obs`` (v4), the 3 × 3 covariance, T_eff, A₀ and their errors,
  χ², the bands used and a status (0 fitted, 1 no K_s, 2 no parallax, 3 no Gaia photometry, 4 the fit failed, 5 no
  MARCS model at the star's log g and [Fe/H]: the most luminous giants, ``stars.thermometer.OffGrid``; 6 the T_eff
  posterior on the grid's end, 3 000 or 5 600 K, its values kept but the grid's, not the star's: a star hotter than a
  giant, ``fit_star``'s ``teff_at_grid_edge``; 2026-12-03). Every reader keeps status 0 only.
* ``thermometer-labels --sources S --match M --labels B --zero-point Z --bc-grid G`` (thermometer v5, T1.24,
  2026-12-04; study 123): no fit. Every star with usable labels (``spectral_labels.measurements``: T_eff, [M/H], A₀ from
  E(B − V), log g) takes ℓ from K_s and the parallax through MARCS's BC_K and A_K (``stars.label_luminosity``), the
  3 × 3 covariance propagated; G, BP, RP do not enter (the labels used them). The same shard as ``thermometer``'s
  (``teff`` = the spectra's, ``a0`` = the labels', ``chi2`` NaN, ``n_bands`` 1), and statuses 1 (no K_s), 2 (no
  parallax), 4 (no MARCS model within reach of the star's log g), 7 (no usable labels: contaminated, spiked or missing;
  out of T1). Index i of N takes stars i, i + N, …; all of them in one vectorised pass (~10⁶ stars a minute).
* ``thermometer-summary --from-stage S --from-count N``: the shards into ``thermometer.npz`` (sorted by source_id) and
  ``summary.json`` (counts by status and by [Fe/H] source; the median errors). It sets status 6 again from the stored
  T_eff (within ``EDGE_K`` of the grid's ends: ``edge_status``), so shards fitted before the status get it too. The population fit reads it through
  ``exponent_fit.measurements_from_thermometer``.

About 0.02 s a star on a laptop core once the model's tables for its log g and [Fe/H] are built (three fits: φ and
φ ± a step for the Jacobian; 0.4 s a table, ~0.03 tables a star in [Fe/H] order; 2026-12-03, a third of the cost
before), a few times more on rusty's cores. A run of it is checkpointed (``--checkpoint-minutes``): a
rerun after a time limit fits only the stars not yet fitted.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``ell``, ``tau``    ℓ, τ        log₁₀ L/L☉, log₁₀ T_eff
``feh``             φ           [Fe/H] [dex]
``cov``             C₃          covariance of (ℓ, τ, φ)
``rms_g``           r           the star's variability in G [mag]
``zero_point``      ZP          the parallax zero point stated [mas]
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B12, "The tasks"; the lab notebook (notes/lab_notebook),
Chapter A34, "The fit: temperature and extinction together"; PLAN T1.14c.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .registry import task

GAIA_MEAN_ERRORS = {"G": 0.003, "BP": 0.005, "RP": 0.005}     # mag: DR3's mean magnitudes at G < 13, generous
FEH_PRIOR = (-0.2, 0.3)          # the population's [Fe/H] mean and width (population_model's defaults; A47)
TWOMASS = {"J": ("wise_j_m_2mass", "wise_j_msig_2mass"), "H": ("wise_h_m_2mass", "wise_h_msig_2mass"),
           "Ks": ("wise_k_m_2mass", "wise_k_msig_2mass")}
STATUS = {"fitted": 0, "no_Ks": 1, "no_parallax": 2, "no_gaia": 3, "failed": 4, "off_grid": 5, "grid_edge": 6,
          "no_labels": 7}
EDGE_K = 30.0                  # K: a T_eff this close to the grid's ends is the grid's, not the star's (``grid_edge``)
SOURCES = {"none": 0, "gspspec": 1, "rvsxp": 3}   # 2 was GSP-Phot, dropped 2026-12-02; 3 the spectra's labels (v4)
TEFF_SOURCES = {"photometry": 0, "spectra": 1}       # where a star's T_eff came from (v4)


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def _by_id(ids, table: dict, key: str = "source_id") -> np.ndarray:
    """For each of ``ids``, its row in ``table`` (−1 if absent)."""
    ref = np.asarray(table[key], np.int64)
    order = np.argsort(ref)
    pos = np.clip(np.searchsorted(ref[order], ids), 0, max(ref.size - 1, 0))
    found = ref.size > 0
    hit = found & (ref[order][pos] == ids) if found else np.zeros(len(ids), bool)
    return np.where(hit, order[pos], -1)


def inflation(summary: dict | None) -> dict:
    """GSP-Spec's [Fe/H] error inflation: its overall pull against APOGEE (else GALAH), at least 1; 1 without V."""
    out = {}
    for name in ("mh_gspspec_clean",):
        pull = np.nan
        against = ((summary or {}).get("sources", {}).get(name, {}) or {}).get("against", {})
        for survey in ("apogee", "galah"):
            if survey in against and np.isfinite(against[survey]["all"].get("pull", np.nan)):
                pull = against[survey]["all"]["pull"]
                break
        out[name] = max(1.0, float(pull)) if np.isfinite(pull) else 1.0
    return out


def metallicity_ladder(cols: dict, inflate: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(φ̂, σ_φ̂, source) per star (module docstring): clean GSP-Spec, else NaN and source 0 (the population's prior)."""
    from .metallicity import clean_gspspec
    n = len(cols["source_id"])
    feh, err, src = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, int)
    if "mh_gspspec" in cols:
        m = np.asarray(cols["mh_gspspec"], float)
        e = 0.5 * (np.asarray(cols["mh_gspspec_upper"], float) - np.asarray(cols["mh_gspspec_lower"], float))
        ok = np.isfinite(m) & np.isfinite(e) & (e > 0) & clean_gspspec(cols["flags_gspspec"])
        feh[ok], err[ok], src[ok] = m[ok], e[ok] * inflate["mh_gspspec_clean"], SOURCES["gspspec"]
    return feh, err, src


def variability_rms(cols: dict) -> np.ndarray:
    """r = 1.0857 √n σ_F / F [mag] from DR4's mean G flux (module docstring); 0 where the columns are missing."""
    names = ("phot_g_mean_flux", "phot_g_mean_flux_error", "phot_g_n_obs")
    if not all(k in cols for k in names):
        return np.zeros(len(cols["source_id"]))
    f, e, n = (np.asarray(cols[k], float) for k in names)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = 1.0857 * np.sqrt(n) * e / f
    return np.where(np.isfinite(r) & (r > 0), r, 0.0)


_WORKER_MODEL = None            # each worker process's photometric model (``_fit_chunk``), built once


def _fit_chunk(args):
    """Fit one chunk of prepared stars (``_prepare``'s tuples) in this process; returns (j, status, values) per star.
    Runs in the task's own process (one worker) or in a pool's (``workers``): the model is built once a process."""
    global _WORKER_MODEL
    from ..stars import thermometer as th
    from ..stars.synthetic_photometry import SyntheticPhotometry
    bc_grid, stars = args
    if _WORKER_MODEL is None:
        _WORKER_MODEL = th.PhotometricModel(SyntheticPhotometry(bc_grid or None))
    out = []
    for j, sid, mags, errs, plx, plx_err, prior, feh, err, rms, *spectra in stars:
        teff_obs = {"teff_obs": spectra[0], "teff_obs_sd": spectra[1]} if spectra and np.isfinite(spectra[0]) else {}
        try:
            r = th.fit_star_metallicity(_WORKER_MODEL, mags, errs, plx, plx_err, feh, err,
                                        th.ExtinctionPrior(*prior) if prior else th.ExtinctionPrior(), rms_g=rms,
                                        photometric_system="Gaia DR3", zero_point_applied=True, **teff_obs)
        except th.OffGrid:
            out.append((j, STATUS["off_grid"], None))
            continue
        except Exception as error:                     # noqa: BLE001 (one star's failure must not stop the shard)
            print(f"star {sid}: {error!r:.160}", flush=True)
            out.append((j, STATUS["failed"], None))
            continue
        f = r.fit
        status = STATUS["grid_edge"] if "teff_at_grid_edge" in f.flags else STATUS["fitted"]
        out.append((j, status, (*r.mean, r.cov, f.teff, f.teff_sd, f.a0, f.a0_sd, f.chi2, f.n_bands)))
    return out


@task("thermometer")
def thermometer(ctx, sources: str = "", list_file: str = "", match: str = "", dust: str = "", metallicity: str = "",
                zero_point: str = "", bc_grid: str = "", photometry: str = "", workers: int = 1,
                chunk: int = 2000, checkpoint_minutes: float = 5.0, labels: str = ""):
    """This index's stars through the thermometer (module docstring). ``workers`` > 1: the fits in a pool of that many
    processes (a whole node's cores, 2026-12-03), each taking ``chunk`` stars of the [Fe/H] order at a time (so its
    table cache keeps hitting); the output is the same as one worker's. Every ``checkpoint_minutes`` the stars fitted
    so far go to ``thermometer_<i>.checkpoint.npz``, one file rewritten in place; a rerun of the index (after a time
    limit) starts from it and fits only the rest (2026-12-03: v3's first nodes ran past 1 h with nothing written).
    ``labels``: the RVS and XP spectra's labels (``labels-cut``'s ``labels.npz``, by DR4 id; thermometer v4, T1.23):
    each usable star's T_eff and [M/H] from them (``stars.spectral_labels``), the photometry giving A₀ and L."""
    if not sources or not list_file or not match or zero_point == "":
        raise ValueError("thermometer needs --sources, --list-file, --match and --zero-point (register C2)")
    if workers < 1 or chunk < 1 or checkpoint_minutes <= 0:
        raise ValueError("--workers and --chunk must be ≥ 1, --checkpoint-minutes > 0")

    def load(p, keys=None):
        with np.load(_path(ctx, p), allow_pickle=False) as f:
            return {k: f[k] for k in (keys or f.files)}
    cols = load(sources)
    n_all = len(cols["source_id"])
    mine = np.arange(ctx.index, n_all, ctx.count)
    cols = {k: np.asarray(v)[mine] for k, v in cols.items()}
    sid = np.asarray(cols["source_id"], np.int64)
    if photometry:                                   # every star's DR3-system G, BP, RP by DR4 id (study 105)
        dr3 = load(photometry)
        i3 = _by_id(sid, dr3)
    else:                                            # study 50's list by DR3 id
        dr3 = load(list_file, ("source_id", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"))
        i3 = _by_id(np.asarray(cols["dr3_source_id"], np.int64), dr3)
    mt = load(match)
    im = _by_id(sid, mt)
    du = load(dust) if dust else None
    idu = _by_id(sid, du) if du is not None else np.full(sid.size, -1)
    summary = json.loads(_path(ctx, metallicity).read_text()) if metallicity else None
    feh_m, feh_e, feh_src = metallicity_ladder(cols, inflation(summary))
    t_obs, t_sd = np.full(sid.size, np.nan), np.full(sid.size, np.nan)
    if labels:                                       # v4: the spectra's T_eff and [M/H] first (``spectral_labels``)
        from ..stars.spectral_labels import measurements
        lab = load(labels)
        il = _by_id(sid, lab)
        meas = measurements({k: np.asarray(v)[np.maximum(il, 0)] for k, v in lab.items() if k != "source_id"})
        use = (il >= 0) & meas["usable"]
        t_obs[use], t_sd[use] = meas["teff"][use], meas["teff_sd"][use]
        feh_m, feh_e = np.where(use, meas["mh"], feh_m), np.where(use, meas["mh_sd"], feh_e)
        feh_src = np.where(use, SOURCES["rvsxp"], feh_src)
    rms = variability_rms(cols)
    zp = float(zero_point)
    n = sid.size
    out = {"source_id": sid, "ell": np.full(n, np.nan), "tau": np.full(n, np.nan), "feh": np.full(n, np.nan),
           "feh_measured": feh_m, "feh_source": feh_src, "cov": np.full((n, 3, 3), np.nan),
           "teff": np.full(n, np.nan), "teff_sd": np.full(n, np.nan), "a0": np.full(n, np.nan),
           "a0_sd": np.full(n, np.nan), "chi2": np.full(n, np.nan), "n_bands": np.zeros(n, int),
           "status": np.zeros(n, int), "teff_obs": t_obs,
           "teff_source": np.where(np.isfinite(t_obs), TEFF_SOURCES["spectra"], TEFF_SOURCES["photometry"])}
    feh_used = np.where(feh_src > 0, feh_m, FEH_PRIOR[0])
    ready = []
    for j in np.argsort(feh_used, kind="stable"):    # by [Fe/H]: the model's tables reused (``PhotometricModel.tables``)
        mags, errs = {}, {}
        if i3[j] >= 0:
            for band, col in (("G", "phot_g_mean_mag"), ("BP", "phot_bp_mean_mag"), ("RP", "phot_rp_mean_mag")):
                v = float(dr3[col][i3[j]])
                if np.isfinite(v):
                    e = float(dr3[f"{col}_error"][i3[j]]) if f"{col}_error" in dr3 else np.nan
                    mags[band], errs[band] = v, max(GAIA_MEAN_ERRORS[band], e) if np.isfinite(e) else \
                        GAIA_MEAN_ERRORS[band]
        if im[j] >= 0:
            for band, (mc, ec) in TWOMASS.items():
                v, e = float(mt[mc][im[j]]), float(mt[ec][im[j]])
                if np.isfinite(v) and np.isfinite(e) and e > 0:
                    mags[band], errs[band] = v, e
        plx = float(cols["parallax"][j]) - zp
        plx_err = float(cols["parallax_error"][j])
        if not {"G", "BP", "RP"} & set(mags):
            out["status"][j] = STATUS["no_gaia"]
            continue
        if "Ks" not in mags:
            out["status"][j] = STATUS["no_Ks"]
            continue
        if not (np.isfinite(plx) and plx > 0 and np.isfinite(plx_err)):
            out["status"][j] = STATUS["no_parallax"]
            continue
        prior = None
        if idu[j] >= 0 and np.isfinite(du["mean"][idu[j]]) and np.isfinite(du["sd"][idu[j]]):
            prior = (float(du["mean"][idu[j]]), float(du["sd"][idu[j]]))
        feh, err = (feh_m[j], feh_e[j]) if feh_src[j] else FEH_PRIOR
        if np.isfinite(t_obs[j]) and not 3000.0 <= t_obs[j] <= 5600.0:     # the spectra put it off the grid: no giant
            out["status"][j] = STATUS["grid_edge"]
            continue
        ready.append((int(j), int(sid[j]), mags, errs, plx, plx_err, prior, float(feh), float(err), float(rms[j]),
                      float(t_obs[j]), float(t_sd[j])))
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ctx.output_dir / f"thermometer_{ctx.index:04d}.checkpoint.npz"
    done = np.zeros(n, bool)
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as f:
            if np.array_equal(f["source_id"], sid) and set(out) <= set(f.files):
                done = np.asarray(f["done"], bool)
                for k in out:
                    out[k][done] = f[k][done]
                print(f"checkpoint: {int(done.sum())} of {n} stars fitted before, kept", flush=True)
            else:
                print("checkpoint: another star list, ignored", flush=True)
    ready = [r for r in ready if not done[r[0]]]
    grid = str(_path(ctx, bc_grid)) if bc_grid else ""
    chunks = [(grid, ready[i:i + chunk]) for i in range(0, len(ready), chunk)]

    def save_checkpoint():
        tmp = checkpoint.with_name(checkpoint.name.replace(".npz", ".part.npz"))
        np.savez(tmp, **out, done=done)
        tmp.replace(checkpoint)

    def collect(results):
        last = time.monotonic()
        for k, part in enumerate(results, 1):
            for j, status, values in part:
                done[j] = True
                out["status"][j] = status
                if values is None:
                    continue
                ell, tau, feh, cov, teff, teff_sd, a0, a0_sd, chi2, n_bands = values
                out["ell"][j], out["tau"][j], out["feh"][j], out["cov"][j] = ell, tau, feh, cov
                out["teff"][j], out["teff_sd"][j], out["a0"][j], out["a0_sd"][j] = teff, teff_sd, a0, a0_sd
                out["chi2"][j], out["n_bands"][j] = chi2, n_bands
            if time.monotonic() - last > 60 * checkpoint_minutes:
                save_checkpoint()
                last = time.monotonic()
                print(f"checkpoint: chunk {k} of {len(chunks)}, {int(done.sum())} of {n} stars", flush=True)

    if workers == 1:
        collect(_fit_chunk(c) for c in chunks)
    else:
        from multiprocessing import get_context
        with get_context("spawn").Pool(min(workers, max(len(chunks), 1))) as pool:
            collect(pool.imap_unordered(_fit_chunk, chunks, chunksize=1))
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    part = ctx.output_dir / f"thermometer_{ctx.index:04d}.part.npz"
    np.savez(part, **out)
    part.replace(ctx.output_dir / f"thermometer_{ctx.index:04d}.npz")
    checkpoint.unlink(missing_ok=True)
    return {"stars": int(n), "workers": int(workers), **{k: int(np.sum(out["status"] == v)) for k, v in STATUS.items()}}


@task("thermometer-labels")
def thermometer_labels(ctx, sources: str = "", match: str = "", labels: str = "", zero_point: str = "",
                       bc_grid: str = ""):
    """This index's stars, ℓ from K_s and the parallax given the spectra's labels (module docstring)."""
    from ..stars import label_luminosity as ll
    from ..stars.spectral_labels import measurements
    from ..stars.synthetic_photometry import SyntheticPhotometry
    if not sources or not match or not labels or zero_point == "":
        raise ValueError("thermometer-labels needs --sources, --match, --labels and --zero-point (register C2)")

    def load(p):
        with np.load(_path(ctx, p), allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    cols = load(sources)
    mine = np.arange(ctx.index, len(cols["source_id"]), ctx.count)
    cols = {k: np.asarray(v)[mine] for k, v in cols.items()}
    sid = np.asarray(cols["source_id"], np.int64)
    n = sid.size
    lab = load(labels)
    il = _by_id(sid, lab)
    meas = measurements({k: np.asarray(v)[np.maximum(il, 0)] for k, v in lab.items() if k != "source_id"})
    usable = (il >= 0) & meas["usable_a0"]
    mt = load(match)
    im = _by_id(sid, mt)
    ks_col, ks_err_col = TWOMASS["Ks"]
    ks = np.where(im >= 0, np.asarray(mt[ks_col], float)[np.maximum(im, 0)], np.nan)
    ks_sd = np.where(im >= 0, np.asarray(mt[ks_err_col], float)[np.maximum(im, 0)], np.nan)
    plx = np.asarray(cols["parallax"], float) - float(zero_point)
    plx_sd = np.asarray(cols["parallax_error"], float)
    status = np.full(n, STATUS["fitted"])
    status[~(np.isfinite(plx) & (plx > 0) & np.isfinite(plx_sd))] = STATUS["no_parallax"]
    status[~(np.isfinite(ks) & np.isfinite(ks_sd) & (ks_sd > 0))] = STATUS["no_Ks"]
    status[~usable] = STATUS["no_labels"]
    go = status == STATUS["fitted"]
    out = {"source_id": sid, "ell": np.full(n, np.nan), "tau": np.full(n, np.nan), "feh": np.full(n, np.nan),
           "feh_measured": np.where(usable, meas["mh"], np.nan),
           "feh_source": np.where(usable, SOURCES["rvsxp"], SOURCES["none"]), "cov": np.full((n, 3, 3), np.nan),
           "teff": np.where(usable, meas["teff"], np.nan), "teff_sd": np.where(usable, meas["teff_sd"], np.nan),
           "a0": np.where(usable, meas["a0"], np.nan), "a0_sd": np.where(usable, meas["a0_sd"], np.nan),
           "chi2": np.full(n, np.nan), "n_bands": np.where(go, 1, 0), "status": status,
           "teff_obs": np.where(usable, meas["teff"], np.nan),
           "teff_source": np.where(usable, TEFF_SOURCES["spectra"], TEFF_SOURCES["photometry"]),
           "filled": np.zeros(n, bool)}
    if go.any():
        r = ll.luminosity(SyntheticPhotometry(str(_path(ctx, bc_grid)) if bc_grid else None),
                          teff=meas["teff"][go], teff_sd=meas["teff_sd"][go], a0=meas["a0"][go],
                          a0_sd=meas["a0_sd"][go], logg=meas["logg"][go], feh=meas["mh"][go],
                          feh_sd=meas["mh_sd"][go], ks=ks[go], ks_sd=ks_sd[go], parallax=plx[go],
                          parallax_sd=plx_sd[go], rms_g=variability_rms(cols)[go])
        idx = np.flatnonzero(go)
        out["ell"][idx], out["tau"][idx], out["feh"][idx], out["cov"][idx] = r["ell"], r["tau"], r["feh"], r["cov"]
        out["filled"][idx] = r["filled"]
        bad = idx[~np.isfinite(r["ell"])]
        out["status"][bad] = STATUS["failed"]
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    part = ctx.output_dir / f"thermometer_{ctx.index:04d}.part.npz"
    np.savez(part, **out)
    part.replace(ctx.output_dir / f"thermometer_{ctx.index:04d}.npz")
    return {"stars": int(n), "filled": int(out["filled"].sum()),
            **{k: int(np.sum(out["status"] == v)) for k, v in STATUS.items()}}


def edge_status(status, teff) -> np.ndarray:
    """``status`` with the fitted stars whose T_eff lies within ``EDGE_K`` of the grid's ends set to ``grid_edge``: a
    star hotter (or cooler) than the grid fits its last node, and its T_eff, ℓ and errors are the grid's, not its own
    (2026-12-03: 24 849 of v1's 2.74 × 10⁶ fitted stars at 5 600 K, GSP-Phot's T_eff 6 400–17 000 K for them). The rule
    a shard's own flag (``teff_at_grid_edge``) also applies, read from the stored T_eff, for shards made before."""
    from ..stars.thermometer import TEFF_GRID
    status = np.array(status, copy=True)
    teff = np.asarray(teff, float)
    edge = (teff >= TEFF_GRID[-1] - EDGE_K) | (teff <= TEFF_GRID[0] + EDGE_K)
    status[(status == STATUS["fitted"]) & edge] = STATUS["grid_edge"]
    return status


@task("thermometer-summary")
def thermometer_summary(ctx, from_stage: str = "thermometer", from_count: int = 0):
    """The shards into one file (module docstring)."""
    from .runner import missing_indices
    if from_count < 1:
        raise ValueError("thermometer-summary needs --from-count")
    missing = missing_indices(ctx.output_root, from_stage, from_count)
    if missing:
        raise RuntimeError(f"stage {from_stage}: indices {missing} are not done")
    parts = [dict(np.load(ctx.stage_dir(from_stage) / f"thermometer_{i:04d}.npz")) for i in range(from_count)]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["status"] = edge_status(out["status"], out["teff"])   # shards fitted before the status existed
    order = np.argsort(out["source_id"])
    out = {k: v[order] for k, v in out.items()}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "thermometer.npz", **out)
    ok = out["status"] == STATUS["fitted"]
    summary = {"stars": int(out["source_id"].size),
               "status": {k: int(np.sum(out["status"] == v)) for k, v in STATUS.items()},
               "feh_source": {k: int(np.sum(out["feh_source"][ok] == v)) for k, v in SOURCES.items()},
               **({"teff_source": {k: int(np.sum(out["teff_source"][ok] == v)) for k, v in TEFF_SOURCES.items()}}
                  if "teff_source" in out else {}),
               "median_sigma_ell": float(np.nanmedian(np.sqrt(out["cov"][ok, 0, 0]))) if ok.any() else None,
               "median_sigma_tau": float(np.nanmedian(np.sqrt(out["cov"][ok, 1, 1]))) if ok.any() else None}
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return summary["status"]
