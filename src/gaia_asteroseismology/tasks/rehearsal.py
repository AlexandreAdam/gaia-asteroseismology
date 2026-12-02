"""The full rehearsal's own tasks: the simulated survey and the population fit on the per-star stage's output (study 66;
lab notebook A49; PLAN T1.14f).

* ``rehearsal-survey --n-stars N``: N giants from the population model (``population_model.default_population``: T1's
  luminosities, metallicity and the mass's dependence on it, an LSP in a share of them, the textbook relations), their
  nested-template light curves on DR4's sampling (an epoch library, G only, the calibrated preset's systematics, a planted
  jitter ``jitter``) through the simulator (``validation.self_challenge``). Writes ``lightcurves.h5`` (the clean
  light-curve file the per-star stage reads), ``truth.npz`` (per star: source_id, the true m, l, τ, [Fe/H] and
  (log νmax, log Δν), the measured l̂, τ̂, m̂ (NaN: no anchor), [Fe/H]^, and the LSP's rms, 0 for none), ``instrument.npz``
  (the planted instrument as the per-star stage takes it) and ``survey.json`` (the population's true θ). With ``--t1``
  (audit B3c) the survey is T1's: the population's ``t1_list`` and ``large_amplitudes`` (the December list's luminosity
  function over 2.2–4.0, each star's G and parallax quality from a list star of its luminosity, its own (ℓ̂, τ̂, φ̂)
  errors, T1's share of large-amplitude stars, their amplitude ∝ νmax^b, b = ``large_amplitude_slope``), and only the
  stars passing T1's cut on measured values (``amortized.domain.T1``: log L̂, T̂_eff, G, G rows, and ŝ_G from the rows,
  ``t1_cut``) are written; ``truth.npz`` adds each star's covariance ``R_obs``, G, parallax S/N, ŝ_G and rows, and
  ``survey.json`` the cut's counts. ``population-fit`` then reads ``R_obs`` and, with ``--domain t1``, the cut.
  With ``--dr4-files`` (the rehearsal v1, study 66 v1; PLAN T1.21) the survey is written as DR4 will serve it, for
  study 83's chain to read: T1's population (no cut here: the chain cuts with the fitted instrument), its light curves
  from the donors' richer spectra and LSPs when ``--spectra`` (study 77's input) and ``--lsp-donors`` (study 78's)
  are given (``simulation.richer_truths``, with the shares ``--shares`` of template, N and P), the planted instrument
  of the quiet stars (``quiet_stars.PlantedInstrument``: drift and jitter added to the giants' rows; the bad epochs
  kept) and ``--n-quiet`` quiet stars under it; raw DataLink batches ``epochs/list`` and ``epochs/quiet``
  (``batch_<k>.zip``, ``--per-file`` stars each, study 82's layout), ``sources.npz`` and ``quiet_sources.npz``
  (gaia_source's columns), ``scan_law.npz`` (DR4's commanded scan law), ``thermometer.npz`` (the measured (ℓ̂, τ̂,
  φ̂) and covariances in the thermometer's format, its stand-in) and ``truth.npz`` with each star's spectrum kind,
  its LSP's origin, its planted jitter and ``held_out``, the stars on the network's test lune (``sky_split_of``):
  exactly ``--held-out-share`` of the stars are drawn there (0.1), the rest on the training sky (the library's mix
  ``"train:0.9,test:0.1"``; the simulator's default, the training sky alone, would hold none out).
* ``population-predictive --stars S --fit F``: the held-out predictive check (``population_inference.predictive``) of
  ``population-fit --hold-out``'s fit on the stars it left out.
* ``population-fit --stars S --truth T``: the population fit (``population_inference.exponent_fit``) on the per-star
  stage's merged file S (each star in the form the stage stored: its grid cells, or NPE-IS's weighted draws, at most
  ``--max-draws`` a star, ``exponent_fit.draws_from_stage``; a file may mix them; stars the stage flagged, k̂ above
  its threshold, are left out: the fallback ladder retries them first, ``star-stage --fallback-from``) with T's
  measurements, and the same fit on the true (log νmax, log Δν) beside it; writes ``fit.json``: both fits, the
  truth, each parameter's pull, and per star the stage's νmax against the truth (with and without an LSP). With ``--measurements M`` (``thermometer-summary``'s
  ``thermometer.npz``; audit B2), the measurements are M's instead, each star's (l̂, τ̂, φ̂) with its own covariance
  (``exponent_fit.measurements_from_thermometer``), and T is optional (real data have none). Every star left out is
  counted in ``fit.json`` by why: the stage's status (failed, short, flagged), no thermometer row, the thermometer's
  status; ``forms`` counts the stars by form, ``rungs`` the stars used by the fallback ladder's rung they came from.
  With ``--g-bin k/n``, the fit on the k-th of n equal-count bins of those stars in G (1 the brightest): the S/N-split
  check, the bins' laws compared (lab notebook A49; the cut is on G, which leaves the law's
  likelihood unbiased, not on S/N, which would select on νmax through the amplitude).
  With ``--domain D`` (``amortized.domain.DOMAINS``: ``t1``), D's cut on the measured (l̂, τ̂), log L and T_eff, is
  applied (the stars outside counted, ``outside_domain``) and its probability enters the fit (``Survey.box``; audit
  B3): a cut on measured values lets errors carry stars in across its edges, and the fit must know where it was.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``n_stars``         N           the survey's giants
``jitter``          j           the planted jitter [relative flux]
``lsp_fraction``    —           the share of giants with an LSP
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A49, "The full rehearsal"; PLAN T1.14f.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .registry import task


def survey_population(lsp_fraction: float = 0.4, t1: bool = False, large_amplitude_slope: float = -0.71):
    from ..population_inference.population_model import default_population
    return default_population(template=True, log_l_range=(2.5, 3.7), anchor_fraction=0.05, metallicity=True,
                              lsp_fraction=lsp_fraction, t1_list=t1, large_amplitudes=t1,
                              large_amplitude_slope=large_amplitude_slope)


def t1_cut(lcf, jitter: float, domain) -> dict:
    """Each star's measured quantities and T1's cut on them (module docstring): log L̂, T̂_eff, G, the number of G rows
    and ŝ_G (``dr4_campaign.excess_scale``, the pilot's, with the planted jitter); ``keep`` and the counts of each reason
    (a star counted under its first failed cut)."""
    from .dr4_campaign import excess_scale
    n = len(lcf.sources)
    out = {k: np.zeros(n) for k in ("L", "Teff", "G", "n_g", "scale")}
    for j, (lc, src) in enumerate(zip(lcf.lightcurves, lcf.sources, strict=True)):
        g = lc.in_band("G")
        out["L"][j], out["Teff"][j], out["G"][j], out["n_g"][j] = np.log10(src.L), src.Teff, src.G, len(g)
        if len(g):
            r = g.to("relative_flux")
            out["scale"][j] = excess_scale(r.value, r.error, jitter)[0]
        else:
            out["scale"][j] = np.nan
    cuts = (("luminosity", (out["L"] >= domain.log_l[0]) & (out["L"] <= domain.log_l[1])),
            ("teff", (out["Teff"] >= domain.teff[0]) & (out["Teff"] <= domain.teff[1])),
            ("g", (out["G"] >= domain.g[0]) & (out["G"] <= domain.g[1])),
            ("rows", out["n_g"] >= domain.min_rows), ("scale", out["scale"] <= domain.max_scale))
    keep, reasons = np.ones(n, bool), {}
    for name, ok in cuts:
        reasons[name] = int(np.sum(keep & ~ok))
        keep &= ok
    return {**out, "keep": keep, "reasons": reasons}


def sky_split_of(ra, dec, split_seed: int = 2026) -> np.ndarray:
    """Each position's split of the epoch library's sky (0 train, 1 validation, 2 test: the network's lunes)."""
    from ..coordinates import radec_to_ecliptic_unit_vector
    from ..simulation.epoch_library import sky_split
    u = np.atleast_2d(radec_to_ecliptic_unit_vector(np.asarray(ra, float), np.asarray(dec, float)))
    return sky_split(np.rad2deg(np.arctan2(u[:, 1], u[:, 0])) % 360.0, split_seed)


def datalink_product(columns: dict) -> bytes:
    """A DataLink EPOCH_PHOTOMETRY product (a zip holding one VOTable) of DR4 epoch columns, as the archive serves."""
    import io
    import zipfile

    from astropy.table import Table
    vot, out = io.BytesIO(), io.BytesIO()
    Table({k: np.asarray(v) for k, v in columns.items()}).write(vot, format="votable")
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("EPOCH_PHOTOMETRY.xml", vot.getvalue())
    return out.getvalue()


def write_raw_batches(rows: dict, ids, directory: Path, per_file: int, rng) -> int:
    """Exchange rows (one per band and transit) as raw DR4 batches under ``directory``, as study 82's fetch writes them
    (``gaia_archive.fetch_raw_epochs``: ``batch_<k>.zip``, a manifest, one DataLink call a batch). Returns the
    batches."""
    from ..observations.gaia_archive import fetch_raw_epochs
    from ..simulation.dr4_files import dr4_epoch_columns
    cols = dr4_epoch_columns({k: np.asarray(v) for k, v in rows.items()}, rng)
    order = np.argsort(cols["source_id"], kind="stable")
    cols = {k: np.asarray(v)[order] for k, v in cols.items()}
    sid = cols["source_id"]

    def load(q):
        q = np.asarray(q, np.int64)                    # a call's ids: a run of the sorted ids
        lo, hi = np.searchsorted(sid, q.min()), np.searchsorted(sid, q.max(), "right")
        take = lo + np.flatnonzero(np.isin(sid[lo:hi], q))
        return datalink_product({k: v[take] for k, v in cols.items()})
    return len(fetch_raw_epochs(ids, directory, per_call=per_file, per_file=per_file, load=load, wait=0))


def planted_noise(rows: dict, sources: dict, instrument, rng) -> tuple[dict, np.ndarray]:
    """The giants' rows with the planted instrument added as on the quiet stars (``quiet_stars.PlantedInstrument``):
    the drift d(t) and a jitter j(û, G, BP − RP) in relative flux, times each star's reference flux at its G. Returns
    the rows and each source's jitter."""
    from ..observations.photometric_systems import GAIA_DR3, Band
    ra, dec = np.deg2rad(np.asarray(sources["ra"], float)), np.deg2rad(np.asarray(sources["dec"], float))
    u = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)
    G = np.asarray(sources["G"], float)
    j = instrument.jitter(u, G, np.asarray(sources["bp_rp"], float))
    index = {int(s): i for i, s in enumerate(sources["source_id"])}
    star = np.array([index[int(s)] for s in rows["source_id"]])
    f_ref = 10 ** (-0.4 * (G[star] - GAIA_DR3.zero_point(Band.G)))
    t = np.asarray(rows["time"], float)
    out = dict(rows)
    g = np.asarray(rows["band"]) == 0
    add = f_ref * (instrument.drift_at(t) + j[star] * rng.standard_normal(t.size))
    out["value"] = np.where(g, np.asarray(rows["value"], float) + add, rows["value"])
    return out, j


def gaia_like_ids(sources: dict, rows: dict, truth: dict) -> tuple[dict, dict, dict]:
    """The simulator's giants renamed as Gaia names its sources: their HEALPix level-12 pixel × 2³⁵ plus a running
    number, so that every step that reads a star's sky position from its source_id (the fitted instrument's sky term,
    ``InstrumentFit.jitter``) finds its own (the simulator's 3 000 000 + j all decode to pixel 0). The same renaming in
    the sources, the rows and the truth."""
    from ..simulation.quiet_stars import SOURCE_ID_PER_LEVEL12, level12_pixel
    ra, dec = np.deg2rad(np.asarray(sources["ra"], float)), np.deg2rad(np.asarray(sources["dec"], float))
    u = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)
    old = np.asarray(sources["source_id"], np.int64)
    new = level12_pixel(u) * SOURCE_ID_PER_LEVEL12 + 1 + np.arange(old.size)
    rename = dict(zip(old.tolist(), new.tolist(), strict=True))

    def renamed(table: dict) -> dict:
        out = dict(table)
        out["source_id"] = np.array([rename[int(i)] for i in np.asarray(table["source_id"])], np.int64)
        return out
    return renamed(sources), renamed(rows), renamed(truth)


def quiet_survey(n: int, library, instrument, rng) -> tuple[dict, dict]:
    """n quiet stars (``quiet_stars.draw_quiet_stars``) as exchange rows (G only) and gaia_source columns."""
    from ..observations.photometric_systems import GAIA_DR3, Band
    from ..simulation.dr4_files import encode_transit_id
    from ..simulation.quiet_stars import draw_quiet_stars
    arrays, truth = draw_quiet_stars(n, library, instrument, rng)
    flux = 10 ** (-0.4 * (arrays["G"] - GAIA_DR3.zero_point(Band.G)))
    k, i = np.nonzero(arrays["mask"])
    t = arrays["t"][k, i]
    fov = rng.integers(1, 3, t.size)
    rows = {"source_id": arrays["source_id"][k], "band": np.zeros(t.size, int), "time": t, "fov": fov,
            "transit_id": encode_transit_id(t, fov, rng), "flag": np.zeros(t.size, int),
            "value": arrays["y"][k, i] * flux[k], "error": arrays["sigma"][k, i] * flux[k]}
    u = truth["u"]
    gaia = {"source_id": arrays["source_id"], "ra": np.rad2deg(np.arctan2(u[:, 1], u[:, 0])) % 360,
            "dec": np.rad2deg(np.arcsin(u[:, 2])), "phot_g_mean_mag": arrays["G"], "bp_rp": arrays["bp_rp"]}
    return rows, gaia


def richer(pop, spectra: str, lsp_donors: str, shares: str, ogle_share: float, ctx):
    """The population with the donors' spectra and LSPs (``simulation.richer_truths``), or ``pop`` without
    ``spectra``."""
    if not spectra:
        return pop
    from ..simulation.richer_truths import RicherPopulation, TruthLibrary
    lib = TruthLibrary.from_npz(_path(ctx, spectra), _path(ctx, lsp_donors) if lsp_donors else None)
    return RicherPopulation(pop, lib, tuple(float(x) for x in shares.split(",")), ogle_share if lsp_donors else 0.0)


@task("rehearsal-survey")
def rehearsal_survey(ctx, n_stars: int = 400, seed: int = 66, jitter: float = 1e-3, lsp_fraction: float = 0.4,
                     n_positions: int = 2000, t1: bool = False, large_amplitude_slope: float = -0.71,
                     spectra: str = "", lsp_donors: str = "", shares: str = "0.2,0.6,0.2", ogle_share: float = 0.75,
                     dr4_files: bool = False, n_quiet: int = 30_000, per_file: int = 1000,
                     held_out_share: float = 0.1):
    """The survey of the module docstring."""
    if dr4_files:
        return _dr4_survey(ctx, n_stars, seed, lsp_fraction, n_positions, large_amplitude_slope, spectra, lsp_donors,
                           shares, ogle_share, n_quiet, per_file, held_out_share)
    from ..observations.hdf5_files import gather_stars, read_lightcurves, write_clean
    from ..population_inference import exponent_fit as ef
    from ..population_inference.scaling_relations import LOG_TEFF_SUN
    from ..simulation.epoch_library import build_epoch_library
    from ..star_inference.instrument_fit import NPIX, InstrumentFit
    from ..validation.self_challenge import (
        ChallengeConfig,
        draw_challenge,
        write_challenge_lightcurves,
    )
    pop = richer(survey_population(lsp_fraction, t1, large_amplitude_slope), spectra, lsp_donors, shares, ogle_share,
                 ctx)
    library = build_epoch_library(n_positions, np.random.default_rng(seed), split_seed=2026)
    config = ChallengeConfig.calibrated(n_stars=n_stars, population=pop, epoch_library=library, bands=(0,),
                                        error_jitter=jitter)
    ch = draw_challenge(config, np.random.default_rng(seed + 1))
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    selection = None
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:            # node-local, not ceph
        lcf = read_lightcurves(write_challenge_lightcurves(ch, Path(tmp) / "exchange.h5"))
        if t1:                                      # T1's cut on the measured values (audit B3c)
            from ..amortized.domain import T1
            selection = t1_cut(lcf, jitter, T1)
            write_clean(Path(tmp) / "all.h5", lcf, producer="rehearsal-survey")
            lcf = gather_stars([(Path(tmp) / "all.h5", np.flatnonzero(selection["keep"]))])
        write_clean(out / "lightcurves.h5", lcf, producer="rehearsal-survey")
    t, src = ch.truth, ch.sources
    by = {int(s): i for i, s in enumerate(src["source_id"])}
    row = np.array([by[int(s)] for s in t["source_id"]])
    sel = np.ones(len(row), bool) if selection is None else selection["keep"][row]
    anchor = np.asarray(t["mass_anchor"], float)
    columns = dict(source_id=np.asarray(t["source_id"], np.int64),
                   m=np.asarray(t["log_mass"], float), l=np.asarray(t["log_luminosity"], float),
                   tau=np.asarray(t["log_teff"], float), feh=np.asarray(t["feh"], float),
                   logy=np.stack([np.log10(np.asarray(t["numax"], float)), np.log10(np.asarray(t["dnu"], float))], -1),
                   L_obs=np.log10(np.asarray(src["L"], float)[row]),
                   T_obs=np.log10(np.asarray(src["Teff"], float)[row]) - LOG_TEFF_SUN,
                   M_obs=np.where(np.isfinite(anchor), np.log10(anchor), np.nan), F_obs=np.asarray(t["feh_obs"], float),
                   F_err=np.full(len(row), pop.feh_error),
                   lsp_sigma=np.nan_to_num(np.asarray(t.get("lsp_sigma", np.zeros(len(row))), float)))
    if t1:                                          # each star's own covariance, its G, its measured scale
        R = np.zeros((len(row), 3, 3))
        R[:, 0, 0], R[:, 1, 1], R[:, 2, 2] = (np.asarray(t[k], float) for k in ("R_ll", "R_tt", "R_ff"))
        R[:, 0, 1] = R[:, 1, 0] = np.asarray(t["R_lt"], float)
        columns.update(R_obs=R, G=np.asarray(src["G"], float)[row], parallax_snr=np.asarray(t["parallax_snr"], float),
                       large_amplitude=np.asarray(t["large_amplitude"], bool),
                       scale=selection["scale"][row], n_g=selection["n_g"][row])
    np.savez(out / "truth.npz", **{k: v[sel] for k, v in columns.items()})
    InstrumentFit(np.array([7.5, 13.5]), np.array([-np.inf, np.inf]), np.array([[jitter]]), np.zeros((1, 1)),
                  np.array([[config.outlier_rate]]), np.array([[n_stars]]), np.zeros(NPIX), np.zeros(NPIX),
                  np.zeros(NPIX, np.int64)).to_npz(out / "instrument.npz")
    truth = ef.truth_theta(pop.hyper, population=pop)
    summary = {"truth": truth, "n_stars": n_stars, "jitter": jitter, "lsp_fraction": lsp_fraction, "seed": seed,
               "t1": t1, "kept": int(sel.sum())}
    if t1:
        summary.update(large_amplitude_slope=large_amplitude_slope, cut=selection["reasons"])
    (out / "survey.json").write_text(json.dumps(summary, indent=1))
    return {"stars": int(sel.sum()),
            "with_lsp": int(np.sum(columns["lsp_sigma"][sel] > 0))}


def _dr4_survey(ctx, n_stars, seed, lsp_fraction, n_positions, large_amplitude_slope, spectra, lsp_donors, shares,
                ogle_share, n_quiet, per_file, held_out_share) -> dict:
    """``rehearsal-survey --dr4-files`` (module docstring): T1's survey as DR4 will serve it."""
    from ..observations.scan_law import ScanLaw
    from ..population_inference import exponent_fit as ef
    from ..population_inference.scaling_relations import LOG_TEFF_SUN
    from ..simulation.dr4_files import commanded_scan_law_columns, gaia_source_columns
    from ..simulation.epoch_library import SPLITS, build_epoch_library
    from ..simulation.nominal_scanning_law import NominalScanningLaw
    from ..simulation.quiet_stars import PlantedInstrument
    from ..validation.self_challenge import ChallengeConfig, draw_challenge
    pop = richer(survey_population(lsp_fraction, True, large_amplitude_slope), spectra, lsp_donors, shares,
                 ogle_share, ctx)
    library = build_epoch_library(n_positions, np.random.default_rng(seed), split_seed=2026)
    instrument = PlantedInstrument(seed=seed)
    config = ChallengeConfig.calibrated(n_stars=n_stars, population=pop, epoch_library=library, bands=(0,),
                                        drift_rms=0.0, drift_step_rms=0.0, error_jitter=0.0,
                                        drop_bad_epoch_rows=False,
                                        library_split=f"train:{1 - held_out_share:g},test:{held_out_share:g}")
    ch = draw_challenge(config, np.random.default_rng(seed + 1))
    rng = np.random.default_rng(seed + 2)
    sources, chrows, t = gaia_like_ids(ch.sources, ch.rows, ch.truth)
    rows, j_true = planted_noise(chrows, sources, instrument, rng)
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    src = {k: np.asarray(v) for k, v in sources.items()}
    gaia = gaia_source_columns(src)
    np.savez(out / "sources.npz", **gaia)
    n_list = write_raw_batches(rows, src["source_id"], out / "epochs" / "list", per_file, rng)
    q_rows, q_gaia = quiet_survey(n_quiet, library, instrument, np.random.default_rng(seed + 3))
    np.savez(out / "quiet_sources.npz", **q_gaia)
    n_quiet_batches = write_raw_batches(q_rows, q_gaia["source_id"], out / "epochs" / "quiet", per_file, rng)
    nsl = NominalScanningLaw()
    ScanLaw.from_table(commanded_scan_law_columns(nsl, nsl.t), every=1, release="simulated").write(
        out / "scan_law.npz")
    by = {int(s): i for i, s in enumerate(src["source_id"])}
    row = np.array([by[int(s)] for s in t["source_id"]])
    n = len(row)

    def col(name, default=np.nan, dtype=float):
        return np.asarray(t[name], dtype) if name in t else np.full(n, default, dtype)
    anchor = col("mass_anchor")
    R = np.zeros((n, 3, 3))
    R[:, 0, 0], R[:, 1, 1], R[:, 2, 2] = col("R_ll"), col("R_tt"), col("R_ff")
    R[:, 0, 1] = R[:, 1, 0] = col("R_lt")
    split = sky_split_of(src["ra"][row], src["dec"][row])
    kind = col("spectrum_kind", 0.0)
    columns = dict(source_id=np.asarray(t["source_id"], np.int64), m=col("log_mass"), l=col("log_luminosity"),
                   tau=col("log_teff"), feh=col("feh"),
                   logy=np.stack([np.log10(col("numax")), np.log10(col("dnu"))], -1),
                   L_obs=np.log10(src["L"][row].astype(float)),
                   T_obs=np.log10(src["Teff"][row].astype(float)) - LOG_TEFF_SUN,
                   M_obs=np.where(np.isfinite(anchor), np.log10(anchor), np.nan), F_obs=col("feh_obs"),
                   F_err=np.full(n, pop.feh_error), lsp_sigma=np.nan_to_num(col("lsp_sigma", 0.0)),
                   lsp_period=col("lsp_period"), lsp_ogle=np.nan_to_num(col("lsp_ogle", 0.0)).astype(bool),
                   spectrum_kind=np.nan_to_num(kind).astype(int), R_obs=R, G=src["G"][row].astype(float),
                   parallax_snr=col("parallax_snr"), large_amplitude=np.nan_to_num(col("large_amplitude", 0.0))
                   .astype(bool), jitter=j_true[row], split=split, held_out=split == SPLITS["test"])
    np.savez(out / "truth.npz", **columns)
    cov = R.copy()                                 # the thermometer's file as DR4's chain reads it (its stand-in)
    cov[:, 2, 2] = np.where(np.isfinite(columns["F_obs"]), np.where(cov[:, 2, 2] > 0, cov[:, 2, 2],
                                                                     columns["F_err"] ** 2), 0.0)
    np.savez(out / "thermometer.npz", source_id=columns["source_id"], ell=columns["L_obs"],
             tau=columns["T_obs"] + LOG_TEFF_SUN, cov=cov, feh_measured=columns["F_obs"],
             status=np.zeros(n, np.int64))
    summary = {"truth": ef.truth_theta(pop.hyper, population=pop), "n_stars": n_stars, "seed": seed,
               "lsp_fraction": lsp_fraction, "large_amplitude_slope": large_amplitude_slope, "t1": True,
               "dr4_files": True, "spectra": spectra, "lsp_donors": lsp_donors, "shares": shares,
               "ogle_share": ogle_share, "n_quiet": int(q_gaia["source_id"].size),
               "batches": {"list": n_list, "quiet": n_quiet_batches},
               "held_out": int(columns["held_out"].sum()),
               "kinds": {k: int(np.sum(columns["spectrum_kind"] == i)) for i, k in enumerate(("template", "N", "P"))},
               "instrument": {"j_ref": instrument.j_ref, "drift_rms": instrument.drift_rms, "seed": seed}}
    (out / "survey.json").write_text(json.dumps(summary, indent=1))
    return {"stars": n, "quiet": summary["n_quiet"], "held_out": summary["held_out"], **summary["batches"]}


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def stage_likelihood(stage: dict, i: int, max_draws: int):
    """Star i of a stage file in the population fit's form: its NPE-IS draws (``exponent_fit.draws_from_stage``, at
    most ``max_draws``, resampled with the star's row as seed) when it has them, else its grid cells."""
    from ..population_inference import exponent_fit as ef
    from ..star_inference import star_stage as ss
    st = stage["stars"]
    if "draws_count" in st and int(st["draws_count"][i]) > 0:
        return "draws", ef.draws_from_stage(ss.star_draws(stage, i), max_draws, np.random.default_rng(i))
    return "cells", ef.pieces_from_cells(ss.star_cells(stage, i), stage["attrs"]["u_edges"])


def measurements_of(source_ids, thermometer: dict | None, truth: dict | None) -> dict:
    """The population fit's measurements of these stars: the thermometer's (l̂, τ̂, φ̂) and covariance when given
    (``thermometer-summary``'s file), else the survey truth file's measured columns."""
    from ..population_inference import exponent_fit as ef
    n = len(source_ids)
    if thermometer is not None:
        index = {int(s): i for i, s in enumerate(thermometer["source_id"])}
        r = np.array([index[int(s)] for s in source_ids], int)
        m = ef.measurements_from_thermometer(thermometer["ell"][r], thermometer["tau"][r], thermometer["cov"][r],
                                             thermometer["feh_measured"][r])
        return {"L_obs": m["L_obs"], "T_obs": m["T_obs"], "M_obs": np.full(n, np.nan), "F_obs": m["F_obs"],
                "F_err": m["F_err"], "R_obs": m["R_obs"]}
    index = {int(s): i for i, s in enumerate(truth["source_id"])}
    rows = np.array([index[int(s)] for s in source_ids], int)
    meas = {k: truth[k][rows] for k in ("L_obs", "T_obs", "M_obs", "F_obs", "F_err")}
    meas["R_obs"] = truth["R_obs"][rows] if "R_obs" in truth else None     # T1's survey: each star's own (audit B3c)
    return meas


def held_out_by_id(source_id, share: float) -> np.ndarray:
    """The held-out stars on real data (no truth to mark them): a fixed ``share`` of the stars by a hash of their
    source_id (Knuth's multiplicative hash, its low 32 bits), the same stars for the fit and for the predictive check,
    whatever their order, and spread over the sky."""
    h = (np.asarray(source_id, np.int64).astype(np.uint64) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
    return (h.astype(np.float64) / 2.0**32) < share


@task("population-fit")
def population_fit(ctx, stars: str = "", truth: str = "", survey: str = "", measurements: str = "",
                   domain: str = "", maxiter: int = 3000, max_draws: int = 1024, hold_out: bool = False,
                   model: str = "", no_truth_fit: bool = False, g_bin: str = "", hold_out_share: float = 0.0):
    """The fits of the module docstring. ``g_bin``: "k/n", the fit on the k-th of n equal-count bins in G (1 the
    brightest) of the stars it would otherwise fit (after the hold-out and the domain cut): the S/N-split check,
    each bin's law compared with the others'. Split on G, not on S/N: G depends on the star's luminosity, distance and extinction, not on its
    (log νmax, log Δν) given (ℓ, τ), so the cut leaves the law's likelihood unbiased; S/N depends on the amplitude, which
    falls with νmax, so a cut on it would select on y and bias even a correct model. ``hold_out_share``: on real data
    (no truth), the stars held out for the predictive check, a fixed share by a hash of their source_id
    (``held_out_by_id``)."""
    from ..population_inference import exponent_fit as ef
    from ..star_inference import star_stage as ss
    if not stars or not (truth or measurements):
        raise ValueError("population-fit needs --stars and --truth or --measurements")
    stage = ss.read(_path(ctx, stars))
    st = stage["stars"]
    status = np.char.decode(np.asarray(st["status"]).astype("S8"))
    sid = np.asarray(st["source_id"], np.int64)
    rung = np.asarray(st.get("rung", np.zeros(len(sid))), np.int64)
    left_out = {f"stage_{s}": int(np.sum(status == s)) for s in np.unique(status) if s not in ("ok", "time")}
    usable = np.isin(status, ("ok", "time"))
    tr = None
    if truth:
        with np.load(_path(ctx, truth)) as f:
            tr = {k: f[k] for k in f.files}
        t_index = {int(s): i for i, s in enumerate(tr["source_id"])}
        usable &= np.array([int(s) in t_index for s in sid], bool)
    if measurements:
        with np.load(_path(ctx, measurements)) as f:
            th = {k: f[k] for k in f.files}
        m_index = {int(s): i for i, s in enumerate(th["source_id"])}
        has_row = np.array([int(s) in m_index for s in sid], bool)
        fitted = np.array([has_row[i] and th["status"][m_index[int(s)]] == 0 for i, s in enumerate(sid)], bool)
        left_out["no_thermometer_row"] = int(np.sum(usable & ~has_row))
        left_out["thermometer_not_fitted"] = int(np.sum(usable & has_row & ~fitted))
        usable &= fitted
    if hold_out:                                   # the held-out sky (the truth's ``held_out``): not fitted
        if tr is None or "held_out" not in tr:
            raise ValueError("population-fit --hold-out needs a truth file with held_out (rehearsal-survey --dr4-files)")
        held = np.array([bool(tr["held_out"][t_index[int(s)]]) if int(s) in t_index else False for s in sid])
        left_out["held_out"] = int(np.sum(usable & held))
        usable &= ~held
    if hold_out_share > 0:                          # real data: a share by source_id (``held_out_by_id``)
        held = held_out_by_id(sid, hold_out_share)
        left_out["held_out"] = left_out.get("held_out", 0) + int(np.sum(usable & held))
        usable &= ~held
    use = np.flatnonzero(usable)
    likelihoods = [stage_likelihood(stage, i, max_draws) for i in use]
    meas = measurements_of(sid[use], th if measurements else None, tr)
    box = None
    if domain:                                     # T1's cut on (l̂, τ̂), and its probability in the fit (audit B3)
        from ..amortized.domain import DOMAINS
        from ..population_inference.scaling_relations import LOG_TEFF_SUN
        d = DOMAINS[domain]
        box = np.array([*d.log_l, *(np.log10(d.teff) - LOG_TEFF_SUN)])
        inside = (meas["L_obs"] >= box[0]) & (meas["L_obs"] <= box[1]) & (meas["T_obs"] >= box[2]) & \
            (meas["T_obs"] <= box[3])
        left_out["outside_domain"] = int(np.sum(~inside))
        use, likelihoods = use[inside], [q for q, k in zip(likelihoods, inside, strict=True) if k]
        meas = {k: None if v is None else v[inside] for k, v in meas.items()}
    if g_bin:                                      # the S/N-split check (docstring), among the stars fitted
        k, n = (int(v) for v in g_bin.split("/"))
        if not 1 <= k <= n:
            raise ValueError(f"population-fit --g-bin is 'k/n' with 1 <= k <= n, not {g_bin!r}")
        g = np.asarray(st["G"], float)[use]
        edges = np.quantile(g, np.linspace(0, 1, n + 1))
        keep = (g >= edges[k - 1]) & ((g < edges[k]) if k < n else (g <= edges[k]))
        left_out["other_g_bins"] = int(np.sum(~keep))
        use, likelihoods = use[keep], [q for q, k_ in zip(likelihoods, keep, strict=True) if k_]
        meas = {key: None if v is None else v[keep] for key, v in meas.items()}
    args = (meas["L_obs"], meas["T_obs"], meas["M_obs"], meas["F_obs"], meas["F_err"])
    if use.size < 2:
        raise ValueError(f"population-fit: {use.size} usable star(s) of {len(status)}; left out: {left_out}")
    from ..population_inference.law_models import MODELS
    law = MODELS[model] if model else None
    fit_cells = ef.fit(ef.Survey.from_stars(likelihoods, *args, R_obs=meas["R_obs"], box=box), maxiter=maxiter,
                       model=law)
    theta_true = json.loads(_path(ctx, survey).read_text())["truth"] if survey else None

    def pulls(fit):
        if theta_true is None:
            return None
        return {k: (fit["theta"][k] - theta_true[k]) / fit["error"][k] if fit["error"][k] > 0 else None
                for k in ef.NAMES}
    out = {"stars_used": int(use.size), "stars_in_stage": int(len(status)),
           "statuses": {s: int(np.sum(status == s)) for s in np.unique(status)}, "left_out": left_out,
           "measurements": "thermometer" if measurements else "truth",
           "selection": None if box is None else {"domain": domain, "box": box.tolist()},
           "forms": {f: sum(k == f for k, _ in likelihoods) for f in ("cells", "draws")}, "max_draws": max_draws,
           "rungs": {str(r): int(np.sum(rung[use] == r)) for r in np.unique(rung[use])},
           "fit_cells": {k: v for k, v in fit_cells.items() if k != "covariance"}, "pulls_cells": pulls(fit_cells),
           "truth": theta_true, "model": model or "baseline", "hold_out": hold_out, "g_bin": g_bin or None,
           "g_range": [float(np.min(st["G"][use])), float(np.max(st["G"][use]))] if g_bin else None}
    names = list(fit_cells["theta"])
    arrays = {"names": np.array(names), "theta": np.array([fit_cells["theta"][k] for k in names]),
              "covariance": np.asarray(fit_cells["covariance"], float), "source_id": sid[use]}
    result = {"stars": int(use.size), "a_g": fit_cells["theta"]["a_g"]}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    if tr is not None and not no_truth_fit:
        rows = np.array([t_index[int(s)] for s in sid[use]], int)
        truth_comps = [ef.components_from_truth(y, 1e-3) for y in tr["logy"][rows]]
        fit_truth = ef.fit(ef.Survey.build(truth_comps, *args, R_obs=meas["R_obs"], box=box), maxiter=maxiter,
                           model=law)
        arrays.update(theta_truth=np.array([fit_truth["theta"][k] for k in names]),
                      covariance_truth=np.asarray(fit_truth["covariance"], float))
        numax_err = (st["numax_50"][use] - tr["logy"][rows, 0]) / np.maximum(
            (st["numax_84"][use] - st["numax_16"][use]) / 2, 1e-9)
        has_lsp = tr["lsp_sigma"][rows] > 0
        out.update({"fit_truth": {k: v for k, v in fit_truth.items() if k != "covariance"},
                    "pulls_truth": pulls(fit_truth),
                    "numax_pull": {name: {"n": int(sel.sum()), "median_abs": float(np.median(np.abs(numax_err[sel])))
                                          if sel.any() else None}
                                   for name, sel in (("with_lsp", has_lsp), ("without_lsp", ~has_lsp))}})
        np.savez(ctx.output_dir / "per_star.npz", source_id=sid[use], numax_pull=numax_err, has_lsp=has_lsp)
        result["a_g_truth_fit"] = fit_truth["theta"]["a_g"]
    np.savez(ctx.output_dir / "fit.npz", **arrays)
    (ctx.output_dir / "fit.json").write_text(json.dumps(out, indent=1))
    return result


@task("population-predictive")
def population_predictive(ctx, stars: str = "", fit: str = "", truth: str = "", measurements: str = "",
                          model: str = "", max_draws: int = 1024, n_theta: int = 64, seed: int = 0,
                          hold_out_share: float = 0.0, domain: str = ""):
    """The held-out predictive check (``population_inference.predictive``) of a population fit (``population-fit
    --hold-out``'s ``fit.npz``, and its model ``--model``) on the held-out stars of the stage file S: those the
    truth marks ``held_out``, or, on real data (no truth), every usable star the fit did not use. Each star's log
    predictive score from its stored likelihood, its predictive mean and sd; with a truth, the PIT of the true
    (log νmax, log Δν), its coverage and the same with the fit on the true y (``theta_truth``) beside it, by group (G
    third, spectrum kind, LSP or not). Writes ``predictive.json`` and ``per_star.npz``. On real data
    ``hold_out_share`` names the held-out stars as the fit did (``held_out_by_id``) and ``domain`` keeps those inside
    T1's (ℓ̂, τ̂) box, as the fit's are."""
    from ..population_inference import predictive as pr
    from ..population_inference.exponent_fit import Survey
    from ..population_inference.law_models import MODELS
    from ..star_inference import star_stage as ss
    if not stars or not fit or not (truth or measurements):
        raise ValueError("population-predictive needs --stars, --fit and --truth or --measurements")
    stage = ss.read(_path(ctx, stars))
    st = stage["stars"]
    status = np.char.decode(np.asarray(st["status"]).astype("S8"))
    sid = np.asarray(st["source_id"], np.int64)
    with np.load(_path(ctx, fit)) as f:
        fz = {k: f[k] for k in f.files}
    tr = th = None
    if truth:
        with np.load(_path(ctx, truth)) as f:
            tr = {k: f[k] for k in f.files}
    if measurements:
        with np.load(_path(ctx, measurements)) as f:
            th = {k: f[k] for k in f.files}
    usable = np.isin(status, ("ok", "time"))
    if tr is not None:
        t_index = {int(s): i for i, s in enumerate(tr["source_id"])}
        usable &= np.array([int(s) in t_index and bool(tr["held_out"][t_index[int(s)]]) for s in sid], bool)
    else:
        usable &= ~np.isin(sid, fz["source_id"])
        if hold_out_share > 0:
            usable &= held_out_by_id(sid, hold_out_share)
    if th is not None:
        m_index = {int(s): i for i, s in enumerate(th["source_id"])}
        usable &= np.array([int(s) in m_index and th["status"][m_index[int(s)]] == 0 for s in sid], bool)
    if domain and usable.any():                     # inside T1's (ℓ̂, τ̂) box, as the fit's stars
        from ..amortized.domain import DOMAINS
        from ..population_inference.scaling_relations import LOG_TEFF_SUN
        d = DOMAINS[domain]
        mm = measurements_of(sid[usable], th, tr)
        inside = (mm["L_obs"] >= d.log_l[0]) & (mm["L_obs"] <= d.log_l[1]) & \
            (mm["T_obs"] >= np.log10(d.teff[0]) - LOG_TEFF_SUN) & (mm["T_obs"] <= np.log10(d.teff[1]) - LOG_TEFF_SUN)
        idx = np.flatnonzero(usable)
        usable[idx[~inside]] = False
    use = np.flatnonzero(usable)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    if not use.size:                               # a small survey may hold none out: nothing to check, not a failure
        out = {"stars": 0, "model": model or "baseline", "note": "no held-out star in the stage file"}
        (ctx.output_dir / "predictive.json").write_text(json.dumps(out, indent=1))
        return {"stars": 0}
    meas = measurements_of(sid[use], th, tr)
    data = Survey.from_stars([stage_likelihood(stage, i, max_draws) for i in use], meas["L_obs"], meas["T_obs"],
                             meas["M_obs"], meas["F_obs"], meas["F_err"], R_obs=meas["R_obs"])
    law = MODELS[model] if model else None
    y_true = None
    if tr is not None:
        y_true = tr["logy"][np.array([t_index[int(s)] for s in sid[use]], int)]
    res = pr.posterior_predictive(fz["theta"], fz["covariance"], data, y_true, law, n_theta, seed)
    out = {"stars": int(use.size), "model": model or "baseline", "n_theta": n_theta,
           "score_mean": float(np.mean(res["score"])), "score_sum": float(np.sum(res["score"])),
           "predictive_sd_median": np.median(res["sd"], axis=0).tolist()}
    per_star = {"source_id": sid[use], "score": res["score"], "mean": res["mean"], "sd": res["sd"]}
    if y_true is not None:
        rows = np.array([t_index[int(s)] for s in sid[use]], int)
        g = tr["G"][rows] if "G" in tr else np.full(use.size, np.nan)
        groups = {"all": np.ones(use.size, bool)}
        if np.isfinite(g).all():                       # by G third: the brighter, the higher the S/N
            lo, hi = np.quantile(g, [1 / 3, 2 / 3])
            groups.update(bright=g < lo, middle=(g >= lo) & (g < hi), faint=g >= hi)
        if "spectrum_kind" in tr:
            for i, k in enumerate(("template", "N", "P")):
                groups[k] = tr["spectrum_kind"][rows] == i
        groups.update(with_lsp=tr["lsp_sigma"][rows] > 0, without_lsp=tr["lsp_sigma"][rows] <= 0)
        out["coverage"] = {g: pr.coverage(res["pit"][sel]) for g, sel in groups.items()
                           if sel.sum() >= 5 or (g == "all" and sel.any())}
        out["residual_rms"] = np.sqrt(np.mean((y_true - res["mean"]) ** 2, axis=0)).tolist()
        per_star.update(pit=res["pit"], y_true=y_true)
        if "theta_truth" in fz:                    # the law fitted on the true y: what the stage costs the prediction
            ref = pr.posterior_predictive(fz["theta_truth"], fz["covariance_truth"], data, y_true, law, n_theta, seed)
            out["truth_fit"] = {"coverage": pr.coverage(ref["pit"]), "score_mean": float(np.mean(ref["score"]))}
            per_star["pit_truth_fit"] = ref["pit"]
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "per_star.npz", **per_star)
    (ctx.output_dir / "predictive.json").write_text(json.dumps(out, indent=1))
    return {"stars": out["stars"], "score_mean": out["score_mean"]}
