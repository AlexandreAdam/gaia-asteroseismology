"""The pipeline's outputs: the estimates file and the likelihood file (M5.5b; design D7, D8).

**Estimates.** One row per star, the M3 contract's columns (``observations.file_schema.ESTIMATES``) and the
extra columns of D8. With class weights π_k (equal by default) and each class's evidence Z_k,

    p_k = π_k Z_k / Σ_k' π_k' Z_k',          detected = p_solar_like > ½,
    log_bayes_factor = log Z_SL − log( Σ_{k≠SL} π_k Z_k / Σ_{k≠SL} π_k ),

the second the solar-like class against the others averaged with their weights. νmax, Δν = c Δν_SR(νmax)
and Q = νmax/Γ are the median and 16th/84th percentiles of the solar-like grid's posterior over cells,
P(c | y) = w_c L_c / Z. For the one-mode class: the best cell's ν and Γ [d⁻¹] and the posterior mass of
its three regimes (coherent Γ = 0, red noise ν = 0, resolved). Columns are NaN where a class was not
computed (status other than ``ok``).

**Likelihood file.** Everything the population fit reads (D7): per class, every star's cells as one
ragged table (``start``, ``count`` per star, as the light curves), with the cell values θ_c, the prior
mass log w_c, the likelihood log L_c, and the amplitude's Laplace mean and width. Any population prior
on the same cells gives a star's evidence by reweighting, log Z = log Σ_c w'_c L_c (``LikelihoodGrid``).

``merge_pipeline_outputs`` concatenates the files of consecutive star slices (the shards of a cluster run) into
the files one call on the whole set would write (the grids are re-read and the estimates recomputed from them).

``run_pipeline`` goes from a light-curve file to both files: read, ``evidence_pipeline.analyse_set``, write;
the light-curve file's sha256 and the pipeline version tie the outputs to their input.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``log_class_weights``  log π_k  class weights of the probabilities (equal if not given)
``p_<class>``       p_k         class probability
``log_z_<class>``   log Z_k     class evidence
``numax``, ``dnu``  νmax, Δν    solar-like posterior quantiles [d⁻¹ in code, µHz in the file]
``Q``               Q           νmax/Γ, the solar-like modes' quality factor
``start``, ``count``  —         a star's rows in a class's ragged cell table
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Appendix BC, "The outputs"; design M5, D7 and D8.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.special import logsumexp

from ..observations.hdf5_files import read_estimates, read_lightcurves, sha256, write_estimates
from ..stars.solar_like import large_separation
from .evidence_pipeline import StarResult, analyse_set
from .likelihood_grid import LikelihoodGrid

CLASSES = ("constant", "mode", "solar_like")
QUANTILES = (0.5, 0.16, 0.84)
PER_DAY = "1/d"
LIKELIHOOD_SCHEMA_VERSION = "1"


def weighted_quantiles(values, weights, qs=QUANTILES) -> np.ndarray:
    """Quantiles of a discrete distribution (values with masses), interpolated between mid-masses."""
    o = np.argsort(values)
    v, w = np.asarray(values, float)[o], np.asarray(weights, float)[o]
    c = np.cumsum(w) - 0.5 * w
    return np.interp(qs, c / w.sum(), v)


def _probabilities(r: StarResult, log_w: Mapping) -> dict:
    names = [k for k in CLASSES if k in r.grids]
    lz = np.array([r.grids[k].log_evidence + log_w[k] for k in names])
    p = np.exp(lz - logsumexp(lz))
    return dict(zip(names, p, strict=True))


def estimates_columns(results: Sequence[StarResult], log_class_weights: Mapping | None = None) -> dict:
    """The estimates table of a set (module docstring); frequencies in d⁻¹."""
    log_w = {k: 0.0 for k in CLASSES} if log_class_weights is None else dict(log_class_weights)
    n = len(results)
    nan = np.full(n, np.nan)
    col = {"source_id": np.array([r.source_id for r in results], np.int64),
           "n_rows_used": np.array([r.n_rows for r in results], np.int64),
           "status": np.array([r.status for r in results], dtype=object),
           "detected": np.zeros(n, bool), "log_bayes_factor": nan.copy()}
    for k in CLASSES:
        col[f"log_z_{k}"], col[f"p_{k}"] = nan.copy(), nan.copy()
    for name in ("numax", "dnu", "Q", "mode_frequency_best", "mode_linewidth_best",
                 "p_mode_coherent", "p_mode_red_noise", "p_mode_resolved"):
        for s in (("", "_lo", "_hi") if name in ("numax", "dnu", "Q") else ("",)):
            col[name + s] = nan.copy()
    for i, r in enumerate(results):
        if not r.grids:
            continue
        p = _probabilities(r, log_w)
        for k, g in r.grids.items():
            col[f"log_z_{k}"][i] = g.log_evidence
            col[f"p_{k}"][i] = p[k]
        if "solar_like" in r.grids:
            g = r.grids["solar_like"]
            col["detected"][i] = p["solar_like"] > 0.5
            others = [k for k in r.grids if k != "solar_like"]
            lw = np.array([log_w[k] for k in others])
            mix = logsumexp([r.grids[k].log_evidence for k in others], b=np.exp(lw - logsumexp(lw)))
            col["log_bayes_factor"][i] = g.log_evidence - mix
            post = g.posterior()
            numax, c, gamma = g.values.T
            for name, v in (("numax", numax), ("dnu", c * large_separation(numax)), ("Q", numax / gamma)):
                col[name][i], col[name + "_lo"][i], col[name + "_hi"][i] = weighted_quantiles(v, post)
        if "mode" in r.grids:
            g = r.grids["mode"]
            best = g.best()
            col["mode_frequency_best"][i], col["mode_linewidth_best"][i] = best["frequency"], best["linewidth"]
            post = g.posterior()
            nu, gamma = g.values.T
            col["p_mode_coherent"][i] = post[gamma == 0].sum()
            col["p_mode_red_noise"][i] = post[nu == 0].sum()
            col["p_mode_resolved"][i] = post[(gamma > 0) & (nu > 0)].sum()
    return col


def write_star_estimates(path, results: Sequence[StarResult], *, lightcurve_sha256: str, pipeline_version: str,
                         lightcurve_file: str | None = None, log_class_weights: Mapping | None = None,
                         settings: Mapping | None = None) -> Path:
    """Write the estimates file of a set (module docstring). ``settings`` (the grids, the priors) go into the
    header as JSON, with the class weights (D8)."""
    cols = estimates_columns(results, log_class_weights)
    units = {f"estimates/{k}": PER_DAY for k in ("mode_frequency_best", "mode_linewidth_best")}
    header = {"pipeline_settings": json.dumps(dict(settings or {}), default=str),
              "log_class_weights": json.dumps(dict(log_class_weights or {k: 0.0 for k in CLASSES}))}
    return write_estimates(path, cols, lightcurve_sha256=lightcurve_sha256, pipeline_version=pipeline_version,
                           lightcurve_file=lightcurve_file, units=units, extra_attrs=header)


# ---------------------------------------------------------------- the likelihood file
def write_likelihoods(path, results: Sequence[StarResult], *, lightcurve_sha256: str, pipeline_version: str,
                      settings: Mapping | None = None) -> Path:
    """Write every star's class grids (module docstring)."""
    path = Path(path)
    with h5py.File(path, "w") as h5:
        h5.attrs.update(file_kind="likelihoods", schema_version=LIKELIHOOD_SCHEMA_VERSION,
                        lightcurve_sha256=lightcurve_sha256, pipeline_version=pipeline_version,
                        pipeline_settings=json.dumps(dict(settings or {}), default=str))
        stars = h5.create_group("stars")
        stars["source_id"] = np.array([r.source_id for r in results], np.int64)
        stars.create_dataset("status", data=np.array([r.status for r in results], dtype=object),
                             dtype=h5py.string_dtype())
        for name in ("seconds", "baseline"):
            stars[name] = np.array([getattr(r, name) for r in results], float)
        stars["n_rows"] = np.array([r.n_rows for r in results], np.int64)
        for k in CLASSES:
            grids = [r.grids.get(k) for r in results]
            have = [g for g in grids if g is not None]
            if not have:
                continue
            grp = h5.create_group(k)
            grp.attrs["parameters"] = json.dumps(list(have[0].parameters))
            count = np.array([0 if g is None else g.values.shape[0] for g in grids], np.int64)
            grp["count"] = count
            grp["start"] = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64)
            grp["log_evidence"] = np.array([np.nan if g is None else g.log_evidence for g in grids])
            p = len(have[0].parameters)
            cells = grp.create_group("cells")
            cells.create_dataset("values", data=np.concatenate([g.values.reshape(g.values.shape[0], p) for g in have]),
                                 compression="gzip")
            for name in ("log_mass", "log_likelihood", "sigma_hat", "sigma_ln_sd"):
                arrs = [np.full(g.values.shape[0], np.nan) if getattr(g, name) is None else getattr(g, name)
                        for g in have]
                cells.create_dataset(name, data=np.concatenate(arrs).astype(float), compression="gzip")
    return path


@dataclass
class LikelihoodFile:
    """A likelihood file in memory: the stars, and per class the ragged cell tables (module docstring)."""

    attrs: dict
    stars: dict
    classes: dict        # class → {"parameters", "start", "count", "log_evidence", "cells": {name: array}}

    def __len__(self) -> int:
        return len(self.stars["source_id"])

    def grid(self, k: str, j: int) -> LikelihoodGrid | None:
        """Star j's ``LikelihoodGrid`` of class k (None if not computed)."""
        c = self.classes.get(k)
        if c is None or c["count"][j] == 0:
            return None
        s = slice(c["start"][j], c["start"][j] + c["count"][j])
        cells = c["cells"]

        def opt(name):
            v = cells[name][s]
            return None if np.all(np.isnan(v)) else v
        return LikelihoodGrid(k, tuple(c["parameters"]), cells["values"][s], cells["log_mass"][s],
                              cells["log_likelihood"][s], opt("sigma_hat"), opt("sigma_ln_sd"))

    def grids(self, j: int) -> dict:
        """Star j's grids, by class."""
        return {k: g for k in self.classes if (g := self.grid(k, j)) is not None}


def read_likelihoods(path) -> LikelihoodFile:
    """Read a likelihood file written by ``write_likelihoods``."""
    with h5py.File(path, "r") as h5:
        attrs = dict(h5.attrs)
        if attrs.get("file_kind") != "likelihoods":
            raise ValueError(f"{path} is not a likelihood file")
        stars = {k: v[()] for k, v in h5["stars"].items()}
        stars["status"] = np.array([s.decode() if isinstance(s, bytes) else s for s in stars["status"]],
                                   dtype=object)
        classes = {}
        for k in CLASSES:
            if k not in h5:
                continue
            g = h5[k]
            classes[k] = dict(parameters=json.loads(g.attrs["parameters"]), start=g["start"][()],
                              count=g["count"][()], log_evidence=g["log_evidence"][()],
                              cells={n: v[()] for n, v in g["cells"].items()})
    return LikelihoodFile(attrs, stars, classes)


def results_from_likelihoods(lf: LikelihoodFile) -> list[StarResult]:
    """The ``StarResult``s a likelihood file was written from (grids, status, seconds, rows, baseline)."""
    st = lf.stars
    return [StarResult(int(st["source_id"][j]), lf.grids(j), str(st["status"][j]), float(st["seconds"][j]),
                       int(st["n_rows"][j]), float(st["baseline"][j])) for j in range(len(lf))]


def merge_pipeline_outputs(shard_dirs: Sequence, out_dir, *, log_class_weights: Mapping | None = None) -> dict:
    """Concatenate the outputs of ``run_pipeline`` on consecutive star slices of one light-curve file into one
    estimates file and one likelihood file, as a single call on the whole file would have written them.
    The shards must share the light-curve file's sha256 and the settings. Their pipeline versions (code ids) are
    recorded, not compared: one version, or ``mixed:<v1>,<v2>,…`` when shards ran at different commits."""
    results, ref, versions = [], None, []
    for d in shard_dirs:
        lf = read_likelihoods(Path(d) / "likelihoods.h5")
        versions.append(str(lf.attrs["pipeline_version"]))
        key = {k: lf.attrs[k] for k in ("lightcurve_sha256", "pipeline_settings")}
        if ref is None:
            ref, est_attrs = key, dict(read_estimates(Path(d) / "estimates.h5").attrs)
        elif key != ref:
            diff = sorted(k for k in key if key[k] != ref[k])
            raise ValueError(f"shard {d} differs from the first shard in {diff}")
        results.extend(results_from_likelihoods(lf))
    if ref is None:
        raise ValueError("no shards to merge")
    unique = sorted(set(versions))
    version = unique[0] if len(unique) == 1 else "mixed:" + ",".join(unique)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = json.loads(ref["pipeline_settings"])
    if log_class_weights is None and "log_class_weights" in est_attrs:
        log_class_weights = json.loads(est_attrs["log_class_weights"])
    est = write_star_estimates(out_dir / "estimates.h5", results, lightcurve_sha256=ref["lightcurve_sha256"],
                               pipeline_version=version,
                               lightcurve_file=est_attrs.get("lightcurve_file"),
                               log_class_weights=log_class_weights, settings=settings)
    lik = write_likelihoods(out_dir / "likelihoods.h5", results, lightcurve_sha256=ref["lightcurve_sha256"],
                            pipeline_version=version, settings=settings)
    return dict(estimates=est, likelihoods=lik, n_stars=len(results), pipeline_version=version)


def run_pipeline(lightcurve_path, out_dir, priors, *, pipeline_version: str = "unknown", workers: int = 1,
                 grid: Mapping | None = None, instrument=None, log_class_weights: Mapping | None = None,
                 stars: slice | None = None, batch: int = 0) -> dict:
    """Light-curve file → estimates and likelihood files in ``out_dir`` (module docstring). Returns the
    paths, the results, and the seconds spent per star."""
    import time
    t0 = time.time()
    lcf = read_lightcurves(lightcurve_path, stars=stars)
    lcs, sources = list(lcf.lightcurves), list(lcf.sources)
    results = analyse_set(lcs, sources, priors, instrument=instrument, grid=dict(grid or {}), workers=workers,
                          batch=batch)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = sha256(lightcurve_path)
    settings = {"grid": dict(grid or {}), "workers": workers, "priors": type(priors).__name__,
                "instrument": repr(instrument)}
    est = write_star_estimates(out_dir / "estimates.h5", results, lightcurve_sha256=digest,
                               pipeline_version=pipeline_version, lightcurve_file=Path(lightcurve_path).name,
                               log_class_weights=log_class_weights, settings=settings)
    lik = write_likelihoods(out_dir / "likelihoods.h5", results, lightcurve_sha256=digest,
                            pipeline_version=pipeline_version, settings=settings)
    return dict(estimates=est, likelihoods=lik, results=results, wall_seconds=time.time() - t0,
                star_seconds=np.array([r.seconds for r in results]))
