"""One star's likelihood along ν_max under two noises, with and without an LSP, and its twin's (study 132; PLAN T1.35
(4); ``star_inference.numax_profile``).

* ``numax-profile``: this index's slice of ``source_ids`` (``per_task`` stars) from ``lightcurves`` (G only, one row
  per transit). Each star's profile (``numax_profile.profile``) on ``n_x`` points of ν_c from ``nu_lo`` to ``nu_hi``
  [µHz] and ``n_u`` of u over the prior's support (the reader keeps one row per transit), in these arms:

      old        the stage's noise of the calibration run (``instrument``: giants-v1's floor and drift), no LSP;
      old_lsp    the same, the LSP held at φ̄ (the run's LSP posterior mean, from ``stage_file``'s draws);
      v5         the one noise model, θ of the star's G bin (and, for a colour arm's table, its BP − RP) from
                 ``noise_table`` (the per-star fit's stage directories, ``DIR:ARM`` for an arm's, ``star_inference.noise_table``),
                 around the drift of ``drift`` (the curve v5 was fitted around), the giants' outlier rate kept;
      v5_lsp     the same with φ̄;
      v5_white   v5's white part and field offset only (``WHITE_TERMS``): its correlated terms (weeks, drift, early,
                 large) off;
      v5_no_T    v5 less its term T (``WITHOUT``; T in white, fov, weeks, drift, early, large): the leave-one-out
                 ablation, each against v5 (white off: σ² alone; fov off: the usual 2 ppt offset prior);
      twin       the star's twin at its catalogue ν_max (``truths``, µHz), under v5, no LSP (module docstring there).

  ``table_drift``: the drift the table's runs were fitted around, for runs whose ``run.json`` is not on the cluster's
  storage (the study checks it against them when it plans; ``noise_table.run_drift``).
  ``arms`` (a comma list) runs only those (the twin needs v5); the others are written as NaN and ``*_have`` false.
  A star brighter or fainter than the table's bins takes the nearest bin's θ (recorded). Writes
  ``profile_<index>.npz``: per star and arm the profile, L₀ and the lattice's log L and Â.

Symbols
-------
==============  ==========  ===============================================================
symbol          code        meaning
==============  ==========  ===============================================================
x, u            ``x``, ``u``  the lattice: log₁₀ ν_c [d⁻¹], log₁₀ (ν_c / Δν)
L(x)            ``profile``   the cell likelihood averaged over u [nat]
L₀              ``log_l0``    the likelihood without oscillation [nat]
φ̄               ``lsp``       the LSP held fixed: (σ_L, ν_L, Q_L)
==============  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B11, "The adaptive grid"; PLAN T1.35 (4).
"""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .registry import task

V5_TERMS = ("white", "fov", "weeks", "drift", "early", "large")   # ``instrument_kernel.TERMS`` (a test checks)
WHITE_TERMS = ("white", "fov")                       # v5_white: v5 without its correlated terms
WITHOUT = {f"v5_no_{t}": tuple(x for x in V5_TERMS if x != t) for t in V5_TERMS}   # leave-one-out: v5 less one term
ARMS = ("old", "old_lsp", "v5", "v5_lsp", "v5_white", *WITHOUT, "twin")
PROFILED = {"old": ("old", False), "old_lsp": ("old", True), "v5": ("v5", False), "v5_lsp": ("v5", True),
            "v5_white": ("v5_white", False), **{a: (a, False) for a in WITHOUT}}   # arm: (its noise, the LSP held)


def arm_stars(lc, src, old, v5, run_arms) -> dict:
    """The likelihood constants of each noise the arms ``run_arms`` need (module docstring): "old", "v5" (also the
    twin's), "v5_white", v5 with ``WHITE_TERMS`` only, and each ``v5_no_<term>``, v5 less that term."""
    from ..star_inference.evidence_pipeline import star_data
    noises = {"old": old, "v5": v5, "v5_white": replace(v5, noise_terms=WHITE_TERMS),
              **{a: replace(v5, noise_terms=terms) for a, terms in WITHOUT.items()}}
    need = {PROFILED[a][0] for a in run_arms if a in PROFILED} | ({"v5"} if "twin" in run_arms else set())
    return {k: star_data(lc, src, instrument=noises[k], bands=("G",)) for k in need}


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def _floats(s: str) -> list:
    return [float(v) for v in s.split(",") if v.strip()]


def lsp_means(stage_path, source_ids) -> dict:
    """φ̄ for each star of a merged stage file: its LSP draws' weighted mean of (σ_L, ν_L, Q_L), or None without."""
    import h5py
    out = {}
    with h5py.File(stage_path, "r") as f:
        sid = f["stars/source_id"][:]
        start, count = f["stars/lsp_start"][:], f["stars/lsp_count"][:]
        for s in source_ids:
            i = np.flatnonzero(sid == s)
            if i.size == 0 or count[i[0]] == 0:
                out[int(s)] = None
                continue
            sl = slice(int(start[i[0]]), int(start[i[0]] + count[i[0]]))
            z, lw = f["lsp/z"][sl], f["lsp/log_weights"][sl]
            w = np.exp(lw - lw.max())
            out[int(s)] = (w[:, None] * 10.0 ** z).sum(0) / w.sum()
    return out


@task("numax-profile")
def numax_profile(ctx, lightcurves: str = "", source_ids: str = "", truths: str = "", instrument: str = "",
                  drift: str = "", noise_table: str = "", stage_file: str = "", prior: str = "t1-dr4", per_task: int = 7,
                  nu_lo: float = 0.05, nu_hi: float = 40.0, n_x: int = 120, n_u: int = 8, seed: int = 132,
                  arms: str = ",".join(ARMS), table_drift: str = ""):
    """This index's stars, the arms ``arms`` each (module docstring)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from ..conventions import microhertz_to_per_day
    from ..observations.hdf5_files import read_lightcurves
    from ..star_inference import numax_profile as npf
    from ..star_inference.evidence_pipeline import centred_rows
    from ..star_inference.grid_evaluator import GridPriors
    from ..star_inference.instrument_fit import InstrumentFit
    from ..star_inference.instrument_model import likelihood_instrument
    from ..stars.seismic_prior import seismic_prior
    if not (lightcurves and source_ids and truths and instrument and drift and noise_table and stage_file):
        raise ValueError("numax-profile needs --lightcurves, --source-ids, --truths, --instrument, --drift, "
                         "--noise-table and --stage-file")
    run_arms = [a.strip() for a in arms.split(",") if a.strip()]
    if not run_arms or set(run_arms) - set(ARMS):
        raise ValueError(f"--arms {arms!r}: a comma list of {ARMS}")
    if "twin" in run_arms and "v5" not in run_arms:
        raise ValueError("the twin's amplitude is read from the v5 arm: --arms with twin needs v5")
    ids = [int(v) for v in source_ids.split(",")]
    nu_true = _floats(truths)
    if len(ids) != len(nu_true):
        raise ValueError(f"{len(ids)} source ids, {len(nu_true)} truths")
    mine = list(range(ctx.index * per_task, min((ctx.index + 1) * per_task, len(ids))))
    if not mine:
        raise ValueError(f"index {ctx.index} takes no star: {len(ids)} stars, {per_task} a task")
    t_start = time.time()
    sp = seismic_prior(prior)
    priors = GridPriors.from_seismic(sp)
    x, u = npf.lattice(microhertz_to_per_day(nu_lo), microhertz_to_per_day(nu_hi), n_x, sp.stage_u, n_u)
    fitted = InstrumentFit.from_npz(_path(ctx, instrument))
    from ..star_inference.noise_table import NoiseTable
    table = NoiseTable.from_runs([_path(ctx, d) for d in noise_table.split(",") if d.strip()], declared_drift=table_drift)
    table.check_drift(drift)
    drift_curve = InstrumentFit.from_npz(_path(ctx, drift)).drift_curve()
    if drift_curve is None:
        raise ValueError(f"{drift} has no drift")
    lsp = lsp_means(_path(ctx, stage_file), [ids[i] for i in mine])
    lcf = read_lightcurves(_path(ctx, lightcurves))
    where = {int(s.source_id): k for k, s in enumerate(lcf.sources)}
    base = likelihood_instrument()
    rng = np.random.default_rng(seed + ctx.index)
    rows = []
    for i in mine:
        sid, truth = ids[i], microhertz_to_per_day(nu_true[i])
        if sid not in where:
            raise ValueError(f"star {sid} is not in {lightcurves}")
        t0 = time.time()
        lc, src = lcf.lightcurves[where[sid]].in_bands(("G",)), lcf.sources[where[sid]]
        old = fitted.instrument_for(sid, src.G, src.bp_rp, base)
        b, outside = table.bin_of(float(src.G))
        g_range = [float(table.lo[b]), float(table.hi[b])]
        v5 = replace(old, noise_theta=table.for_star(float(src.G), float(src.bp_rp)), drift=drift_curve)
        stars = arm_stars(lc, src, old, v5, run_arms)
        out = {}
        for arm, (noise, held) in PROFILED.items():
            if arm not in run_arms:
                continue
            phi = lsp[sid] if held else None
            if held and phi is None:
                continue
            out[arm] = npf.profile(stars[noise], priors, x, u, lsp=phi)
        a = np.nan
        if "twin" in run_arms:
            a = npf.twin_amplitude(out["v5"], truth)
            tw = npf.twin(stars["v5"], centred_rows(lc)[4], truth, a, priors.q_range, rng)
            out["twin"] = npf.profile(tw, priors, x, u)
        rows.append({"source_id": sid, "truth": truth, "G": float(src.G), "bp_rp": float(src.bp_rp),
                     "bin": b, "g_range": g_range, "outside_bins": outside, "twin_amplitude": a,
                     "lsp": None if lsp[sid] is None else np.asarray(lsp[sid]).tolist(), "out": out,
                     "seconds": time.time() - t0})
        print(f"star {sid}: ν_cat {nu_true[i]:.2f} µHz, {time.time() - t0:.0f} s", flush=True)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    arrays = {"x": x, "u": u, "source_id": np.array([r["source_id"] for r in rows], np.int64),
              "truth": np.array([r["truth"] for r in rows]), "G": np.array([r["G"] for r in rows]),
              "bp_rp": np.array([r["bp_rp"] for r in rows]),
              "bin": np.array([r["bin"] for r in rows]), "twin_amplitude": np.array([r["twin_amplitude"] for r in rows]),
              "seconds": np.array([r["seconds"] for r in rows]),
              "lsp": np.array([r["lsp"] if r["lsp"] is not None else [np.nan] * 3 for r in rows])}
    for arm in ARMS:
        have = np.array([arm in r["out"] for r in rows])
        nan = np.full((n_x, n_u), np.nan)
        arrays[f"{arm}_profile"] = np.array([r["out"][arm]["profile"] if arm in r["out"] else nan[:, 0] for r in rows])
        arrays[f"{arm}_log_l0"] = np.array([r["out"][arm]["log_l0"] if arm in r["out"] else np.nan for r in rows])
        arrays[f"{arm}_log_like"] = np.array([r["out"][arm]["log_like"] if arm in r["out"] else nan for r in rows])
        arrays[f"{arm}_a_hat"] = np.array([r["out"][arm]["a_hat"] if arm in r["out"] else nan for r in rows])
        arrays[f"{arm}_have"] = have
    np.savez(ctx.output_dir / f"profile_{ctx.index:04d}.npz", **arrays)
    return {"stars": len(rows), "seconds": time.time() - t_start}
