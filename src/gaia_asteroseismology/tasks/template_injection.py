"""The template as a measuring stick, tested by injection: light curves of real and richer stars at DR4's epochs,
fitted with one mode and with the template (study 77; lab notebook A60; the paper's section on the template).

* ``template-injection --mocks-file F``: index i of N takes every N-th mock of the list below and fits each with three models by maximum
  likelihood (``validation.misspecification.LightCurveFit``: the mean profiled out, the jitter free, from the same grid
  of ``n_starts`` starts in ν_c for every model and star, never the catalogue's ν_max; numpy, nothing compiled: JAX's
  compilation took 6–12 minutes on the cluster's CPU nodes, so v0's tasks timed out compiling). The likelihood is
  multimodal in the alias forest (A62), so the starts are dense: 24 by default. Writes
  ``rows_<i>.npz``, one row per mock.

  The mocks (``F``, built on the laptop by study 77 and copied to the run's ``input/``), for each star, sky position
  (DR4's epochs of ``data/dr4_sampling.npz``), epoch error σ over ``sigmas`` and realization r < ``realizations``:

  - ``kepler``: the star's real Kepler light curve (KEPSEISMIC, the 80-day filter) at DR4's epochs, each epoch the
    nearest Kepler point (within a day; the epochs shifted to start with Kepler's, those past its end or in its gaps
    given an error of 10⁶, so that they carry no information), plus N(0, σ²);
  - ``N``, ``P``, ``T``: a Gaussian draw of a truth given as SHO terms on DR4's full epochs, plus N(0, σ²): N, the
    radial comb with a free background fitted to the star's Kepler spectrum; P, the ℓ = 0, 1, 2 comb (the stars it was
    fitted to); T, the control, the adopted template itself (c = 1, s = 1) at Yu et al.'s ν_max, N's rms and the Kepler
    template fit's Q.

  The models: ``one``, the single mode (s = 0); ``template``, the adopted template (c = 1, s = 1); ``free``, the
  template with s and c free, also started from the two others' optima (it contains them, so it is never worse); each
  with ν_c, the linewidth Γ, the rms A and a jitter free.
* ``template-injection-summary --from-stage S --from-count N``: the shards into one ``results.npz``.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``kind``            —           the truth: 0 kepler, 1 N, 2 P, 3 T (``KINDS``)
``sigma``           σ           the epoch error [relative flux]
``{m}_lognu``       log ν_c     model m's fitted log₁₀ ν_c [d⁻¹]
``{m}_err``         σ(log ν_c)  its error from the inverse Hessian of −log L [dex]
``{m}_nll``         −log L      at the best fit [nat]
``truth_nu``        ν_c^true    the truth's ν_c [d⁻¹] (NaN for kepler)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A60, "The template as a measuring stick: injection tests";
PLAN T1.6V.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .registry import task

KINDS = ("kepler", "N", "P", "T")
MODELS = ("one", "template", "free")
MASKED = 1e6                                    # the error of an epoch with no Kepler point: no information
MICROHERTZ_PER_DAY = 1e6 / 86400.0
NU_RANGE = (0.02, 10.0)                         # µHz: ν_c's bounds
START_RANGE = (0.05, 5.0)                       # µHz: the starts' grid


def floats(text: str) -> list[float]:
    return [float(v) for v in str(text).split(",") if v.strip()]


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def load_input(path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def mocks(inp: dict, sigmas, realizations: int) -> list[tuple]:
    """Every mock as (kind, star, set, σ index, realization), in a fixed order: by set, then kind, star, σ, r."""
    sets = [str(s) for s in inp["sets"]]
    out = []
    for j, _ in enumerate(sets):
        for k, kind in enumerate(KINDS):
            has = np.ones(inp["kic"].size, bool) if kind == "kepler" else inp[f"has_{kind}"].astype(bool)
            for s in np.flatnonzero(has):
                for q in range(len(sigmas)):
                    for r in range(realizations):
                        out.append((k, int(s), j, q, r))
    return out


def terms_of(inp: dict, kind: str, star: int) -> np.ndarray:
    a, n = int(inp[f"start_{kind}"][star]), int(inp[f"count_{kind}"][star])
    return inp[f"terms_{kind}"][a:a + n]


def model_fit(t, model: str):
    """The fit of ``model`` on epochs t (``LightCurveFit``: numpy, nothing compiled; the errors given per call)."""
    from ..validation import misspecification as ms
    free = ("log_nu_c", "log_linewidth", "log_amplitude", "jitter")
    if model == "free":
        free = ("log_nu_c", "log_linewidth", "shape", "log_dnu_factor", "log_amplitude", "jitter")
    return ms.LightCurveFit(t, free=free)


def model_hold(model: str) -> dict:
    return {"log_nu_c": -1.0, "log_linewidth": -2.0, "shape": 0.0 if model == "one" else 1.0, "log_dnu_factor": 0.0,
            "log_amplitude": -2.0, "error_scale": 1.0, "jitter": 0.0}


def starts_and_bounds(model: str, y, sig, n_starts: int):
    """The same grid of ν_c starts for every model (Q = 10, the rms of the data's excess over the noise), and the
    bounds: ν_c over ``NU_RANGE``, Γ below 2 ν_c's ceiling (a wall beyond the model's domain), A, jitter, s, log c."""
    ok = sig < MASKED / 10
    excess = max(float(np.var(y[ok]) - np.mean(sig[ok] ** 2)), float(np.mean(sig[ok] ** 2)) * 0.1)
    la = float(np.clip(0.5 * np.log10(excess), -4.9, -0.1))
    grid = np.log10(np.geomspace(*START_RANGE, n_starts) / MICROHERTZ_PER_DAY)
    starts = []
    for x0 in grid:
        p = [x0, x0 - 1.0, la, 1e-4] if model != "free" else [x0, x0 - 1.0, 0.5, 0.0, la, 1e-4]
        starts.append(p)
    lo, hi = (np.log10(v / MICROHERTZ_PER_DAY) for v in NU_RANGE)
    b = [(lo, hi), (lo - 4.0, hi + 0.3), (-5.0, 0.0), (0.0, 0.05)]
    if model == "free":
        b = [(lo, hi), (lo - 4.0, hi + 0.3), (0.0, 1.0), (-0.5, 0.5), (-5.0, 0.0), (0.0, 0.05)]
    return starts, b


def make_mock(inp: dict, kind: str, star: int, set_name: str, sigma: float, seed: int):
    """(t, y, per-epoch errors, the truth's ν_c [d⁻¹] or NaN) of one mock (module docstring)."""
    from ..validation import misspecification as ms
    rng = np.random.default_rng(seed)
    if kind == "kepler":
        t = np.asarray(inp[f"tk_{set_name}"], float)
        flux = np.asarray(inp[f"k_{set_name}"][star], float)
        ok = np.isfinite(flux)
        sig = np.where(ok, sigma, MASKED)
        y = np.where(ok, flux + sigma * rng.standard_normal(t.size), 0.0)
        return t, y, sig, np.nan
    t = np.asarray(inp[f"t_{set_name}"], float)
    K = ms.sho_covariance_numpy(t, [tuple(r) for r in terms_of(inp, kind, star)])
    L = np.linalg.cholesky(K + 1e-14 * np.eye(t.size))
    y = L @ rng.standard_normal(t.size) + sigma * rng.standard_normal(t.size)
    return t, y, np.full(t.size, sigma), float(inp[f"nu_{kind}"][star])


@task("template-injection")
def template_injection(ctx, mocks_file: str = "", sigmas: str = "0.001,0.004,0.016", realizations: int = 5,
                       n_starts: int = 24, seed: int = 77, limit: int = 0):
    """This index's share of the mocks (module docstring); ``limit`` > 0 fits only the first ``limit`` (tests)."""
    if not mocks_file:
        raise ValueError("template-injection needs --mocks-file")
    inp = load_input(_path(ctx, mocks_file))
    sig_list = floats(sigmas)
    sets = [str(s) for s in inp["sets"]]
    todo = mocks(inp, sig_list, realizations)[ctx.index::ctx.count]
    if limit > 0:
        todo = todo[:limit]
    fits = {}
    rows = []
    for k, star, j, q, r in todo:
        kind, set_name, sigma = KINDS[k], sets[j], sig_list[q]
        mock_seed = seed * 1_000_003 + (((k * 1000 + star) * 100 + j) * 10 + q) * 100 + r
        t, y, sig, truth_nu = make_mock(inp, kind, star, set_name, sigma, mock_seed)
        row = {"kind": k, "star": star, "kic": int(inp["kic"][star]), "set": j, "sigma": sigma, "realization": r,
               "epochs": int(np.sum(sig < MASKED / 10)), "numax_yu": float(inp["numax_yu"][star]),
               "truth_nu": truth_nu}
        found = {}
        for m in MODELS:
            key = (set_name, kind == "kepler", m)
            if key not in fits:
                fits[key] = model_fit(t, m)
            starts, bounds = starts_and_bounds(m, y, sig, n_starts)
            if m == "free":         # also from the nested models' optima (s = 0 and s = 1 at c = 1), so that the model
                for sub, shape in (("one", 0.0), ("template", 1.0)):    # containing them is never worse than they
                    q = found.get(sub)
                    if q is not None and np.all(np.isfinite(q)):
                        starts = starts + [[q[0], q[1], shape, 0.0, q[2], q[3]]]
            res = fits[key].fit_light_curve(y, model_hold(m), starts, bounds, sigma=sig)
            found[m] = res["p"]
            p = res["p"]
            row.update({f"{m}_lognu": float(p[0]), f"{m}_err": float(np.sqrt(res["cov"][0, 0]))
                        if np.isfinite(res["cov"][0, 0]) and res["cov"][0, 0] > 0 else np.nan,
                        f"{m}_nll": res["nll"], f"{m}_loggamma": float(p[1]), f"{m}_logamp": float(p[-2]),
                        f"{m}_jitter": float(p[-1]), f"{m}_converged": res["converged"],
                        f"{m}_starts_ok": res["starts_ok"]})
            if m == "free":
                row.update({"free_shape": float(p[2]), "free_logc": float(p[3])})
        rows.append(row)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    table = {k: np.array([r[k] for r in rows]) for k in rows[0]} if rows else {"kind": np.zeros(0, int)}
    tmp = ctx.output_dir / f"rows_{ctx.index:03d}.tmp.npz"
    np.savez(tmp, **table)
    tmp.replace(ctx.output_dir / f"rows_{ctx.index:03d}.npz")
    return {"mocks": len(rows)}


@task("template-injection-summary")
def template_injection_summary(ctx, from_stage: str = "fits", from_count: int = 0):
    """The shards into ``results.npz`` (module docstring)."""
    if from_count < 1:
        raise ValueError("template-injection-summary needs --from-count")
    files = [ctx.stage_dir(from_stage) / f"rows_{i:03d}.npz" for i in range(from_count)]
    missing = [i for i, f in enumerate(files) if not f.exists()]
    if missing:
        raise RuntimeError(f"stage {from_stage}: shards {missing} are missing")
    parts = [dict(np.load(f)) for f in files]
    parts = [p for p in parts if p.get("kind", np.zeros(0)).size]
    shared = {"edges"}                              # one per shard, the same in all (injection-coverage's bins)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k not in shared}
    out.update({k: parts[0][k] for k in shared if k in parts[0]})
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / "results.npz", **out)
    return {"rows": int(out["kind"].size)}
