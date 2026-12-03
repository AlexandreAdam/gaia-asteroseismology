"""
Study 109: does the jitter count the blends twice? (Alexandre, 2026-12-03; the DR4 runbook's "Open, the model".)

The instrument fit reads the quiet stars with a mean, the drift, white noise and outliers only; a giant's likelihood adds
the field-of-view offset and the blend harmonics (``object_nuisance.standard_nuisance``: cos/sin 2kψ, k = 1…3, per field
of view, prior scale τ). Whatever a quiet star owes to a neighbour that comes and goes with the scan angle is then read
as jitter, and a giant pays for it twice. This study fits the quiet stars both ways, on their clean files (which carry
each transit's field of view and ψ), and asks where the sky factor's crowding part goes.

Per quiet star, G only, rows centred on the reference flux (``evidence_pipeline.centred_rows``), epochs beyond 5 MAD
from the median dropped first (the outlier component's job, kept out of the comparison):

    y ~ N(0, D + X Λ Xᵀ),   D = diag(σ_i² + j²),

with X the G offset and, in the model "+ columns", the field-of-view offset and the blend harmonics, Λ their prior
variances (the blend harmonics' τ², on a grid ``TAUS``). Per star and per (j, τ) the log evidence log L(j, τ) (Woodbury:
the p × p system, p ≤ 14). Per group of stars (density tercile of their sky pixel × G bin):

* the jitter without the columns, ĵ_0 = argmax_j Σ_k log L_k(j, τ = 0, no FoV column), and with them, ĵ_c at the
  giants' prior (τ = ``DEFAULT_BLEND_SCALE``) and at the group's best τ;
* the share of stars whose evidence prefers the columns (Bayes factor > ``BF_MIN``);
* the blend scale's population distribution, a scale mixture over ``TAUS`` with weights w_m fitted by EM on the stars'
  evidences at ĵ_c: p(τ) = Σ_m w_m δ(τ − τ_m), the empirical prior the giants could take (the physical prior's test).

If ĵ_c in the densest tercile falls back to the sparse terciles' value, the crowding excess was blend harmonics: the
instrument fit should carry the columns. If it stays, it is white crowding noise: the jitter is the right place.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``JITTERS``         j           the jitter grid [relative flux]
``TAUS``            τ           the blend harmonics' prior scale grid [relative flux]
``log_ev``          log L       a star's log evidence on (j, τ)
``w``               w_m         the scale mixture's weights on ``TAUS``
==================  ==========  ===============================================================

Reads the clean quiet files ``data/runs/dr4-campaign-v0/clean-quiet/clean_<k>.h5`` (fetched; ``BATCHES``) and the
pre-cut's slim copy for the density; writes ``data/quiet_blend_test.npz`` and the numbers ``qb…``.

Reference: the model and the code (notes/model), Chapter B3, "Blends"; the lab notebook (notes/lab_notebook), Chapter
A71; the DR4 runbook's instrument findings.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_support as support  # noqa: E402

RUN = support.DATA / "runs" / "dr4-campaign-v0"
CLEAN = RUN / "clean-quiet"
PRECUT = support.DATA / "runs" / "dr4-mirror-slim-ap-v0" / "slim" / "precut.npz"
BATCHES = range(50)                # ~50 000 quiet stars, ~35 min on the laptop (0.04 s a star)
JITTERS = np.geomspace(2e-4, 6e-3, 31)
TAUS = np.array([0.0, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2])
BF_MIN = 3.0                    # log Bayes factor for "the columns are wanted"
G_BINS = (7.5, 10.5, 11.6, 13.5)
LEVEL = 4


def star_rows(lc):
    """(y, σ, fov, ψ) of a star's G rows, centred, the epochs beyond 5 MAD dropped; None without fov or ψ."""
    from gaia_asteroseismology.star_inference.evidence_pipeline import centred_rows
    t, band, y, sigma, fov, psi = centred_rows(lc)
    if fov is None or psi is None:
        return None
    g = band == 0
    y, sigma, fov, psi = y[g], sigma[g], np.asarray(fov)[g], np.asarray(psi)[g]
    med = np.median(y)
    mad = 1.4826 * np.median(np.abs(y - med))
    keep = np.abs(y - med) <= 5 * max(mad, 1e-12)
    return y[keep], sigma[keep], fov[keep].astype(int), psi[keep]


def log_evidence(y, sigma, X, prior_var, jitters) -> np.ndarray:
    """log N(y; 0, D + X Λ Xᵀ) for each jitter, D = diag(σ² + j²) (Woodbury)."""
    out = np.empty(len(jitters))
    n = y.size
    for i, j in enumerate(jitters):
        d = sigma**2 + j**2
        Xd = X / d[:, None]
        A = np.diag(1.0 / prior_var) + X.T @ Xd
        b = Xd.T @ y
        L = np.linalg.cholesky(A)
        z = np.linalg.solve(L, b)
        quad = np.sum(y**2 / d) - z @ z
        logdet = np.sum(np.log(d)) + 2 * np.sum(np.log(np.diag(L))) + np.sum(np.log(prior_var))
        out[i] = -0.5 * (quad + logdet + n * np.log(2 * np.pi))
    return out


def star_evidences(y, sigma, fov, psi) -> np.ndarray:
    """log L on (model, τ, j): model 0 the instrument fit's (the G offset only), model 1 + the FoV offset and the
    harmonics at each τ (τ = 0: the FoV offset alone)."""
    from gaia_asteroseismology.star_inference.object_nuisance import (
        band_offsets,
        fov_offsets,
        scan_harmonics,
    )
    band = np.zeros(y.size, int)
    base = band_offsets(band)
    out = np.full((2, TAUS.size, JITTERS.size), np.nan)
    out[0, 0] = log_evidence(y, sigma, base.X, base.prior_var, JITTERS)
    fo = base + fov_offsets(band, fov)
    for m, tau in enumerate(TAUS):
        cols = fo if tau == 0 else fo + scan_harmonics(band, fov, psi, tau)
        out[1, m] = log_evidence(y, sigma, cols.X, cols.prior_var, JITTERS)
    return out


def run(batches=BATCHES, clean=CLEAN, precut=PRECUT) -> dict:
    """Every star's evidences, with its G, colour, sky pixel and the pixel's density."""
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    rec = {"source_id": [], "G": [], "bp_rp": [], "n": [], "log_ev": []}
    for k in batches:
        path = Path(clean) / f"clean_{k:04d}.h5"
        if not path.exists():
            continue
        lcf = read_lightcurves(path)
        for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True):
            rows = star_rows(lc)
            if rows is None or rows[0].size < 30:
                continue
            rec["source_id"].append(src.source_id)
            rec["G"].append(src.G)
            rec["bp_rp"].append(src.bp_rp)
            rec["n"].append(rows[0].size)
            rec["log_ev"].append(star_evidences(*rows))
        print(f"batch {k}: {len(rec['source_id'])} stars so far", flush=True)
    out = {k: np.asarray(v) for k, v in rec.items()}
    pix = (out["source_id"] // 2**35) >> (2 * (12 - LEVEL))
    with np.load(precut) as f:
        ppix = (np.asarray(f["source_id"], np.int64) // 2**35) >> (2 * (12 - LEVEL))
    out["density"] = np.bincount(ppix, minlength=12 * 4**LEVEL)[pix]
    return out


def mixture_weights(log_ev_tau: np.ndarray, iterations: int = 200) -> np.ndarray:
    """EM for the weights of a scale mixture over ``TAUS`` given each star's log L(τ_m) at a fixed jitter."""
    w = np.full(log_ev_tau.shape[1], 1.0 / log_ev_tau.shape[1])
    for _ in range(iterations):
        a = log_ev_tau + np.log(np.maximum(w, 1e-300))
        a -= a.max(1, keepdims=True)
        r = np.exp(a)
        r /= r.sum(1, keepdims=True)
        w = r.mean(0)
    return w


def summarise(res: dict) -> dict:
    """Per (density tercile, G bin): ĵ without and with the columns, the stars wanting them, the τ mixture."""
    tau0 = int(np.argmin(np.abs(TAUS - 0.03)))
    q = np.quantile(res["density"], [1 / 3, 2 / 3])
    dens = np.digitize(res["density"], q)
    gbin = np.digitize(res["G"], G_BINS[1:-1])
    groups = {}
    for d in range(3):
        for g in range(len(G_BINS) - 1):
            k = (dens == d) & (gbin == g)
            if k.sum() < 50:
                continue
            ev = res["log_ev"][k]
            j0 = JITTERS[np.argmax(ev[:, 0, 0].sum(0))]
            j_fixed = JITTERS[np.argmax(ev[:, 1, tau0].sum(0))]
            mix_ev = np.logaddexp.reduce(ev[:, 1] + np.log(1.0 / TAUS.size), axis=1)     # (stars, j), uniform w
            jm = int(np.argmax(mix_ev.sum(0)))
            w = mixture_weights(ev[:, 1, :, jm])
            j_mix = JITTERS[np.argmax(np.logaddexp.reduce(ev[:, 1] + np.log(np.maximum(w, 1e-300))[None, :, None],
                                                          axis=1).sum(0))]
            best0 = ev[:, 0, 0].max(1)
            best1 = np.logaddexp.reduce(ev[:, 1] + np.log(np.maximum(w, 1e-300))[None, :, None], axis=1).max(1)
            groups[(d, g)] = {"stars": int(k.sum()), "j_none": float(j0), "j_fixed_prior": float(j_fixed),
                              "j_mixture": float(j_mix), "weights": w.tolist(),
                              "share_wanting_columns": float(np.mean(best1 - best0 > BF_MIN)),
                              "density_median": float(np.median(res["density"][k]))}
    return groups


def per_star_summary(res: dict) -> dict:
    """Per (density tercile, G bin): each star's own best jitter without the columns and with the blend harmonics under
    a uniform mixture over ``TAUS``; their medians (the typical star) and rms (what a bin's fit, dominated by the
    tails, sees), and the share preferring the columns (log Bayes factor > ``BF_MIN``)."""
    q = np.quantile(res["density"], [1 / 3, 2 / 3])
    dens = np.digitize(res["density"], q)
    gbin = np.digitize(res["G"], G_BINS[1:-1])
    ev = res["log_ev"]
    mix = np.logaddexp.reduce(ev[:, 1] + np.log(1.0 / TAUS.size), axis=1)          # (stars, j)
    j_none, j_mix = JITTERS[np.argmax(ev[:, 0, 0], 1)], JITTERS[np.argmax(mix, 1)]
    want = mix.max(1) - ev[:, 0, 0].max(1) > BF_MIN
    out = {}
    for d in range(3):
        for g in range(len(G_BINS) - 1):
            k = (dens == d) & (gbin == g)
            out[(d, g)] = {"stars": int(k.sum()), "median_none": float(np.median(j_none[k])),
                           "median_mix": float(np.median(j_mix[k])), "rms_none": float(np.sqrt(np.mean(j_none[k] ** 2))),
                           "rms_mix": float(np.sqrt(np.mean(j_mix[k] ** 2))), "want": float(np.mean(want[k])),
                           "density": float(np.median(res["density"][k]))}
    return out


def main():
    res = dict(np.load(support.DATA / "quiet_blend_test.npz")) if "--reuse" in sys.argv[1:] else run()
    support.DATA.mkdir(parents=True, exist_ok=True)
    np.savez(support.DATA / "quiet_blend_test.npz", **res)
    groups = summarise(res)
    print(f"{res['source_id'].size} quiet stars; jitter [ppt] without / with the columns (giants' prior, mixture)")
    print("density  G bin        stars  j_none  j_fixed  j_mix  wanting  weights on τ =", TAUS.tolist())
    for (d, g), v in sorted(groups.items()):
        print(f"{['sparse', 'middle', 'dense'][d]:7s}  {G_BINS[g]:.1f}-{G_BINS[g + 1]:.1f}  {v['stars']:6d}  "
              f"{1e3 * v['j_none']:6.2f}  {1e3 * v['j_fixed_prior']:7.2f}  {1e3 * v['j_mixture']:5.2f}  "
              f"{100 * v['share_wanting_columns']:6.1f} %  {np.round(v['weights'], 3).tolist()}")
    nums = {"qbStars": f"{res['source_id'].size:,}".replace(",", r"\,")}
    for (d, g), v in groups.items():
        key = f"qb{['Sparse', 'Middle', 'Dense'][d]}{['Bright', 'Eleven', 'Faint'][g]}"
        nums.update({f"{key}JNone": f"{1e3 * v['j_none']:.2f}", f"{key}JFixed": f"{1e3 * v['j_fixed_prior']:.2f}",
                     f"{key}JMix": f"{1e3 * v['j_mixture']:.2f}", f"{key}Wanting": f"{100 * v['share_wanting_columns']:.1f}"})
    for (d, g), v in per_star_summary(res).items():
        key = f"qb{['Sparse', 'Middle', 'Dense'][d]}{['Bright', 'Eleven', 'Faint'][g]}"
        nums.update({f"{key}RmsNone": f"{1e3 * v['rms_none']:.2f}", f"{key}RmsMix": f"{1e3 * v['rms_mix']:.2f}",
                     f"{key}Median": f"{1e3 * v['median_none']:.2f}", f"{key}Want": f"{100 * v['want']:.1f}"})
    support.replace_numbers("qb", nums)
    return res, groups


if __name__ == "__main__":
    main()
