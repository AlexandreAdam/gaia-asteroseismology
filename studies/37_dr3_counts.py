"""
Study 37: Gaia DR3's red giants against the forecast's Galaxy model. (notes/forecast.tex, "What DR3 says".)

The forecast (study 36) predicts how many luminous giants Gaia sees, from standard values for the Galaxy and simple laws
of stellar evolution. DR3 counts them. Two aggregate queries to the Gaia archive (counts in bins, not stars):

  A  the giants with a reliable distance: parallax at least 5 times its error, RUWE < 1.4, G ∈ [6, 14],
     G_BP − G_RP > 1, and the absolute magnitude from the parallax, M_G' = G + 5 log₁₀ ϖ − 10 (ϖ in mas, extinction not
     corrected), below 1, written ϖ < 10^{(11 − G)/5} so that no logarithm meets a non-positive parallax: counted by G,
     colour, M_G' and |b|;
  B  every red source, G ∈ [6, 14], G_BP − G_RP > 1, by G, colour and |b|, whatever its distance (dwarfs included).

The model is put through the same cuts: each drawn giant's observed colour (``stars.colours`` and a reddening
E(BP − RP) = 0.42 A_V), its M_G' from its observed G and the parallax DR3 would report (the true one, DR3's zero-point offset of
−0.017 mas, and noise at DR3's parallax error), and the parallax requirement with DR3's
parallax error, σ_ϖ ≈ 0.02 mas below G = 13 rising to 0.04 at 15 (Lindegren et al. 2021, roughly; to refine). The
comparison, by G and by M_G', says whether the model's normalization and luminosity function hold, and by how much to
rescale them.

**The calibration** (``--calibrate``): the model's three least certain pieces fitted to DR3 by the Poisson deviance of
two sets of counts in bins of M_G' from −4.5 to −1.5: within 2 kpc and |b| ≥ 20° (parallaxes excellent, little dust:
the bright end's shape and normalization), and at |b| < 10° with G ∈ [8, 13] (the dust in the plane). The pieces: the
AGB's weight, a steepening of the luminosity function above a break, 10^{−κ (log L − break)}, and the dust's absorption per
kpc. The model is drawn once; the luminosity function's parameters reweight its stars, the dust re-observes them.

Usage: ``python studies/37_dr3_counts.py --fetch`` (the queries, minutes on the archive; cached in data/dr3_counts.npz),
``python studies/37_dr3_counts.py`` (the comparison: figure af01, numbers ``drCmp…``), and ``--calibrate`` (figure af02,
numbers ``drFit…``).
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import study_support as support

QUERY_A = """
SELECT FLOOR(phot_g_mean_mag*4)/4 AS g_bin, FLOOR(bp_rp*4)/4 AS c_bin,
       FLOOR((phot_g_mean_mag + 5*LOG10(parallax) - 10)*2)/2 AS mg_bin,
       FLOOR(ABS(b)/10)*10 AS b_bin, COUNT(*) AS n
FROM gaiadr3.gaia_source
WHERE phot_g_mean_mag BETWEEN 6 AND 14 AND bp_rp > 1.0
  AND parallax > 0 AND parallax_over_error > 5 AND ruwe < 1.4
  AND parallax < POWER(10, (11 - phot_g_mean_mag) / 5)
GROUP BY g_bin, c_bin, mg_bin, b_bin
"""
QUERY_B = """
SELECT FLOOR(phot_g_mean_mag*4)/4 AS g_bin, FLOOR(bp_rp*4)/4 AS c_bin,
       FLOOR(ABS(b)/10)*10 AS b_bin, COUNT(*) AS n
FROM gaiadr3.gaia_source
WHERE phot_g_mean_mag BETWEEN 6 AND 14 AND bp_rp > 1.0
GROUP BY g_bin, c_bin, b_bin
"""
CACHE = support.ROOT / "data" / "dr3_counts.npz"
E_BPRP_OVER_A_V = 0.42
G_EDGES = np.arange(6.0, 14.01, 0.25)
MG_EDGES = np.arange(-5.0, 1.01, 0.5)
BIG = {"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
       "legend.fontsize": 14}


def fetch():
    """Run both queries on the Gaia archive (anonymously) and cache the counts as plain arrays."""
    from astroquery.gaia import Gaia
    out = {}
    for name, query in (("a", QUERY_A), ("b", QUERY_B)):
        t0 = time.time()
        table = Gaia.launch_job_async(query.strip()).get_results()
        for col in table.colnames:
            out[f"{name}_{col}"] = np.asarray(table[col], float)
        print(f"query {name.upper()}: {len(table)} bins, {int(np.sum(table['n']))} sources, {time.time() - t0:.0f} s")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, query_a=QUERY_A.strip(), query_b=QUERY_B.strip(), **out)


PARALLAX_ZERO_POINT = -0.017                       # mas: DR3's parallaxes run small by this (Lindegren et al. 2021)


def observed_parallax(dist, g, eps):
    """The parallax DR3 would report [mas]: the true one, the zero-point offset, and noise at DR3's error for G."""
    return 1000.0 / dist + PARALLAX_ZERO_POINT + parallax_error(g) * eps


def parallax_error(g):
    """DR3's parallax error [mas] against G, roughly (module docstring)."""
    return np.interp(g, [6.0, 13.0, 15.0, 17.0], [0.02, 0.02, 0.04, 0.10])


def model():
    """The forecast's drawn giants (study 36), through query A's cuts."""
    spec = importlib.util.spec_from_file_location("forecast", Path(__file__).parent / "36_forecast.py")
    fc = importlib.util.module_from_spec(spec)
    sys.modules["forecast"] = fc
    spec.loader.exec_module(fc)
    from gaia_asteroseismology.stars.colours import colour_of_teff
    s = fc.draw(np.random.default_rng(fc.SEED))
    a_v = fc.extinction_g(s["dist"], s["b"]) / fc.A_G_OVER_A_V
    colour = colour_of_teff(s["teff"]) + E_BPRP_OVER_A_V * a_v
    parallax = observed_parallax(s["dist"], s["G"], np.random.default_rng(fc.SEED + 1).standard_normal(s["G"].size))
    mg = s["G"] + 5 * np.log10(np.maximum(parallax, 1e-9)) - 10
    keep = ((s["G"] >= 6) & (s["G"] <= 14) & (colour > 1.0) & (parallax > 0)
            & (parallax / parallax_error(s["G"]) > 5) & (mg < 1.0))
    return s, colour, mg, keep


def counts_by(values, weights, edges):
    h, _ = np.histogram(values, edges, weights=weights)
    return h


def compare(cache, s, colour, mg, keep):
    a_g, a_mg, a_n = cache["a_g_bin"], cache["a_mg_bin"], cache["a_n"]
    lum = a_mg < -1.5                                                        # roughly log L > 2.5 for these colours
    dr3_g = counts_by(a_g[lum] + 0.125, a_n[lum], G_EDGES)                   # like for like: the model holds log L ≥ 2.5
    mod_g = counts_by(s["G"][keep & (mg < -1.5)], s["weight"][keep & (mg < -1.5)], G_EDGES)
    bright = (a_g >= 8) & (a_g < 13)
    dr3_mg = counts_by(a_mg[bright] + 0.25, a_n[bright], MG_EDGES)
    sel = keep & (s["G"] >= 8) & (s["G"] < 13)
    mod_mg = counts_by(mg[sel], s["weight"][sel], MG_EDGES)
    return {"dr3_g": dr3_g, "mod_g": mod_g, "dr3_mg": dr3_mg, "mod_mg": mod_mg,
            "ratio_window": float(a_n[bright].sum() / s["weight"][sel].sum()),
            "ratio_lum": float(a_n[bright & lum].sum() / s["weight"][sel & (mg < -1.5)].sum()),
            "dr3_window": float(a_n[bright].sum()), "dr3_lum": float(a_n[bright & lum].sum()),
            "red_all": float(cache["b_n"][(cache["b_g_bin"] >= 8) & (cache["b_g_bin"] < 13)].sum())}


def figure(c):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        g = 0.5 * (G_EDGES[1:] + G_EDGES[:-1])
        axes[0].step(g, c["dr3_g"], where="mid", lw=3, color=support.COLORS[3], label="Gaia DR3")
        axes[0].step(g, c["mod_g"], where="mid", lw=3, color=support.COLORS[0], label="model")
        axes[0].set(yscale="log", xlabel="G [mag]", ylabel="giants per 0.25 mag", title=r"$M_G' < -1.5$")
        m = 0.5 * (MG_EDGES[1:] + MG_EDGES[:-1])
        axes[1].step(m, c["dr3_mg"], where="mid", lw=3, color=support.COLORS[3], label="Gaia DR3")
        axes[1].step(m, c["mod_mg"], where="mid", lw=3, color=support.COLORS[0], label="model")
        axes[1].set(yscale="log", xlabel=r"$M_G'$ (from parallax, extinction included)", ylabel="giants per 0.5 mag")
        axes[1].invert_xaxis()
        for ax in axes:
            ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "af01_dr3_counts.pdf")
        plt.close(fig)


# --- the calibration: the model fitted to DR3 in colour and absolute magnitude ------------------------------------------
# Colour from temperature for giants: Casagrande et al. 2021 (MNRAS 507, 2684), Eq. 1 and Table 2 (EDR3, (BP − RP)₀),
# valid for giants over (BP − RP)₀ ∈ [0.20, 2.55]; redder stars go to one last bin, counted but not given a colour.
CASAGRANDE = {"a0": 7981.0, "a1": -4138.3457, "a2": 1264.9366, "a3": -130.4388, "a5": 285.8393, "a6": -324.2196,
              "a7": 106.8511, "a8": -4.9825, "a10": 4.5138, "a11": -203.7774, "a12": 126.6981, "a13": -14.7442,
              "a14": 40.7376}
CASAGRANDE_RED = 2.55
FIT_MG = np.arange(-4.5, -1.49, 0.5)              # M_G' bins (the model holds only log L ≥ 2.5: brighter than ≈ −1.5)
FIT_COLOUR = np.array([1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5])   # redder stars, in DR3 and in the model, are left out:
                                                               # no colour relation or BC_G covers them (M giants)
GRID = {"teff": (3300.0, 3400.0, 3500.0, 3600.0, 3700.0, 3800.0, 3900.0, 4000.0),
        "slope": (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14), "dust": (0.5, 0.65, 0.8, 1.0, 1.2, 1.5),
        "agb": (0.0, 0.05, 0.1, 0.25, 0.5), "kappa": (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5)}


def teff_casagrande(x, logg, feh):
    """T_eff from (BP − RP)₀, log g and [Fe/H] (Casagrande et al. 2021, Eq. 1; EDR3 coefficients, no X⁵ terms)."""
    a = CASAGRANDE
    return (a["a0"] + a["a1"] * x + a["a2"] * x**2 + a["a3"] * x**3
            + logg * (a["a5"] + a["a6"] * x + a["a7"] * x**2 + a["a8"] * x**3)
            + feh * (a["a10"] + a["a11"] * x + a["a12"] * x**2 + a["a13"] * x**3) + a["a14"] * feh * logg * x)


def colour_casagrande(teff, logg, feh):
    """(BP − RP)₀ for a giant, by bisection on the relation's valid range; +inf where the star is cooler than its red
    end (it goes to the last bin), and the blue end where hotter."""
    lo, hi = np.full_like(teff, 0.2), np.full_like(teff, CASAGRANDE_RED)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        hotter = teff_casagrande(mid, logg, feh) > teff                  # T falls with colour over the range
        lo, hi = np.where(hotter, mid, lo), np.where(hotter, hi, mid)
    colour = 0.5 * (lo + hi)
    return np.where(teff < teff_casagrande(CASAGRANDE_RED, logg, feh), np.inf, colour)


def dr3_targets(cache):
    """DR3's counts in cells of colour and M_G': within 2 kpc and |b| ≥ 20° (little dust, excellent parallaxes), and at
    |b| < 10° with G ∈ [8, 13] (the selection's stars, and the dust)."""
    g, mgb, b, n = cache["a_g_bin"] + 0.125, cache["a_mg_bin"] + 0.25, cache["a_b_bin"], cache["a_n"]
    colour = cache["a_c_bin"] + 0.125
    local = (g - mgb < 5 * np.log10(2000.0) - 5) & (b >= 20)
    plane = (b < 10) & (g >= 8) & (g < 13)
    return {k: np.histogram2d(colour[m], mgb[m], [FIT_COLOUR, FIT_MG], weights=n[m])[0]
            for k, m in (("local", local), ("plane", plane))}


def model_arrays():
    """The model drawn once (study 36's current parameters), restricted to the stars either target could hold."""
    spec = importlib.util.spec_from_file_location("forecast", Path(__file__).parent / "36_forecast.py")
    fc = importlib.util.module_from_spec(spec)
    sys.modules["forecast"] = fc
    spec.loader.exec_module(fc)
    s = fc.draw(np.random.default_rng(fc.SEED))
    s["parallax_eps"] = np.random.default_rng(fc.SEED + 1).standard_normal(s["G"].size)
    absb = np.degrees(np.abs(s["b"]))
    keep = ((s["dist"] < 4000.0) & (absb >= 20)) | (absb < 10)          # 4 kpc: parallax errors move stars inside 2
    s = {k: v[keep] for k, v in s.items()}
    s["absb"] = absb[keep]
    s["rgb"] = ((s["log_l"] <= fc.LOG_L_TIP) & (s["mass"] <= fc.MASS_NO_RGB_TIP)).astype(float)
    s["agb"] = (s["log_l"] <= fc.LOG_L_AGB_END + 0.01).astype(float)      # the draw jitters within the grid's last cell
    s["base"] = (s["rgb"] + fc.AGB_WEIGHT * s["agb"]) * fc.steepening(s["log_l"])
    s["a_g0"] = fc.extinction_g(s["dist"], s["b"]) / fc.DUST_A_V          # per unit of dust
    return s, fc


def observe(s, fc, teff_at_l3, slope, dust):
    """Each star's cell index in each target (−1: outside), for a giant branch (T₃, s) and dust a_V."""
    teff = fc.giant_teff(s["log_l"], s["feh"], s["teff_eps"], teff_at_l3, slope)
    m_g = 4.74 - 2.5 * s["log_l"] - fc.bolometric_correction(teff)
    a_g = s["a_g0"] * dust
    g = m_g + 5 * np.log10(s["dist"] / 10.0) + a_g
    logg = np.log10(s["mass"]) + 4 * np.log10(teff / 5772.0) - s["log_l"] + 4.438
    colour = colour_casagrande(teff, logg, s["feh"]) + E_BPRP_OVER_A_V * a_g / fc.A_G_OVER_A_V
    parallax = observed_parallax(s["dist"], g, s["parallax_eps"])
    mg = g + 5 * np.log10(np.maximum(parallax, 1e-9)) - 10
    ci = np.searchsorted(FIT_COLOUR, colour, side="right") - 1
    mi = np.searchsorted(FIT_MG, mg, side="right") - 1
    inside = (ci >= 0) & (ci < len(FIT_COLOUR) - 1) & (mi >= 0) & (mi < len(FIT_MG) - 1)
    keep = inside & (g >= 6) & (g <= 14) & (parallax > 0) & (parallax / parallax_error(g) > 5)
    cell = np.where(keep, ci * (len(FIT_MG) - 1) + mi, -1)
    local = keep & (parallax > 0.5) & (s["absb"] >= 20)                  # within 2 kpc by the parallax, as for DR3
    plane = keep & (s["absb"] < 10) & (g >= 8) & (g < 13)
    return {"local": np.where(local, cell, -1), "plane": np.where(plane, cell, -1)}


def weights(s, fc, agb, kappa):
    """The stars' weights for an AGB weight and a steepening above study 36's break (reweighting the one draw)."""
    return s["weight"] * (s["rgb"] + agb * s["agb"]) * fc.steepening(s["log_l"], None, kappa) / s["base"]


def model_counts(cells, w):
    size = (len(FIT_COLOUR) - 1) * (len(FIT_MG) - 1)
    return {k: np.bincount(c[c >= 0], weights=w[c >= 0], minlength=size).reshape(len(FIT_COLOUR) - 1, -1)
            for k, c in cells.items()}


def deviance(data, model):
    d, m = np.asarray(data, float), np.maximum(np.asarray(model, float), 1e-9)
    return float(2 * np.sum(m - d + np.where(d > 0, d * np.log(np.maximum(d, 1e-300) / m), 0.0)))


def total_deviance(data, model):
    return deviance(data["local"], model["local"]) + deviance(data["plane"], model["plane"])


def calibrate(cache):
    """The grid's best (T₃, s, a_V, a_AGB, κ) by the Poisson deviance of both targets' cells; the temperatures and the
    dust re-observe the drawn stars, the AGB weight and κ reweight them."""
    s, fc = model_arrays()
    data = dr3_targets(cache)
    rows = []
    for teff_at_l3 in GRID["teff"]:
        for slope in GRID["slope"]:
            for dust in GRID["dust"]:
                cells = observe(s, fc, teff_at_l3, slope, dust)
                for agb in GRID["agb"]:
                    for kappa in GRID["kappa"]:
                        rows.append((total_deviance(data, model_counts(cells, weights(s, fc, agb, kappa))),
                                     teff_at_l3, slope, dust, agb, kappa))
    rows.sort()
    best = rows[0]
    u = fc.UNCALIBRATED                                                     # the forecast before any fit
    before = model_counts(observe(s, fc, u["TEFF_AT_L3"], u["TEFF_SLOPE"], u["DUST_A_V"]),
                          weights(s, fc, u["AGB_WEIGHT"], u["LF_STEEPEN"]))
    fit = model_counts(observe(s, fc, *best[1:4]), weights(s, fc, *best[4:]))
    best_flat = min(r for r in rows if r[5] == 0.0)                         # the best without any steepening
    return {"best": best, "best_flat": best_flat, "start": total_deviance(data, before), "top": rows[:10],
            "data": data, "fit": fit, "before": before}


def figure_calibration(c):
    import matplotlib.pyplot as plt
    mg = 0.5 * (FIT_MG[1:] + FIT_MG[:-1])
    colours = 0.5 * (FIT_COLOUR[1:] + FIT_COLOUR[:-1])
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        for col, key, title in ((0, "local", r"within 2 kpc, $|b|\geq20^\circ$"),
                                (1, "plane", r"$|b|<10^\circ$, $G\in[8,13]$")):
            for row, axis, x in ((0, 0, mg), (1, 1, colours)):
                ax = axes[row, col]
                for counts, style in ((c["data"], dict(lw=3, color=support.COLORS[3], label="Gaia DR3")),
                                      (c["before"], dict(lw=2.5, ls="--", color=support.COLORS[0], label="model before")),
                                      (c["fit"], dict(lw=3, color=support.COLORS[1], label="model fitted"))):
                    ax.step(x, counts[key].sum(axis=axis), where="mid", **style)
                ax.set(yscale="log", ylabel="giants per bin")
            axes[0, col].set(xlabel=r"$M_G'$", title=title)
            axes[0, col].invert_xaxis()
            axes[1, col].set(xlabel=r"$G_{BP}-G_{RP}$")
        axes[0, 0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "af02_dr3_calibration.pdf")
        plt.close(fig)


def main():
    if "--fetch" in sys.argv:
        fetch()
        return
    support.apply_style()
    with np.load(CACHE) as f:
        cache = {k: f[k] for k in f.files}
    if "--calibrate" in sys.argv:
        cal = calibrate(cache)
        figure_calibration(cal)
        print(f"deviance {cal['start']:.0f} -> {cal['best'][0]:.0f}  (T3, slope, dust, AGB, kappa)")
        for r in cal["top"]:
            print("  ", np.round(r, 3))
        print("best without steepening:", np.round(cal["best_flat"], 3))
        dev, teff, slope, dust, agb, kappa = cal["best"]
        support.replace_numbers("drFit", {"drFitTeff": f"{teff:.0f}", "drFitSlope": f"{slope:g}", "drFitDust": f"{dust:g}",
                                          "drFitAgb": f"{agb:g}", "drFitKappa": f"{kappa:g}",
                                          "drFitDevStart": f"{cal['start']:.0f}", "drFitDev": f"{dev:.0f}",
                                          "drFitDevFlat": f"{cal['best_flat'][0]:.0f}"})
        return
    s, colour, mg, keep = model()
    c = compare(cache, s, colour, mg, keep)
    figure(c)
    num = {"drCmpWindow": support.sci(c["dr3_window"], 1), "drCmpLuminous": support.sci(c["dr3_lum"], 1),
           "drCmpRatioWindow": f"{c['ratio_window']:.2f}", "drCmpRatioLuminous": f"{c['ratio_lum']:.2f}",
           "drCmpRedAll": support.sci(c["red_all"], 1)}
    support.replace_numbers("drCmp", num)
    for k, v in num.items():
        print(f"{k:18s} {v}")


if __name__ == "__main__":
    main()
