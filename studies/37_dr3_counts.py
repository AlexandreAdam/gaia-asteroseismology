"""
Study 37: Gaia DR3's red giants against the forecast's Galaxy model. (notes/forecast.tex, "What DR3 says".)

The forecast (study 36) predicts how many luminous giants Gaia sees, from standard values for the Galaxy and simple laws
of stellar evolution. DR3 counts them. Two aggregate queries to the Gaia archive (counts in bins, not stars):

  A  the giants with a reliable distance: parallax at least 5 times its error, RUWE < 1.4, G ∈ [6, 14],
     G_BP − G_RP > 1, and the absolute magnitude from the parallax, M_G' = G + 5 log₁₀ ϖ − 10 (ϖ in mas, extinction not
     corrected), below 1, written ϖ < 10^{(11 − G)/5} so that no logarithm meets a non-positive parallax: counted by G,
     colour, M_G' and |b|;
  B  every red source, G ∈ [6, 14], G_BP − G_RP > 1, by G, colour and |b|, whatever its distance (dwarfs included).

The model is put through the same cuts: each drawn giant's observed colour (its MIST colour, study 36, reddened by
E(BP − RP) = 0.42 A_V), its M_G' from its observed G and the parallax DR3 would report (the true one, DR3's zero-point
offset of −0.017 mas, and noise at DR3's parallax error, σ_ϖ ≈ 0.02 mas below G = 13 rising to 0.04 at 15; Lindegren et
al. 2021, roughly), and the parallax requirement ϖ/σ_ϖ > 5. The comparison is a check, not a fit: by G and by M_G'
(figure af01), and in colour and M_G' within 2 kpc away from the plane and in the plane (figure af02), for the giants
brighter than M_G' = −1.5 (the model holds only log L ≥ 2.5).

Usage: ``python studies/37_dr3_counts.py --fetch`` (the queries, minutes on the archive; cached in data/dr3_counts.npz),
then ``python studies/37_dr3_counts.py`` (figures af01–af02, numbers ``drCmp…``).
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
    """The forecast's drawn giants (study 36), observed as DR3 observes them, and which pass query A's cuts."""
    spec = importlib.util.spec_from_file_location("forecast", Path(__file__).parent / "36_forecast.py")
    fc = importlib.util.module_from_spec(spec)
    sys.modules["forecast"] = fc
    spec.loader.exec_module(fc)
    s = fc.draw(np.random.default_rng(fc.SEED))
    parallax = observed_parallax(s["dist"], s["G"], np.random.default_rng(fc.SEED + 1).standard_normal(s["G"].size))
    mg = s["G"] + 5 * np.log10(np.maximum(parallax, 1e-9)) - 10
    keep = ((s["G"] >= 6) & (s["G"] <= 14) & (s["colour_obs"] > 1.0) & (parallax > 0)
            & (parallax / parallax_error(s["G"]) > 5) & (mg < 1.0))
    return s, parallax, mg, keep


def counts_by(values, weights, edges):
    h, _ = np.histogram(values, edges, weights=weights)
    return h


LUMINOUS = -1.5                                   # M_G': the model holds only log L ≥ 2.5, brighter than about this
C_EDGES = np.array([1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.5, 9.0])
REGIONS = {"local": r"within 2 kpc, $|b|\geq20^\circ$", "plane": r"$|b|<10^\circ$, $G\in[8,13]$"}


def compare(cache, s, parallax, mg, keep):
    """DR3 and the model, by G and M_G' (query A's giants) and, for the luminous ones, in colour and M_G' per region."""
    a_g, a_mg, a_c, a_b, a_n = (cache["a_g_bin"] + 0.125, cache["a_mg_bin"] + 0.25, cache["a_c_bin"] + 0.125,
                                cache["a_b_bin"], cache["a_n"])
    w, absb = s["weight"], np.degrees(np.abs(s["b"]))
    lum, m_lum = a_mg < LUMINOUS, keep & (mg < LUMINOUS)
    bright, m_bright = (a_g >= 8) & (a_g < 13), (s["G"] >= 8) & (s["G"] < 13)
    regions = {"local": ((a_g - a_mg < 5 * np.log10(2000.0) - 5) & (a_b >= 20), (parallax > 0.5) & (absb >= 20)),
               "plane": ((a_b < 10) & bright, (absb < 10) & m_bright)}
    out = {"dr3_g": counts_by(a_g[lum], a_n[lum], G_EDGES), "mod_g": counts_by(s["G"][m_lum], w[m_lum], G_EDGES),
           "dr3_mg": counts_by(a_mg[bright], a_n[bright], MG_EDGES),
           "mod_mg": counts_by(mg[keep & m_bright], w[keep & m_bright], MG_EDGES),
           "dr3_window": float(a_n[bright].sum()), "dr3_lum": float(a_n[bright & lum].sum()),
           "ratio_lum": float(a_n[bright & lum].sum() / w[m_lum & m_bright].sum()),
           "red_all": float(cache["b_n"][(cache["b_g_bin"] >= 8) & (cache["b_g_bin"] < 13)].sum())}
    near = keep & (parallax > 0.5) & (mg < 0)                             # the model's split, as study 38's DR3 sample
    out["shares"] = {c: float(w[near & (s["component"] == c)].sum() / w[near].sum()) for c in ("thin", "thick", "halo")}
    for key, (d_sel, m_sel) in regions.items():
        d, m = lum & d_sel, m_lum & m_sel
        out[key] = {"dr3_mg": counts_by(a_mg[d], a_n[d], MG_EDGES), "mod_mg": counts_by(mg[m], w[m], MG_EDGES),
                    "dr3_c": counts_by(a_c[d], a_n[d], C_EDGES), "mod_c": counts_by(s["colour_obs"][m], w[m], C_EDGES),
                    "ratio": float(a_n[d].sum() / w[m].sum())}
    return out


def figure(c):
    import matplotlib.pyplot as plt
    red, blue = dict(lw=3, color=support.COLORS[3], label="Gaia DR3"), dict(lw=3, color=support.COLORS[0], label="model")
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        g = 0.5 * (G_EDGES[1:] + G_EDGES[:-1])
        axes[0].step(g, c["dr3_g"], where="mid", **red)
        axes[0].step(g, c["mod_g"], where="mid", **blue)
        axes[0].set(yscale="log", xlabel="G [mag]", ylabel="giants per 0.25 mag", title=r"$M_G' < -1.5$")
        m = 0.5 * (MG_EDGES[1:] + MG_EDGES[:-1])
        axes[1].step(m, c["dr3_mg"], where="mid", **red)
        axes[1].step(m, c["mod_mg"], where="mid", **blue)
        axes[1].set(yscale="log", xlabel=r"$M_G'$", ylabel="giants per 0.5 mag", title=r"$G\in[8,13]$")
        axes[1].invert_xaxis()
        for ax in axes:
            ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "af01_dr3_counts.pdf")
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        m = 0.5 * (MG_EDGES[1:] + MG_EDGES[:-1])
        cc = np.append(0.5 * (C_EDGES[1:-1] + C_EDGES[:-2]), 4.75)
        for col, (key, title) in enumerate(REGIONS.items()):
            ax = axes[0, col]
            ax.step(m, c[key]["dr3_mg"], where="mid", **red)
            ax.step(m, c[key]["mod_mg"], where="mid", **blue)
            ax.set(yscale="log", xlabel=r"$M_G'$", ylabel="giants per 0.5 mag", title=title, xlim=(-1.5, -5.0))
            ax = axes[1, col]
            width = np.diff(C_EDGES)[:-1].tolist() + [0.5]
            ax.step(cc, c[key]["dr3_c"] / np.array(width), where="mid", **red)
            ax.step(cc, c[key]["mod_c"] / np.array(width), where="mid", **blue)
            ax.set(yscale="log", xlabel=r"$G_{BP}-G_{RP}$ (last bin: redder than 4.5)", ylabel="giants per mag")
        axes[0, 0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "af02_dr3_colours.pdf")
        plt.close(fig)


def main():
    if "--fetch" in sys.argv:
        fetch()
        return
    support.apply_style()
    with np.load(CACHE) as f:
        cache = {k: f[k] for k in f.files}
    c = compare(cache, *model())
    figure(c)
    num = {"drCmpWindow": support.sci(c["dr3_window"], 1), "drCmpLuminous": support.sci(c["dr3_lum"], 1),
           "drCmpRatioLuminous": f"{c['ratio_lum']:.2f}", "drCmpRatioLocal": f"{c['local']['ratio']:.2f}",
           "drCmpRatioPlane": f"{c['plane']['ratio']:.2f}", "drCmpRedAll": support.sci(c["red_all"], 1),
           **{f"drCmpShare{k.capitalize()}": f"{100 * v:.0f}" for k, v in c["shares"].items()}}
    support.replace_numbers("drCmp", num)
    support.replace_numbers("drFit", {})
    for k, v in num.items():
        print(f"{k:20s} {v}")


if __name__ == "__main__":
    main()
