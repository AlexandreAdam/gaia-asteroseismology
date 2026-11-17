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
E(BP − RP) = 0.42 A_V), its M_G' from its observed G and its true parallax, and the parallax requirement with DR3's
parallax error, σ_ϖ ≈ 0.02 mas below G = 13 rising to 0.04 at 15 (Lindegren et al. 2021, roughly; to refine). The
comparison, by G and by M_G', says whether the model's normalization and luminosity function hold, and by how much to
rescale them.

Usage: ``python studies/37_dr3_counts.py --fetch`` (the queries, minutes on the archive; cached in data/dr3_counts.npz),
then ``python studies/37_dr3_counts.py`` (the comparison: figures af01–af02, numbers ``dr…``).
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
    parallax = 1000.0 / s["dist"]                                            # mas
    mg = s["G"] + 5 * np.log10(parallax) - 10
    keep = ((s["G"] >= 6) & (s["G"] <= 14) & (colour > 1.0) & (parallax / parallax_error(s["G"]) > 5) & (mg < 1.0))
    return s, colour, mg, keep


def counts_by(values, weights, edges):
    h, _ = np.histogram(values, edges, weights=weights)
    return h


def compare(cache, s, colour, mg, keep):
    a_g, a_mg, a_n = cache["a_g_bin"], cache["a_mg_bin"], cache["a_n"]
    dr3_g = counts_by(a_g + 0.125, a_n, G_EDGES)
    mod_g = counts_by(s["G"][keep], s["weight"][keep], G_EDGES)
    bright = (a_g >= 8) & (a_g < 13)
    lum = a_mg < -1.5                                                        # roughly log L > 2.5 for these colours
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
        axes[0].set(yscale="log", xlabel="G [mag]", ylabel="giants per 0.25 mag")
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


def main():
    if "--fetch" in sys.argv:
        fetch()
        return
    support.apply_style()
    with np.load(CACHE) as f:
        cache = {k: f[k] for k in f.files}
    s, colour, mg, keep = model()
    c = compare(cache, s, colour, mg, keep)
    figure(c)
    num = {"drWindow": support.sci(c["dr3_window"], 1), "drLuminous": support.sci(c["dr3_lum"], 1),
           "drRatioWindow": f"{c['ratio_window']:.2f}", "drRatioLuminous": f"{c['ratio_lum']:.2f}",
           "drRedAll": support.sci(c["red_all"], 1)}
    support.replace_numbers("dr", num)
    for k, v in num.items():
        print(f"{k:18s} {v}")


if __name__ == "__main__":
    main()
