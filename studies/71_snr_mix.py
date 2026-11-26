"""
Study 71: T1's S/N mix, from the population model at DR3's magnitudes (T1.15 (c′.2); lab notebook A52, "The S/N mix").

Every accuracy and cost "at 10⁶ stars" (studies 55, 59, 70) sums the S/N strata weighted by their shares of T1. Those
shares came from the training prior, whose amplitudes are log-uniform over five decades and independent of ν_max and
of the magnitude: not T1's sky. Here the shares come from T1's stars as the population model draws them, at the
magnitudes real giants have:

  1. the stars: ``population_model.default_population(template=True, metallicity=True)`` (luminosities, temperatures
     along the branch, masses with metallicity, ν_max from the textbook relations, amplitudes from the amplitude
     relation, Mosser et al. 2012 with Ballot et al.'s temperature factor, 0.1 dex scatter), kept in T1's domain's
     luminosity and temperature;
  2. their magnitudes: each star takes the G of a DR3 giant of the same luminosity (0.1 dex bins). The DR3 giants
     (``data/dr3_giants.npz``, study 41's random subsample: G 6–14, BP − RP > 1, ϖ/σ_ϖ > 5, RUWE < 1.4, M_G < 1) get
     their luminosity from G, the parallax, GSP-Phot's T_eff, MARCS bolometric corrections and an extinction from their
     colour excess over MARCS's intrinsic BP − RP (``stars.synthetic_photometry``), log g for 1.2 M☉;
  3. their epoch errors: the simulator's own, the median G error against G measured on the training stream's stars
     (the strata are defined on exactly that: S/N = A / median σ_G, ``grid_refinement.select_stratified``);
  4. T1's other cuts: G in 8–13, the signal's rms below 0.1 (the domain's ŝ_G cut).

Then the strata's shares (0–0.1, 0.1–0.3, 0.3–1, 1–3, > 3), against the training prior's. Caveats: the amplitude
relation is an extrapolation below ν_max ≈ 3 µHz; the DR3 subsample's parallax cut loses distant luminous giants at
faint G (the mix too bright, S/N too high); extinction from one colour. And the amplitude relation is the radial
mode's (Mosser et al.'s A_max) taken as the signal's total rms, which the modes' visibilities would raise by a factor of
order 2: the shares with every amplitude scaled by ``AMP_FACTORS`` show how much the mix depends on it. Numbers ``snm…``, figure be01, and
``data/snr_mix/shares.json`` (study 70's analysis reads it). On the laptop, a minute:

    python studies/71_snr_mix.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

EDGES = (0.0, 0.1, 0.3, 1.0, 3.0, np.inf)
N_POP, N_STREAM, SEED = 400_000, 6000, 71
M_BOL_SUN, MASS = 4.74, 1.2
L_BIN = 0.1
MAX_RMS = 0.1
AMP_FACTORS = (2.0, 4.0)            # the amplitude relation scaled: the mix's sensitivity to it


def stream_errors(n: int = N_STREAM, seed: int = 55):
    """The simulator's median G error against G (the training stream's stars, its validation split, seed 55), and the
    training prior's own S/N values in T1's domain (the shares studies 55–70 used)."""
    from gaia_asteroseismology.amortized.domain import T1, in_domain, observables
    from gaia_asteroseismology.amortized.stream import draw_stars, stream_rng
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.tasks.grid_refinement import _library
    toks, _, _ = draw_stars(n, stream_rng(seed, "validation", 0), library=_library(), split="validation",
                            prior=TemplatePrior())
    obs = observables(toks)
    sigma = np.array([np.median(t.values[:, 1]) for t in toks])
    snr = np.array([t.theta[0] for t in toks]) / sigma
    g = obs["G"]
    bins = np.arange(np.floor(np.nanmin(g)), np.ceil(np.nanmax(g)) + 0.25, 0.25)
    centre, med = [], []
    for a, b in zip(bins[:-1], bins[1:], strict=True):
        m = (g >= a) & (g < b)
        if m.sum() >= 5:
            centre.append(0.5 * (a + b))
            med.append(np.median(sigma[m]))
    return np.array(centre), np.array(med), snr[in_domain(obs, T1)]


def dr3_luminosities(path=None):
    """(log L, G) of the DR3 giants with a GSP-Phot T_eff (module docstring, step 2)."""
    from gaia_asteroseismology.stars.synthetic_photometry import SyntheticPhotometry
    z = np.load(path or support.DATA / "dr3_giants.npz")
    g, plx, bprp, teff = (np.asarray(z[k], float) for k in ("phot_g_mean_mag", "parallax", "bp_rp", "teff_gspphot"))
    ok = np.isfinite(teff) & (plx > 0) & np.isfinite(g) & np.isfinite(bprp) & (teff > 3000) & (teff < 6000)
    g, plx, bprp, teff = g[ok], plx[ok], bprp[ok], teff[ok]
    phot = SyntheticPhotometry()
    m_g0 = g + 5 * np.log10(plx / 100.0)                          # M_G before extinction, parallax in mas
    logg = 4.438 + np.log10(MASS) + 4 * np.log10(teff / 5772.0)    # first pass at log L = 2
    log_l = np.full(g.size, 2.0)
    for _ in range(3):                                              # log g depends on L: iterate
        lg = logg - log_l
        intrinsic = phot.colour("BP", "RP", teff, lg)
        slope = (phot.colour("BP", "RP", teff, lg, ebv=0.1) - intrinsic) / 0.1
        ebv = np.clip((bprp - intrinsic) / slope, 0.0, 1.0)
        a_g = phot.extinction("G", teff, lg, ebv=ebv, extrapolate=True)
        bc = phot.bc("G", teff, lg, ebv=0.0)
        m_bol = m_g0 - np.nan_to_num(a_g) + bc
        log_l = (M_BOL_SUN - m_bol) / 2.5
    keep = np.isfinite(log_l)
    return log_l[keep], g[keep]


def mix(log_l_dr3, g_dr3, g_centre, sigma_med, n: int = N_POP, seed: int = SEED, amp_factor: float = 1.0):
    """The population's stars at DR3 magnitudes and the simulator's errors (module docstring): their S/N in T1."""
    from gaia_asteroseismology.amortized.domain import T1
    from gaia_asteroseismology.population_inference.population_model import default_population
    rng = np.random.default_rng(seed)
    pop = default_population(template=True, metallicity=True)
    s = pop.sample(n, rng)
    keep = (s["l"] >= T1.log_l[0]) & (s["l"] <= T1.log_l[1]) & (s["teff"] >= T1.teff[0]) & (s["teff"] <= T1.teff[1])
    l, amp = s["l"][keep], amp_factor * s["amplitude"][keep]
    g = np.full(l.size, np.nan)
    edges = np.arange(T1.log_l[0], T1.log_l[1] + L_BIN, L_BIN)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        pool = g_dr3[(log_l_dr3 >= a) & (log_l_dr3 < b)]
        m = (l >= a) & (l < b)
        if pool.size and m.any():
            g[m] = rng.choice(pool, m.sum())
    sigma = np.interp(g, g_centre, sigma_med)
    ok = np.isfinite(g) & (g >= T1.g[0]) & (g <= T1.g[1]) & (amp <= MAX_RMS)
    return amp[ok] / sigma[ok], g[ok], l[ok], amp[ok]


def percent(a: float) -> str:
    """A share as a percentage for the notes: two figures below 10 %, whole numbers above."""
    return f"{100 * a:.2g}" if a < 0.1 else f"{100 * a:.0f}"


def shares_of(snr) -> np.ndarray:
    counts = np.array([np.sum((snr >= a) & (snr < b)) for a, b in zip(EDGES[:-1], EDGES[1:], strict=True)])
    return counts / counts.sum()


def figure(snr_t1, snr_prior, shares_t1, shares_prior):
    """be01: the S/N distributions, T1's mix against the training prior's, the strata's edges marked (left), and the
    strata's shares side by side (right)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    with style(), plt.rc_context({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
                                  "legend.fontsize": 13}):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
        bins = np.logspace(-3, 3, 61)
        for v, colour, label in ((snr_t1, "tab:blue", "T1 (population, DR3)"), (snr_prior, "tab:gray", "training prior")):
            a1.hist(v, bins, weights=np.full(v.size, 100.0 / v.size), histtype="step", lw=2.2, color=colour,
                    label=label)
        for e in EDGES[1:-1]:
            a1.axvline(e, color="k", lw=0.8, ls="--")
        a1.set(xscale="log", xlabel="S/N", ylabel=r"stars per bin [\%]")
        a1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a1.legend(frameon=False)
        x = np.arange(5)
        a2.bar(x - 0.2, 100 * shares_t1, 0.4, color="tab:blue", label="T1")
        a2.bar(x + 0.2, 100 * shares_prior, 0.4, color="tab:gray", label="training prior")
        a2.set_xticks(x, ["$<0.1$", "0.1–0.3", "0.3–1", "1–3", "$>3$"])
        a2.set(xlabel="S/N stratum", ylabel=r"share of stars [\%]")
        a2.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "be01_snr_mix.pdf", bbox_inches="tight")
        plt.close(fig)


def main():
    g_centre, sigma_med, snr_prior = stream_errors()
    log_l, g = dr3_luminosities()
    snr, g_t1, l_t1, amp = mix(log_l, g, g_centre, sigma_med)
    s_t1, s_prior = shares_of(snr), shares_of(snr_prior)
    out_dir = support.DATA / "snr_mix"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "shares.json").write_text(json.dumps({
        "edges": [float(e) for e in EDGES[:-1]] + ["inf"], "shares": s_t1.tolist(), "prior_shares": s_prior.tolist(),
        "stars": int(snr.size), "source": "study 71: population model at DR3 magnitudes, the simulator's errors"},
        indent=1))
    figure(snr, snr_prior, s_t1, s_prior)
    in_t1 = (log_l >= 2.5) & (log_l <= 3.7)
    numbers = {"snmStars": f"{snr.size:,}".replace(",", "\\,"), "snmDrThree": f"{log_l.size:,}".replace(",", "\\,"),
               "snmDrThreeInT": f"{int(in_t1.sum()):,}".replace(",", "\\,"),
               "snmSigmaBright": f"{1e3 * np.interp(10.0, g_centre, sigma_med):.1f}",
               "snmSigmaFaint": f"{1e3 * np.interp(13.0, g_centre, sigma_med):.1f}",
               "snmMedianSnr": f"{np.median(snr):.2g}", "snmMedianSnrPrior": f"{np.median(snr_prior):.2g}",
               "snmMedianG": f"{np.median(g_t1):.1f}", "snmMedianAmp": f"{1e3 * np.median(amp):.1f}"}
    for k, (a, b) in enumerate(zip(s_t1, s_prior, strict=True)):
        numbers[f"snmShare{'ABCDE'[k]}"] = percent(a)
        numbers[f"snmPrior{'ABCDE'[k]}"] = percent(b)
    for f in AMP_FACTORS:
        s_f = shares_of(mix(log_l, g, g_centre, sigma_med, amp_factor=f)[0])
        tag = {2.0: "Two", 4.0: "Four"}[f]
        for k, a in enumerate(s_f):
            numbers[f"snmShare{'ABCDE'[k]}Amp{tag}"] = percent(a)
        print(f"amplitudes × {f:g}:", np.round(s_f, 4).tolist())
    support.replace_numbers("snm", numbers)
    print(json.dumps({"T1": np.round(s_t1, 4).tolist(), "prior": np.round(s_prior, 4).tolist(), "stars": int(snr.size),
                      "median snr": float(np.median(snr)), "median G": float(np.median(g_t1))}, indent=1))


if __name__ == "__main__":
    main()
