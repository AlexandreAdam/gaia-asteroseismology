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
  2. their luminosities and magnitudes, T1's own: a random 200 000 of the December 2 list's DR3 query
     (``data/december_list/query.npz``, A34), each star's A₀ the dust prior's mean (``stars.dust_prior``), its T_eff
     the one whose MARCS BP − RP reddened by it matches its colour, its luminosity from G, the parallax (Lindegren's
     mean zero point), A_G and BC_G, log g for 1.2 M☉ (iterated); those in T1's domain weight the population's
     luminosities (0.1 dex bins), and each population star takes the G of a list star of its luminosity. The first
     version (study 41's DR3 giants for the magnitudes, the population's own uniform luminosities) is kept beside it;
  3. their epoch errors: the simulator's own, the median G error against G measured on the training stream's stars
     (the strata are defined on exactly that: S/N = A / median σ_G, ``grid_refinement.select_stratified``);
  4. T1's other cuts: G in 8–13, the signal's rms below 0.1 (the domain's ŝ_G cut).

Then the strata's shares (0–0.1, 0.1–0.3, 0.3–1, 1–3, > 3), against the training prior's. Caveats: the amplitude
relation is an extrapolation below ν_max ≈ 3 µHz; the list's temperatures rest on one colour and the dust prior's
mean, its parallaxes reach ϖ/σ_ϖ = 2, and the query is a superset of T1 (before its refinement on rusty). And the amplitude relation is the radial
mode's (Mosser et al.'s A_max) taken as the signal's total rms, which the modes' visibilities would raise by a factor of
order 2: the shares with every amplitude scaled by ``AMP_FACTORS`` show how much the mix depends on it. Numbers ``snm…``, figure be01, and
``data/snr_mix/shares.json`` (study 70's analysis reads it). On the laptop, about a minute (the dust maps in ``data/dust_maps``):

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
N_LIST = 200_000                    # the December list's subsample
ZERO_POINT_CORRECTION = 0.017       # mas: Lindegren et al. 2021's mean, DR3 (design/dr4_assumptions.md C2)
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


def december_luminosities(n: int = N_LIST, seed: int = SEED, path=None):
    """(log L, T_eff, G) of a random subsample of the December 2 list's DR3 query (``data/december_list/query.npz``,
    A34): each star's A₀ the dust prior's mean (``stars.dust_prior``, the four maps at its parallax's distances,
    Lindegren's mean zero point), its T_eff the one whose MARCS BP − RP reddened by that A₀ matches its colour, log g for
    1.2 M☉ at its luminosity (iterated), its luminosity from G, the parallax, A_G and BC_G."""
    from gaia_asteroseismology.stars.dust_prior import DustMaps
    from gaia_asteroseismology.stars.synthetic_photometry import SyntheticPhotometry
    z = np.load(path or support.DATA / "december_list" / "query.npz")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(z["source_id"].size, n, replace=False))
    g, plx, plx_e, bprp = (np.asarray(z[k][idx], float) for k in ("phot_g_mean_mag", "parallax", "parallax_error",
                                                                  "bp_rp"))
    l, b, dec = (np.asarray(z[k][idx], float) for k in ("l", "b", "dec"))
    plx = plx + ZERO_POINT_CORRECTION
    a0 = np.asarray(DustMaps(support.DATA / "dust_maps").prior(l, b, dec, plx, plx_e)["mean"], float)
    ebv = np.clip(np.nan_to_num(a0) / 3.1, 0.0, None)
    phot = SyntheticPhotometry()
    grid = np.arange(3000.0, 6001.0, 25.0)
    log_l = np.full(n, 3.0)
    for _ in range(3):
        logg = 4.438 + np.log10(MASS) + 4 * np.log10(grid[None, :] / 5772.0) - log_l[:, None]
        col = phot.colour("BP", "RP", np.broadcast_to(grid, logg.shape), logg,
                          ebv=np.broadcast_to(np.minimum(ebv, 1.0)[:, None], logg.shape))
        miss = np.where(np.isfinite(col), np.abs(col - bprp[:, None]), np.inf)
        teff = np.where(np.isfinite(miss).any(axis=1), grid[np.argmin(miss, axis=1)], np.nan)
        lg = 4.438 + np.log10(MASS) + 4 * np.log10(teff / 5772.0) - np.nan_to_num(log_l, nan=3.0)
        a_g = phot.extinction("G", teff, lg, ebv=ebv, extrapolate=True)
        m_bol = g + 5 * np.log10(plx / 100.0) - np.nan_to_num(a_g) + phot.bc("G", teff, lg)
        log_l = np.where(plx > 0, (M_BOL_SUN - m_bol) / 2.5, np.nan)
        log_l = np.where(np.isfinite(log_l), log_l, np.nan)
    ok = np.isfinite(log_l) & np.isfinite(teff)
    return log_l[ok], teff[ok], g[ok]


def mix(log_l_dr3, g_dr3, g_centre, sigma_med, n: int = N_POP, seed: int = SEED, amp_factor: float = 1.0,
        weights_l=None):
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
    w = np.ones(ok.sum())
    if weights_l is not None:                   # the population's luminosities reweighted to the list's
        centres, dens = weights_l
        w = np.interp(l[ok], centres, dens)
    return amp[ok] / sigma[ok], g[ok], l[ok], amp[ok], w


def percent(a: float) -> str:
    """A share as a percentage for the notes: two figures below 10 %, whole numbers above."""
    return f"{100 * a:.2g}" if a < 0.1 else f"{100 * a:.0f}"


def shares_of(snr, w=None) -> np.ndarray:
    w = np.ones(np.size(snr)) if w is None else np.asarray(w, float)
    counts = np.array([np.sum(w[(snr >= a) & (snr < b)]) for a, b in zip(EDGES[:-1], EDGES[1:], strict=True)])
    return counts / counts.sum()


def figure(snr_t1, snr_prior, shares_t1, shares_prior, w_t1=None):
    """be01: the S/N distributions, T1's mix against the training prior's, the strata's edges marked (left), and the
    strata's shares side by side (right)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    with style(), plt.rc_context({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
                                  "legend.fontsize": 13}):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
        bins = np.logspace(-3, 3, 61)
        w_t1 = np.ones(snr_t1.size) if w_t1 is None else np.asarray(w_t1, float)
        for v, wv, colour, label in ((snr_t1, w_t1, "tab:blue", "T1 (population, December list)"),
                                     (snr_prior, np.ones(snr_prior.size), "tab:gray", "training prior")):
            a1.hist(v, bins, weights=100.0 * wv / wv.sum(), histtype="step", lw=2.2, color=colour, label=label)
        for e in EDGES[1:-1]:
            a1.axvline(e, color="k", lw=0.8, ls="--")
        a1.set(xscale="log", xlabel="S/N", ylabel=r"stars per bin [\%]")
        a1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a1.legend(frameon=False, loc="upper right")
        x = np.arange(5)
        a2.bar(x - 0.2, 100 * shares_t1, 0.4, color="tab:blue", label="T1")
        a2.bar(x + 0.2, 100 * shares_prior, 0.4, color="tab:gray", label="training prior")
        a2.set_xticks(x, ["$<0.1$", "0.1–0.3", "0.3–1", "1–3", "$>3$"])
        a2.set(xlabel="S/N stratum", ylabel=r"share of stars [\%]")
        a2.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "be01_snr_mix.pdf", bbox_inches="tight")
        plt.close(fig)


def list_weights(log_l, teff, g):
    """The December list's stars in T1's domain (luminosity, temperature, G): their luminosity density in 0.1 dex bins
    (the population's luminosities reweighted to it) and their (log L, G) for the magnitudes."""
    from gaia_asteroseismology.amortized.domain import T1
    keep = ((log_l >= T1.log_l[0]) & (log_l <= T1.log_l[1]) & (teff >= T1.teff[0]) & (teff <= T1.teff[1])
            & (g >= T1.g[0]) & (g <= T1.g[1]))
    edges = np.arange(T1.log_l[0], T1.log_l[1] + L_BIN / 2, L_BIN)
    hist, _ = np.histogram(log_l[keep], edges)
    return (0.5 * (edges[:-1] + edges[1:]), hist / hist.sum()), log_l[keep], g[keep], int(keep.sum())


def main():
    g_centre, sigma_med, snr_prior = stream_errors()
    # the first route (study 41's DR3 giants for the magnitudes, the population's own luminosities), kept beside
    log_l_dr3, g_dr3 = dr3_luminosities()
    snr_dr3, *_, w_dr3 = mix(log_l_dr3, g_dr3, g_centre, sigma_med)
    # the December list: its luminosities weight the population's, its magnitudes at each luminosity
    log_l, teff, g = december_luminosities()
    weights, l_list, g_list, n_t1 = list_weights(log_l, teff, g)
    snr, g_t1, l_t1, amp, w = mix(l_list, g_list, g_centre, sigma_med, weights_l=weights)
    s_t1, s_prior, s_dr3 = shares_of(snr, w), shares_of(snr_prior), shares_of(snr_dr3, w_dr3)
    out_dir = support.DATA / "snr_mix"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "shares.json").write_text(json.dumps({
        "edges": [float(e) for e in EDGES[:-1]] + ["inf"], "shares": s_t1.tolist(), "prior_shares": s_prior.tolist(),
        "dr3_giants_shares": s_dr3.tolist(), "stars": int(snr.size),
        "source": "study 71: population model weighted to the December list's luminosities, at its magnitudes"},
        indent=1))
    figure(snr, snr_prior, s_t1, s_prior, w)
    wq = w / w.sum()
    order = np.argsort(snr)
    median_snr = float(snr[order][np.searchsorted(np.cumsum(wq[order]), 0.5)])
    numbers = {"snmStars": f"{snr.size:,}".replace(",", "\\,"), "snmList": f"{N_LIST:,}".replace(",", "\\,"),
               "snmListInT": f"{n_t1:,}".replace(",", "\\,"),
               "snmListInTPct": f"{100 * n_t1 / log_l.size:.0f}",
               "snmListLumRatio": f"{weights[1][0] / max(weights[1][-1], 1e-12):.0f}",
               "snmSigmaBright": f"{1e3 * np.interp(10.0, g_centre, sigma_med):.1f}",
               "snmSigmaFaint": f"{1e3 * np.interp(13.0, g_centre, sigma_med):.1f}",
               "snmMedianSnr": f"{median_snr:.2g}", "snmMedianSnrPrior": f"{np.median(snr_prior):.2g}",
               "snmMedianG": f"{np.median(g_t1):.1f}", "snmMedianAmp": f"{1e3 * np.median(amp):.1f}"}
    for k, (a, b, c) in enumerate(zip(s_t1, s_prior, s_dr3, strict=True)):
        numbers[f"snmShare{'ABCDE'[k]}"] = percent(a)
        numbers[f"snmPrior{'ABCDE'[k]}"] = percent(b)
        numbers[f"snmDrThreeShare{'ABCDE'[k]}"] = percent(c)
    for f in AMP_FACTORS:
        snr_f, *_, w_f = mix(l_list, g_list, g_centre, sigma_med, amp_factor=f, weights_l=weights)
        s_f = shares_of(snr_f, w_f)
        tag = {2.0: "Two", 4.0: "Four"}[f]
        for k, a in enumerate(s_f):
            numbers[f"snmShare{'ABCDE'[k]}Amp{tag}"] = percent(a)
        print(f"amplitudes × {f:g}:", np.round(s_f, 4).tolist())
    support.replace_numbers("snm", numbers)
    print(json.dumps({"T1 (December list)": np.round(s_t1, 4).tolist(), "T1 (DR3 giants)": np.round(s_dr3, 4).tolist(),
                      "prior": np.round(s_prior, 4).tolist(), "list stars in T1": n_t1,
                      "median snr": median_snr}, indent=1))


if __name__ == "__main__":
    main()
