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

Then the strata's shares (0–0.1, 0.1–0.3, 0.3–1, 1–3, > 3), against the training prior's.

**Rebuilt on DR3's measured amplitudes** (``dr3_measured``, figure be02; what study 70 reads): study 41's DR3 rehearsal
sample's T1-like giants (FLAME's L, GSP-Phot's T_eff, G 8–13), weighted to the list's luminosities; each long-period
variable's rms from its catalogued G semi-amplitude (Lebzelter et al. 2023), at least 0.921 A/√2; every other star
between the amplitude relation (low) and the catalogue's threshold, a 5–95 % range under 0.1 mag (high). Caveats: the amplitude
relation is an extrapolation below ν_max ≈ 3 µHz; the list's temperatures rest on one colour and the dust prior's
mean, its parallaxes reach ϖ/σ_ϖ = 2, and the query is a superset of T1 (before its refinement on rusty). And the amplitude relation is the radial
mode's (Mosser et al.'s A_max) taken as the signal's total rms, which the modes' visibilities would raise by a factor of
order 2: the shares with every amplitude scaled by ``AMP_FACTORS`` show how much the mix depends on it. **Corrected 2026-11-28** (``t1_measured``; found by the audit, B3b): study 41's sample was selected on
``has_epoch_photometry``, DR3's variable candidates (99.4 % of its T1 giants), which are a fifth of T1. Each 0.1 dex bin
of log L now gives the list's variable fraction to those stars and the rest to stars DR3 found constant (the amplitude
relation, or twice it capped at S/N 1); ``shares.json``'s ``shares`` are this mix's lower bound, the variables-only mix
kept as ``variables_only_shares``. Numbers ``snm…``, figure be01, and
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
QUIET_SNR_MAX = 1.0                 # a star DR3 found constant: its per-epoch S/N at most ~1, else its dozens of epochs
                                    # would have flagged it VARIABLE (the high bound's cap; DR3's exact threshold unknown)


def stream_errors(n: int = N_STREAM, seed: int = 55):
    """The simulator's median G error against G (the training stream's stars, its validation split, seed 55), and the
    training prior's own S/N values in T1's domain (the shares studies 55–70 used)."""
    from gaia_asteroseismology.amortized.domain import in_domain, observables
    from gaia_asteroseismology.amortized.stream import draw_stars, stream_rng
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.stars.selection import T1_BOX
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
    return np.array(centre), np.array(med), snr[in_domain(obs, T1_BOX)]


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
    1.2 M☉ at its luminosity (iterated), its luminosity from G, the parallax, A_G and BC_G; and whether DR3 flags it
    VARIABLE."""
    from gaia_asteroseismology.stars.dust_prior import DustMaps
    from gaia_asteroseismology.stars.synthetic_photometry import SyntheticPhotometry
    z = np.load(path or support.DATA / "december_list" / "query.npz")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(z["source_id"].size, n, replace=False))
    g, plx, plx_e, bprp = (np.asarray(z[k][idx], float) for k in ("phot_g_mean_mag", "parallax", "parallax_error",
                                                                  "bp_rp"))
    l, b, dec = (np.asarray(z[k][idx], float) for k in ("l", "b", "dec"))
    variable = np.asarray(z["phot_variable_flag"][idx]) == "VARIABLE"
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
    return log_l[ok], teff[ok], g[ok], variable[ok]


def mix(log_l_dr3, g_dr3, g_centre, sigma_med, n: int = N_POP, seed: int = SEED, amp_factor: float = 1.0,
        weights_l=None):
    """The population's stars at DR3 magnitudes and the simulator's errors (module docstring): their S/N in T1."""
    from gaia_asteroseismology.population_inference.population_model import default_population
    from gaia_asteroseismology.stars.selection import T1_BOX
    rng = np.random.default_rng(seed)
    pop = default_population(template=True, metallicity=True)
    s = pop.sample(n, rng)
    keep = (s["l"] >= T1_BOX.log_l[0]) & (s["l"] <= T1_BOX.log_l[1]) & (s["teff"] >= T1_BOX.teff[0]) & (s["teff"] <= T1_BOX.teff[1])
    l, amp = s["l"][keep], amp_factor * s["amplitude"][keep]
    g = np.full(l.size, np.nan)
    edges = np.arange(T1_BOX.log_l[0], T1_BOX.log_l[1] + L_BIN, L_BIN)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        pool = g_dr3[(log_l_dr3 >= a) & (log_l_dr3 < b)]
        m = (l >= a) & (l < b)
        if pool.size and m.any():
            g[m] = rng.choice(pool, m.sum())
    sigma = np.interp(g, g_centre, sigma_med)
    ok = np.isfinite(g) & (g >= T1_BOX.g[0]) & (g <= T1_BOX.g[1]) & (amp <= MAX_RMS)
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


LPV_RMS_PER_AMPLITUDE = 0.921 / np.sqrt(2.0)   # a G semi-amplitude [mag] to the fundamental's rms in relative flux
NON_LPV_RMS_MAX = 0.921 * 0.1 / 3.29            # outside the LPV catalogue: 5–95 % range < 0.1 mag, σ < 0.1/3.29 mag


def dr3_measured(g_centre, sigma_med, weights, seed: int = SEED):
    """T1's S/N from DR3's measured amplitudes (module docstring, "Rebuilt"): the rehearsal sample's T1-like giants
    (FLAME's L, GSP-Phot's T_eff, G 8–13), weighted to the December list's luminosities (0.1 dex bins); each LPV's rms
    its fundamental's, 0.921 A/√2 (``lpv_amplitude``, the half peak-to-peak of the fundamental Fourier term in G,
    Lebzelter et al. 2023), at least; every other star's between the amplitude relation at its ν_max (from L, T_eff and
    1.2 M☉; 0.1 dex scatter: ``low``) and the catalogue's threshold (its 5–95 % range under 0.1 mag: ``high``). Returns
    the S/N of both bounds, the weights, the LPV flags and the stars' log L."""
    from gaia_asteroseismology.population_inference.population_model import AmplitudeRelation
    from gaia_asteroseismology.population_inference.scaling_relations import NUMAX_SUN, TEFF_SUN
    from gaia_asteroseismology.stars.selection import T1_BOX
    z = np.load(support.DATA / "dr3_rehearsal" / "sample.npz", allow_pickle=True)
    log_l = np.log10(np.asarray(z["lum_flame"], float))
    teff = np.asarray(z["teff_gspphot"], float)
    g = np.asarray(z["phot_g_mean_mag"], float)
    amp = np.asarray(z["lpv_amplitude"], float)
    keep = ((log_l >= T1_BOX.log_l[0]) & (log_l <= T1_BOX.log_l[1]) & (teff >= T1_BOX.teff[0]) & (teff <= T1_BOX.teff[1])
            & (g >= T1_BOX.g[0]) & (g <= T1_BOX.g[1]))
    log_l, teff, g, amp = log_l[keep], teff[keep], g[keep], amp[keep]
    lpv = np.isfinite(amp)
    numax = NUMAX_SUN * MASS * (teff / TEFF_SUN) ** 3.5 / 10**log_l          # g ∝ M/R², R² ∝ L/T⁴, ν_max ∝ g T^−½
    rng = np.random.default_rng(seed)
    relation = AmplitudeRelation().sample(numax, teff, rng)
    low = np.where(lpv, LPV_RMS_PER_AMPLITUDE * amp, relation)
    high = np.where(lpv, LPV_RMS_PER_AMPLITUDE * amp, np.maximum(relation, NON_LPV_RMS_MAX))
    sigma = np.interp(g, g_centre, sigma_med)
    in_domain = low <= MAX_RMS                                              # T1's cut on the signal's rms
    centres, dens = weights
    edges = np.append(centres - L_BIN / 2, centres[-1] + L_BIN / 2)
    have = np.histogram(log_l, edges)[0].astype(float)
    w = np.interp(log_l, centres, dens / np.maximum(have / have.sum(), 1e-12))
    m = in_domain
    return low[m] / sigma[m], high[m] / sigma[m], w[m], lpv[m], log_l[m]


def t1_measured(g_centre, sigma_med, weights, f_var, l_list, g_list, var_list, amp_high: float = AMP_FACTORS[0],
                seed: int = SEED):
    """T1's S/N with every star in it, not only DR3's variable candidates (corrected 2026-11-28: study 41's sample was
    selected on ``has_epoch_photometry``, which in DR3 means variable candidates, 99.4 % of its T1 giants, while they are
    a fifth of T1, 2 % at log L 2.6 to three quarters at 3.6). In each 0.1 dex bin of log L, the list's variable
    fraction f_var of the weight goes to ``dr3_measured``'s variable candidates (the LPVs measured, the others between
    the amplitude relation and the threshold), and 1 − f_var to stars DR3 found constant, at the list's non-variable
    magnitudes with the amplitude relation (``low``) or ``amp_high`` times it (``high``: the modes' visibilities), capped
    at S/N ``QUIET_SNR_MAX`` (above it DR3 would have flagged the star). Returns
    the S/N of both bounds, the weights, the LPV flags (the non-variables none), the variable flags."""
    centres, dens = weights
    snr_lo_v, snr_hi_v, w_v, lpv_v, l_v = dr3_measured(g_centre, sigma_med, weights, seed)
    f_of = lambda ll: np.interp(ll, centres, f_var)                                   # noqa: E731
    w_v = w_v * f_of(l_v)
    w_v *= np.sum(dens * f_var) / w_v.sum()
    quiet = ~var_list
    dens_q = dens * (1 - f_var)
    snr_lo_q, *_, w_q = mix(l_list[quiet], g_list[quiet], g_centre, sigma_med, weights_l=(centres, dens_q))
    snr_hi_q, *_, w_qh = mix(l_list[quiet], g_list[quiet], g_centre, sigma_med, amp_factor=amp_high,
                             weights_l=(centres, dens_q))
    snr_hi_q = np.minimum(snr_hi_q, QUIET_SNR_MAX)                                   # DR3 would have flagged it
    w_q *= np.sum(dens_q) / w_q.sum()
    w_qh *= np.sum(dens_q) / w_qh.sum()
    lo = (np.concatenate([snr_lo_v, snr_lo_q]), np.concatenate([w_v, w_q]))
    hi = (np.concatenate([snr_hi_v, snr_hi_q]), np.concatenate([w_v, w_qh]))
    lpv = np.concatenate([lpv_v, np.zeros(snr_lo_q.size, bool)])
    return lo, hi, lpv, float(np.sum(w_v[lpv_v]) / (np.sum(w_v) + np.sum(w_q)))


def list_weights(log_l, teff, g, variable=None):
    """The December list's stars in T1's domain (luminosity, temperature, G): their luminosity density in 0.1 dex bins
    (the population's luminosities reweighted to it), their (log L, G) for the magnitudes, their number, and with
    ``variable`` (DR3's VARIABLE flag) the variable candidates' fraction in each bin and the stars' flags."""
    from gaia_asteroseismology.stars.selection import T1_BOX
    keep = ((log_l >= T1_BOX.log_l[0]) & (log_l <= T1_BOX.log_l[1]) & (teff >= T1_BOX.teff[0]) & (teff <= T1_BOX.teff[1])
            & (g >= T1_BOX.g[0]) & (g <= T1_BOX.g[1]))
    edges = np.arange(T1_BOX.log_l[0], T1_BOX.log_l[1] + L_BIN / 2, L_BIN)
    hist, _ = np.histogram(log_l[keep], edges)
    out = ((0.5 * (edges[:-1] + edges[1:]), hist / hist.sum()), log_l[keep], g[keep], int(keep.sum()))
    if variable is None:
        return out
    var_hist, _ = np.histogram(log_l[keep & variable], edges)
    return (*out, var_hist / np.maximum(hist, 1), variable[keep])


def figure_measured(snr_lo, snr_hi, w, lpv, s_model, s_lo, s_hi, s_all_lo=None, s_all_hi=None):
    """be02: T1's S/N from DR3's measured amplitudes. Left: the LPVs' S/N (measured) and the other stars' between the
    amplitude relation (low) and the LPV catalogue's threshold (high). Right: the strata's shares, the amplitude
    relation alone (be01) against DR3's, its two bounds."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    with style(), plt.rc_context({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
                                  "legend.fontsize": 12}):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
        bins = np.logspace(-2, 3, 61)
        tot = w.sum()
        a1.hist(snr_lo[lpv], bins, weights=100 * w[lpv] / tot, histtype="stepfilled", color="tab:red", alpha=0.5,
                label="LPVs (measured)")
        a1.hist(snr_lo[~lpv], bins, weights=100 * w[~lpv] / tot, histtype="step", lw=2, color="tab:blue",
                label="others, relation")
        a1.hist(snr_hi[~lpv], bins, weights=100 * w[~lpv] / tot, histtype="step", lw=2, ls="--", color="tab:blue",
                label="others, threshold")
        for e in EDGES[1:-1]:
            a1.axvline(e, color="k", lw=0.8, ls=":")
        a1.set(xscale="log", xlabel="S/N", ylabel=r"stars per bin [\%]")
        a1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a1.legend(frameon=False, loc="upper left")
        x = np.arange(5)
        bars = [(s_model, "tab:gray", "amplitude relation"), (s_lo, "tab:blue", "DR3 variables, low"),
                (s_hi, "tab:red", "DR3 variables, high")]
        if s_all_lo is not None:
            bars += [(s_all_lo, "tab:green", "all of T1, low"), (s_all_hi, "tab:olive", "all of T1, high")]
        width = 0.8 / len(bars)
        for j, (sh, colour, label) in enumerate(bars):
            a2.bar(x + (j - (len(bars) - 1) / 2) * width, 100 * np.asarray(sh), width, color=colour, label=label)
        a2.set_xticks(x, ["$<0.1$", "0.1–0.3", "0.3–1", "1–3", "$>3$"])
        a2.set(xlabel="S/N stratum", ylabel=r"share of T1's stars [\%]")
        a2.legend(frameon=False, loc="upper right")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "be02_snr_measured.pdf", bbox_inches="tight")
        plt.close(fig)


def main():
    g_centre, sigma_med, snr_prior = stream_errors()
    # the first route (study 41's DR3 giants for the magnitudes, the population's own luminosities), kept beside
    log_l_dr3, g_dr3 = dr3_luminosities()
    snr_dr3, *_, w_dr3 = mix(log_l_dr3, g_dr3, g_centre, sigma_med)
    # the December list: its luminosities weight the population's, its magnitudes at each luminosity
    log_l, teff, g, variable = december_luminosities()
    weights, l_list, g_list, n_t1, f_var, var_list = list_weights(log_l, teff, g, variable)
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
    snr_lo, snr_hi, w_m, lpv, _ = dr3_measured(g_centre, sigma_med, weights)
    s_lo, s_hi = shares_of(snr_lo, w_m), shares_of(snr_hi, w_m)
    (lo_snr, lo_w), (hi_snr, hi_w), _, lpv_t1 = t1_measured(g_centre, sigma_med, weights, f_var, l_list, g_list,
                                                            var_list)
    s_all_lo, s_all_hi = shares_of(lo_snr, lo_w), shares_of(hi_snr, hi_w)
    figure_measured(snr_lo, snr_hi, w_m, lpv, s_t1, s_lo, s_hi, s_all_lo, s_all_hi)
    var_t1 = float(np.sum(weights[1] * f_var))
    (out_dir / "shares.json").write_text(json.dumps({
        "edges": [float(e) for e in EDGES[:-1]] + ["inf"], "shares": s_all_lo.tolist(), "shares_high": s_all_hi.tolist(),
        "variables_only_shares": s_lo.tolist(), "variables_only_shares_high": s_hi.tolist(),
        "model_shares": s_t1.tolist(), "prior_shares": s_prior.tolist(), "dr3_giants_shares": s_dr3.tolist(),
        "variable_fraction": var_t1, "lpv_fraction": lpv_t1, "stars": int(lo_snr.size),
        "source": "study 71 (corrected 2026-11-28): all of T1; in each log L bin the December list's DR3 variable "
                  "fraction from DR3's measured amplitudes (LPVs; other variables at the amplitude relation), the rest "
                  "at the amplitude relation (shares) or twice it (shares_high)"}, indent=1))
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
    wl = w_m / w_m.sum()
    numbers["snmMeasStars"] = f"{snr_lo.size:,}".replace(",", "\\,")
    numbers["snmMeasLpv"] = f"{100 * np.sum(wl[lpv]):.0f}"
    numbers["snmNonLpvMax"] = f"{1e3 * NON_LPV_RMS_MAX:.0f}"
    for k, (a, b) in enumerate(zip(s_lo, s_hi, strict=True)):
        numbers[f"snmMeasLow{'ABCDE'[k]}"] = percent(a)
        numbers[f"snmMeasHigh{'ABCDE'[k]}"] = percent(b)
    for k, (a, b) in enumerate(zip(s_all_lo, s_all_hi, strict=True)):
        numbers[f"snmAllLow{'ABCDE'[k]}"] = percent(a)
        numbers[f"snmAllHigh{'ABCDE'[k]}"] = percent(b)
    centres = weights[0]
    numbers["snmVarShare"] = f"{100 * var_t1:.0f}"
    numbers["snmLpvShare"] = f"{100 * lpv_t1:.0f}"
    for tag, lo_l, hi_l in (("Faint", 2.5, 2.7), ("Mid", 2.9, 3.1), ("Bright", 3.5, 3.7)):
        m = (centres > lo_l) & (centres < hi_l)
        numbers[f"snmVar{tag}"] = percent(float(np.sum(weights[1][m] * f_var[m]) / np.sum(weights[1][m])))
    print("all of T1, the quiet stars at the relation:", np.round(s_all_lo, 4).tolist())
    print("all of T1, the quiet stars at twice it:", np.round(s_all_hi, 4).tolist(), "variable", round(var_t1, 3),
          "LPV", round(lpv_t1, 3))
    print("measured, non-LPVs at the relation:", np.round(s_lo, 4).tolist())
    print("measured, non-LPVs at the threshold:", np.round(s_hi, 4).tolist(), "LPV share", round(float(np.sum(wl[lpv])), 3))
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
