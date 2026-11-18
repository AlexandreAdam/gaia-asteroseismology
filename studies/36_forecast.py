"""
Study 36: what Gaia DR4 will give the first paper, and what it will cost. (T1; notes/forecast.tex.)

A forward model, from a Galaxy to the stars T1 can use: how many luminous giants Gaia sees, at what magnitude and
distance; their seismic signal from the laws calibrated with *Kepler*, and how far T1 extrapolates them; which of them
Gaia's sparse epochs detect, measure ν_max for, and resolve Δν for; how many pass T1's domain; and what analysing them
costs, by the exact pipeline and by the amortized one. Every assumption is a named constant below; the document
(notes/forecast.tex) states each with its source. Gaia DR3's counts will calibrate the least certain ones (the local
density of luminous giants, the bulge, the extinction).

The model, in order:

1. **The Galaxy**: a thin disc, a thick disc and a halo; the disc densities ρ ∝ e^{−R/h_R − |z|/h_z}, the halo
   ρ ∝ r^{−2.5}; each component's luminous giants (log L/L☉ ≥ 2.5) normalized by their local density at the Sun;
   N = 2π h_R² · 2 h_z · ρ_⊙ e^{R₀/h_R} for a disc, 4π ρ_⊙ R₀^{2.5} · 2(√r_max − √r_min) for the halo.
2. **The giants**: log L from a luminosity function dn/dlog L ∝ 10^{−β (log L − 2.5)}, reduced above the RGB tip
   (log L = 3.4, AGB stars only); the mass log-normal and [Fe/H] normal, per component; T_eff along the giant branch,
   log T_eff = log 4000 K − 0.058 (log L − 3) − 0.03 [Fe/H] + 0.02 N(0, 1) (the toy population's, hotter when poorer
   in metals).
3. **Magnitudes**: M_bol = 4.74 − 2.5 log L, M_G = M_bol − BC_G(T_eff) (Andrae et al. 2018, Eq. 7, Table 4), a dust
   layer of scale height h_d giving A_V = a_V h_d / |sin b| (1 − e^{−d |sin b| / h_d}), A_G = 0.8 A_V, and
   G = M_G + 5 log₁₀(d / 10 pc) + A_G.
4. **Gaia**: the per-transit error σ_G(G) of the simulator (``simulation.photometric_noise``), as a relative flux; the
   number of transits from the ecliptic latitude, the median of the DR4 scanning law's epoch library in bins of |β|.
5. **The signal**: ν_max = ν_max,☉ M L^{−1} (T_eff/T_eff,☉)^{3.5} (with an optional metallicity factor 10^{γ [Fe/H]},
   γ = 0 here); Δν from Stello et al. (2009); the rms in G, A = 860 ppm (ν_max / 1 µHz)^{−0.71} (T_eff / 5934 K)^{−0.8}
   (Mosser et al. 2012, the simulator's amplitude relation), all three calibrated with *Kepler* and extrapolated below.
6. **Detection**: S = (A/σ_G) √(N / 70); detected if S ≥ 0.5, ν_max measured if S ≥ 1, Δν resolved if S ≥ 3, ν_max
   within the sampling's reach (periods 2 d to a third of the 2000-day baseline). Placeholders from studies 17 and E3,
   to be replaced by E4's and E5's measured curves.
7. **T1's domain** (``amortized.domain.T1``): log L ∈ [2.5, 3.7], T_eff ∈ [3300, 5200] K, G ∈ [8, 13], at least 30
   transits, A ≤ 0.1.
8. **Compute**: the costs measured so far (data/numbers.json): the exact pipeline per star (E2's profiling on an A100,
   E3's run, the genoa CPU nodes), the amortized pipeline per star (study 22's model for 10⁸ stars: the head's samples,
   the pilot, the safety band, the exact tier per flagged star), a training (the smoke run's step time); totals against
   the number of stars and the share the exact tier takes.

Figures ae01–ae04 and the numbers ``fc…``. Usage: ``python studies/36_forecast.py`` (a minute).
"""
from __future__ import annotations

import json

import numpy as np
import study_support as support

from gaia_asteroseismology.amortized.domain import T1
from gaia_asteroseismology.conventions import PER_DAY_PER_MICROHERTZ
from gaia_asteroseismology.simulation.photometric_noise import per_transit_error
from gaia_asteroseismology.simulation.star_data import relative_error
from gaia_asteroseismology.stars.solar_like import large_separation

SEED, N_MC = 36, 400_000                 # Monte Carlo stars per component
R0, Z0 = 8200.0, 20.0                    # the Sun's galactocentric radius and height [pc]
# The Galaxy (notes/forecast.tex, Sect. 2): each component's local mass in stars alive today, its geometry, its star
# formation history (a window of ages, the rate flat within it), and its metallicities.
COMPONENTS = {
    "thin": {"rho_alive": 0.040, "h_R": 2600.0, "h_z": 300.0, "ages": (0.0, 10.0)},
    "thick": {"rho_alive": 0.0048, "h_R": 3000.0, "h_z": 900.0, "ages": (10.0, 12.0)},
    "halo": {"rho_alive": 0.0002, "r_range": (1000.0, 100_000.0), "ages": (12.0, 13.0)},
}
# Stars: the initial mass function (Kroupa 2001: dN/dM ∝ M^{−α}, α = 1.3 below 0.5 M☉, 2.3 above), lifetimes
# t(M) = 10 Gyr (M/M☉)^{−2.5}, and the giants' climb, set by the growth of their helium core: L = 2.3 × 10⁵ L☉ (M_c/M☉)⁶,
# Ṁ_c = L / (X Q_H), X = 0.7 the envelope's hydrogen, Q_H = 0.007 c² the energy hydrogen burning releases per gram.
IMF = ((0.08, 0.5, 1.3), (0.5, 100.0, 2.3))
LIFETIME_10, LIFETIME_SLOPE = 10.0, -2.5
CORE_L0, CORE_POWER, X_H = 2.3e5, 6.0, 0.7
LOG_L_MIN, LOG_L_AGB_END = 2.5, 4.0
AGB_WEIGHT, MASS_NO_RGB_TIP = 0.5, 2.0   # the AGB's time per dex, relative to the RGB's; heavier stars skip the RGB's top
LF_BREAK, LF_STEEPEN = 3.0, 0.0          # above log L = LF_BREAK the time per dex falls by a further 10^{−κ (log L − break)}
DUST_A_V, DUST_H = 0.7, 100.0            # A_V per kpc in the plane [mag/kpc]; the dust layer's scale height [pc]
A_G_OVER_A_V = 0.8
# The textbook values. Study 37 (--calibrate) fits these pieces to Gaia DR3; until that fit is settled the forecast
# uses them (UNCALIBRATED keeps them for the fit's reference curve)
UNCALIBRATED = {"AGB_WEIGHT": 0.5, "LF_BREAK": 3.0, "LF_STEEPEN": 0.0, "DUST_A_V": 0.7, "TEFF_AT_L3": 4000.0,
                "TEFF_SLOPE": 0.058}
TEFF_AT_L3, TEFF_SLOPE = 4000.0, 0.058   # the giant branch: T_eff at log L = 3 (solar metallicity) and −dlog T/dlog L
BC_HOT = (6.000e-02, 6.731e-05, -6.647e-08, 2.859e-11, -7.197e-15)     # Andrae et al. 2018, Table 4, 4000–8000 K
BC_COOL = (1.749e+00, 1.977e-03, 3.737e-07, -8.966e-11, -4.183e-14)    # 3300–4000 K
NUMAX_SUN, TEFF_SUN = 3090.0, 5777.0     # µHz, K
AMP0, AMP_SLOPE, AMP_TEFF = 860e-6, -0.71, -0.8                       # Mosser et al. 2012 (the simulator's)
KEPLER_NUMAX = 1.0                       # µHz: below it the laws are extrapolated (Kepler's luminous giants; to check)
N_REF, S_DETECT, S_NUMAX, S_DNU = 70, 0.5, 1.0, 3.0
BASELINE = 2000.0                        # days
G_BINS = np.arange(5.0, 16.01, 0.5)
LABELS = {"thin": "thin disc", "thick": "thick disc", "halo": "halo"}
BIG = {"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 16, "ytick.labelsize": 16,
       "legend.fontsize": 14}


# --- 1. the Galaxy ---------------------------------------------------------------------------------------------------
def imf(mass):
    """Kroupa's initial mass function, stars per M☉ of mass formed, per M☉ of stellar mass (normalized below)."""
    m = np.asarray(mass, float)
    lo = m < 0.5
    return np.where(lo, (m / 0.5) ** -1.3, (m / 0.5) ** -2.3) * IMF_NORM


def _imf_norm():
    m = np.geomspace(0.08, 100.0, 200_001)
    raw = np.where(m < 0.5, (m / 0.5) ** -1.3, (m / 0.5) ** -2.3)
    return 1.0 / np.trapezoid(m * raw, m)                                   # ∫ M ξ(M) dM = 1 M☉


IMF_NORM = _imf_norm()


def lifetime(mass):
    """Main-sequence lifetime [Gyr]."""
    return LIFETIME_10 * np.asarray(mass, float) ** LIFETIME_SLOPE


def turnoff_mass(age):
    """The mass whose lifetime is ``age`` [Gyr]: the giants of a population that age."""
    return (np.asarray(age, float) / LIFETIME_10) ** (1.0 / LIFETIME_SLOPE)


def core_mass(log_l):
    return (10 ** np.asarray(log_l, float) / CORE_L0) ** (1.0 / CORE_POWER)


def years_per_dex(log_l):
    """The time a giant spends per dex of luminosity [yr]: L = L₀ M_c⁶ and Ṁ_c = L/(X Q_H) give
    dt/dlog L = ln 10 · M_c / (6 L / (X Q_H))."""
    q_h = 0.007 * 2.998e10**2                                             # erg g⁻¹
    lsun_per_year, msun = 3.828e33 * 3.156e7, 1.989e33                     # erg yr⁻¹, g
    growth = lsun_per_year / (X_H * q_h) / msun                            # Ṁ_c per L☉ [M☉ yr⁻¹]
    return np.log(10.0) * core_mass(log_l) / (CORE_POWER * growth * 10 ** np.asarray(log_l, float))


LOG_L_TIP = float(np.log10(CORE_L0 * 0.47**CORE_POWER))                    # helium ignites at M_c ≈ 0.47 M☉


def phase_weight(log_l, mass):
    """How many giant phases a star of this mass spends at this luminosity, per dex, relative to the RGB: the RGB up to
    its tip (only below ``MASS_NO_RGB_TIP``), and the AGB, with weight ``AGB_WEIGHT``, up to ``LOG_L_AGB_END``; both
    times the luminosity function's steepening above its break (``steepening``)."""
    log_l, mass = np.asarray(log_l, float), np.asarray(mass, float)
    rgb = (log_l <= LOG_L_TIP) & (mass <= MASS_NO_RGB_TIP)
    agb = log_l <= LOG_L_AGB_END + 0.01
    return (rgb.astype(float) + AGB_WEIGHT * agb) * steepening(log_l)


def steepening(log_l, brk=None, kappa=None):
    """The luminosity function's extra fall above its break, 10^{−κ max(0, log L − break)} (calibrated on DR3)."""
    brk = LF_BREAK if brk is None else brk
    kappa = LF_STEEPEN if kappa is None else kappa
    return 10 ** (-kappa * np.maximum(np.asarray(log_l, float) - brk, 0.0))


def mass_grid(c):
    lo, hi = c["ages"]
    m_lo, m_hi = turnoff_mass(max(hi, 1e-3)), turnoff_mass(max(lo, 0.3))   # the youngest ages cap the mass at ~6 M☉
    return np.geomspace(m_lo, min(m_hi, 8.0), 400)


LOG_L_GRID = np.linspace(LOG_L_MIN, LOG_L_AGB_END, 301)


def giants_per_formed_mass(c) -> np.ndarray:
    """dN/(dM dlog L) of luminous giants per M☉ ever formed in the component (grid ``mass_grid`` × ``LOG_L_GRID``):
    stars of mass M are giants now if born a lifetime ago, at the formation rate per unit time ψ = 1/(age window), so
    dN/(dM dlog L) = ψ ξ(M) w(L, M) dt/dlog L."""
    lo, hi = c["ages"]
    rate = 1.0 / ((hi - lo) * 1e9)                                           # M☉ formed per yr, per M☉ formed
    m = mass_grid(c)
    w = phase_weight(LOG_L_GRID[None, :], m[:, None]) * years_per_dex(LOG_L_GRID)[None, :]
    return rate * imf(m)[:, None] * w


def alive_fraction(c) -> float:
    """The share of the mass formed still in living stars, averaged over the component's ages."""
    lo, hi = c["ages"]
    m = np.geomspace(0.08, 100.0, 20_001)
    out = []
    for age in np.linspace(max(lo, 0.05), hi, 41):
        alive = m <= turnoff_mass(age)
        out.append(np.trapezoid(np.where(alive, m * imf(m), 0.0), m))
    return float(np.mean(out))


def local_giants(c) -> float:
    """The local density of luminous giants [pc⁻³]: the mass formed, ρ_alive / f_alive, times giants per mass formed."""
    dens = giants_per_formed_mass(c)
    per_mass = np.trapezoid(np.trapezoid(dens, LOG_L_GRID, axis=1), mass_grid(c))
    return c["rho_alive"] / alive_fraction(c) * per_mass


def component_total(c: dict) -> float:
    """The component's luminous giants in the whole Galaxy, from its local density (module docstring)."""
    rho = local_giants(c)
    if "r_range" in c:
        lo, hi = c["r_range"]
        return 4 * np.pi * rho * R0**2.5 * 2 * (np.sqrt(hi) - np.sqrt(lo))
    return 2 * np.pi * c["h_R"] ** 2 * 2 * c["h_z"] * rho * np.exp(R0 / c["h_R"])


def masses_and_luminosities(c, n, rng):
    """n giants' (M, log L) drawn from dN/(dM dlog L) (``giants_per_formed_mass``) on its grid, jittered in each cell."""
    dens = giants_per_formed_mass(c)
    m = mass_grid(c)
    cell = dens * np.gradient(m)[:, None] * np.gradient(LOG_L_GRID)[None, :]
    k = rng.choice(cell.size, n, p=(cell / cell.sum()).ravel())
    i, j = np.unravel_index(k, cell.shape)
    dm = np.gradient(np.log(m))[i]
    return m[i] * np.exp(dm * (rng.random(n) - 0.5)), LOG_L_GRID[j] + np.gradient(LOG_L_GRID)[j] * (rng.random(n) - 0.5)


def metallicities(name, age, radius, rng):
    """[Fe/H]: in the thin disc an age-metallicity relation and a radial gradient, in the thick disc and the halo a
    spread about their means (module docstring)."""
    n = np.size(age)
    if name == "thin":
        return 0.05 - 0.04 * age - 0.06 * (radius - R0) / 1000.0 + 0.15 * rng.standard_normal(n)
    if name == "thick":
        return -0.5 + 0.25 * rng.standard_normal(n)
    return -1.5 + 0.5 * rng.standard_normal(n)


def positions(c: dict, n: int, rng) -> np.ndarray:
    """Galactocentric (x, y, z) [pc] of n stars of a component."""
    if "r_range" in c:
        lo, hi = c["r_range"]
        r = (np.sqrt(lo) + rng.random(n) * (np.sqrt(hi) - np.sqrt(lo))) ** 2          # ρ r² ∝ r^{−1/2}
        mu, phi = rng.uniform(-1, 1, n), rng.uniform(0, 2 * np.pi, n)
        s = np.sqrt(1 - mu**2)
        return np.stack([r * s * np.cos(phi), r * s * np.sin(phi), r * mu], 1)
    radius = rng.gamma(2.0, c["h_R"], n)                                             # Σ ∝ e^{−R/h}: R ~ Γ(2, h)
    phi = rng.uniform(0, 2 * np.pi, n)
    z = rng.laplace(0.0, c["h_z"], n)
    return np.stack([radius * np.cos(phi), radius * np.sin(phi), z], 1)


def heliocentric(xyz):
    """Distance [pc] and galactic (l, b) [rad] seen from the Sun at (R₀, 0, z₀)."""
    d = xyz - np.array([-R0, 0.0, Z0])
    dist = np.linalg.norm(d, axis=1)
    return dist, np.arctan2(d[:, 1], d[:, 0]), np.arcsin(d[:, 2] / dist)


# --- 2. the giants, 3. magnitudes ------------------------------------------------------------------------------------
def giant_teff(log_l, feh, eps, at_l3=None, slope=None):
    """The giant branch: log T_eff = log T₃ − s (log L − 3) − 0.03 [Fe/H] + 0.02 ε."""
    at_l3 = TEFF_AT_L3 if at_l3 is None else at_l3
    slope = TEFF_SLOPE if slope is None else slope
    return 10 ** (np.log10(at_l3) - slope * (log_l - 3.0) - 0.03 * feh + 0.02 * eps)


def bolometric_correction(teff):
    """BC_G(T_eff) = M_bol − M_G, Andrae et al. 2018, Eq. 7 (held at its 3300 K value below its range)."""
    teff = np.maximum(np.asarray(teff, float), 3300.0)
    x = teff - 5772.0                                                    # Andrae et al.'s solar T_eff
    hot = sum(a * x**i for i, a in enumerate(BC_HOT))
    cool = sum(a * x**i for i, a in enumerate(BC_COOL))
    return np.where(teff >= 4000.0, hot, cool)


def extinction_g(dist, b):
    s = np.maximum(np.abs(np.sin(b)), 1e-6)
    a_v = DUST_A_V * (DUST_H / 1000.0) / s * (1 - np.exp(-dist * s / DUST_H))
    return A_G_OVER_A_V * a_v


def ecliptic_latitude(l, b):
    from astropy import units as u
    from astropy.coordinates import BarycentricTrueEcliptic, SkyCoord
    c = SkyCoord(l=l * u.rad, b=b * u.rad, frame="galactic").transform_to(BarycentricTrueEcliptic())
    return np.radians(c.lat.deg)


def transits_by_latitude():
    """The median number of DR4 transits in bins of |β|, from the scanning law's epoch library."""
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    lib = build_epoch_library(3000, np.random.default_rng(SEED))
    n = np.array([lib.epochs(i, np.random.default_rng(i)).t.size for i in range(len(lib.lon))])
    beta = np.abs(lib.lat)
    edges = np.linspace(0, 90, 10)
    centres = 0.5 * (edges[1:] + edges[:-1])
    med = np.array([np.median(n[(beta >= a) & (beta < b)]) for a, b in zip(edges[:-1], edges[1:], strict=True)])
    return centres, med


def draw(rng):
    """Every component's Monte Carlo stars with their properties, signal and weights (stars represented per draw)."""
    beta_c, n_med = transits_by_latitude()
    out = []
    for name, c in COMPONENTS.items():
        xyz = positions(c, N_MC, rng)
        dist, l, b = heliocentric(xyz)
        mass, log_l = masses_and_luminosities(c, N_MC, rng)
        age = lifetime(mass)
        radius = np.hypot(xyz[:, 0], xyz[:, 1])
        feh = metallicities(name, age, radius, rng)
        log_m = np.log10(mass)
        teff_eps = rng.standard_normal(N_MC)
        teff = giant_teff(log_l, feh, teff_eps)
        m_g = 4.74 - 2.5 * log_l - bolometric_correction(teff)
        g = m_g + 5 * np.log10(dist / 10.0) + extinction_g(dist, b)
        numax = NUMAX_SUN * 10**log_m * 10 ** (-log_l) * (teff / TEFF_SUN) ** 3.5        # µHz
        dnu = large_separation(numax * PER_DAY_PER_MICROHERTZ) / PER_DAY_PER_MICROHERTZ      # the law in d⁻¹
        amp = AMP0 * numax**AMP_SLOPE * (teff / 5934.0) ** AMP_TEFF
        transits = np.interp(np.degrees(np.abs(ecliptic_latitude(l, b))), beta_c, n_med)
        out.append({"component": np.full(N_MC, name), "dist": dist, "l": l, "b": b, "log_l": log_l, "feh": feh, "age": age,
                    "teff": teff, "teff_eps": teff_eps, "mass": 10**log_m, "G": g, "m_g": m_g, "numax": numax, "dnu": dnu, "amp": amp,
                    "transits": transits, "weight": np.full(N_MC, component_total(c) / N_MC)})
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


# --- 6. detection, 7. T1's domain -------------------------------------------------------------------------------------
def detection(s: dict) -> dict:
    sigma = relative_error(per_transit_error(s["G"]))
    snr = s["amp"] / sigma * np.sqrt(s["transits"] / N_REF)
    reach = (s["numax"] < 1e6 / (2 * 86400.0)) & (s["numax"] > 3e6 / (BASELINE * 86400.0))
    in_t1 = ((s["log_l"] >= T1.log_l[0]) & (s["log_l"] <= T1.log_l[1]) & (s["teff"] >= T1.teff[0])
             & (s["teff"] <= T1.teff[1]) & (s["G"] >= T1.g[0]) & (s["G"] <= T1.g[1])
             & (s["transits"] >= T1.min_rows) & (s["amp"] <= T1.max_scale))
    return {"snr": snr, "detected": snr >= S_DETECT, "numax_ok": (snr >= S_NUMAX) & reach,
            "dnu_ok": (snr >= S_DNU) & reach, "t1": in_t1}


# --- 8. compute -----------------------------------------------------------------------------------------------------
def measured() -> dict:
    """The costs measured so far, read from data/numbers.json (their studies named in the document)."""
    num = json.loads((support.ROOT / "data" / "numbers.json").read_text())

    def val(key):
        return float(str(num[key]).replace("\\,", ""))

    per_1e8 = 1e8
    return {"exact_a100_s": val("eTwoPadSecA"), "exact_e3_s": val("eThreeSecondsStar"),
            "exact_genoa_core_s": val("eTwoSecGenoa"),
            "head_a100_s": val("nwComputeThreeHead") * 3600 / per_1e8,
            "band_a100_s": val("nwComputeThreeBand") * 3600 / per_1e8,
            "pilot_a100_s": val("nwPilotHours") * 3600 / per_1e8,
            "exact_tier_share": val("nwTargetThreeShare") / 100,
            "exact_tier_a100_s": val("nwComputeThreeExact") * 3600 / (val("nwTargetThreeShare") / 100 * per_1e8),
            "debias_a100_h": 13.0,
            "training_a100_h": val("lsmTrainingHours"), "training_cpus": 13}


def costs(n_stars, share, m, trainings: int = 6) -> dict:
    """GPU- and CPU-hours for n stars: the exact pipeline, and the amortized one with ``share`` of the stars in the exact
    tier (module docstring)."""
    exact_gpu = n_stars * m["exact_a100_s"] / 3600
    exact_cpu = n_stars * m["exact_genoa_core_s"] / 3600
    train_gpu = trainings * m["training_a100_h"]
    ml_gpu = (train_gpu + m["debias_a100_h"]
              + n_stars * (m["head_a100_s"] + m["band_a100_s"] + m["pilot_a100_s"]
                           + share * m["exact_tier_a100_s"]) / 3600)
    return {"exact_gpu": exact_gpu, "exact_cpu": exact_cpu, "ml_gpu": ml_gpu,
            "ml_cpu": train_gpu * m["training_cpus"] + ml_gpu, "train_gpu": train_gpu}


# --- figures and numbers ---------------------------------------------------------------------------------------------
def figure_counts(s, det):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        centres = 0.5 * (G_BINS[1:] + G_BINS[:-1])
        bottom = np.zeros(centres.size)
        for k, name in enumerate(COMPONENTS):
            sel = s["component"] == name
            h, _ = np.histogram(s["G"][sel], G_BINS, weights=s["weight"][sel])
            axes[0].bar(centres, h, 0.5, bottom=bottom, color=support.COLORS[k], label=LABELS[name])
            bottom += h
        h, _ = np.histogram(s["G"][det["t1"]], G_BINS, weights=s["weight"][det["t1"]])
        axes[0].step(centres, h, where="mid", color="k", lw=3, label="our selection")
        axes[0].axvspan(*T1.g, color="0.85", zorder=-1)
        axes[0].set(yscale="log", xlabel="G [mag]", ylabel="luminous giants per 0.5 mag", xlim=(5, 16))
        axes[0].legend(frameon=False, loc="upper left")
        sel = det["t1"]
        axes[1].hist(s["dist"][sel] / 1000, bins=np.linspace(0, 12, 49), weights=s["weight"][sel], color=support.COLORS[0])
        axes[1].set(xlabel="distance [kpc]", ylabel="selected stars per 0.25 kpc")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ae01_forecast_counts.pdf")
        plt.close(fig)


def figure_laws(s, det, rng):
    import matplotlib.pyplot as plt
    sel = np.flatnonzero(det["t1"])
    pick = rng.choice(sel, min(6000, sel.size), replace=False, p=s["weight"][sel] / s["weight"][sel].sum())
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        ok = det["numax_ok"][pick]
        axes[0].scatter(s["numax"][pick][~ok], s["log_l"][pick][~ok], s=4, color="0.6", label=r"$\nu_{\max}$ not measured")
        axes[0].scatter(s["numax"][pick][ok], s["log_l"][pick][ok], s=4, color=support.COLORS[0],
                        label=r"$\nu_{\max}$ measured")
        axes[0].axvspan(KEPLER_NUMAX, 10, color=support.COLORS[1], alpha=0.15, label="Kepler's calibration")
        axes[0].axhline(LOG_L_TIP, color="0.4", lw=1.5, ls="--")
        axes[0].set(xscale="log", xlim=(0.005, 10), xlabel=r"$\nu_{\max}$ [$\mu$Hz]", ylabel=r"$\log L/L_\odot$")
        axes[0].legend(frameon=False, loc="lower left", markerscale=4)
        bins = np.linspace(-3, 0.8, 39)
        for k, name in enumerate(COMPONENTS):
            m = det["t1"] & det["numax_ok"] & (s["component"] == name)
            axes[1].hist(s["feh"][m], bins=bins, weights=s["weight"][m], histtype="step", lw=3, color=support.COLORS[k],
                         label=LABELS[name])
        axes[1].set(yscale="log", xlabel="[Fe/H]", ylabel=r"selected stars with $\nu_{\max}$, per 0.1 dex")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ae02_forecast_laws.pdf")
        plt.close(fig)


def figure_detection(s, det):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(9, 6))
        centres = 0.5 * (G_BINS[1:] + G_BINS[:-1])
        base = (s["log_l"] >= T1.log_l[0]) & (s["log_l"] <= T1.log_l[1]) & (s["amp"] <= T1.max_scale)
        for k, (key, label) in enumerate((("detected", "detected"), ("numax_ok", r"$\nu_{\max}$ measured"),
                                          ("dnu_ok", r"$\Delta\nu$ resolved"))):
            num, _ = np.histogram(s["G"][base & det[key]], G_BINS, weights=s["weight"][base & det[key]])
            den, _ = np.histogram(s["G"][base], G_BINS, weights=s["weight"][base])
            ax.plot(centres, np.where(den > 0, num / np.maximum(den, 1e-300), np.nan), lw=3, marker="o",
                    color=support.COLORS[k], label=label)
        ax.axvspan(*T1.g, color="0.9", zorder=-1)
        ax.set(xlabel="G [mag]", ylabel="fraction of selected giants", ylim=(0, 1.02), xlim=(5, 16))
        ax.legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ae03_forecast_detection.pdf")
        plt.close(fig)


def figure_compute(m, n_t1):
    import matplotlib.pyplot as plt
    n = np.logspace(4, 9, 60)
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(10, 6.5))
        c = costs(n, m["exact_tier_share"], m)
        ax.plot(n, c["exact_gpu"], color=support.COLORS[3], lw=3, label="classical pipeline")
        for k, share in enumerate((m["exact_tier_share"], 0.2, 0.5)):
            ax.plot(n, costs(n, share, m)["ml_gpu"], color=support.COLORS[0], lw=3, ls=("-", "--", ":")[k],
                    label=rf"neural network, {100 * share:.0f}\,\% beyond its limit")
        ax.axvline(n_t1, color="0.4", lw=1.5)
        ax.text(n_t1 * 1.15, 2e5, "our selection", fontsize=16)
        ax.set(xscale="log", yscale="log", xlabel="stars analysed", ylabel="GPU-hours")
        ax.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ae04_forecast_compute.pdf")
        plt.close(fig)


def sci(x):
    return support.sci(x, 1) if x >= 1e4 else f"{x:,.0f}".replace(",", "\\,")


def numbers(s, det, m) -> dict:
    w = s["weight"]
    g_window = (s["G"] >= T1.g[0]) & (s["G"] <= T1.g[1])
    t1 = det["t1"]
    n_t1 = float(w[t1].sum())
    num = {"fcGalaxy": sci(float(w.sum())),
           "fcYearsDexLow": support.sci(float(years_per_dex(2.5)), 1),
           "fcYearsDexMid": support.sci(float(years_per_dex(3.0)), 1),
           "fcTip": f"{LOG_L_TIP:.2f}", "fcCoreTip": "0.47",
           "fcCoreLow": f"{float(core_mass(2.5)):.2f}"}
    for name, word in (("thin", "Thin"), ("thick", "Thick"), ("halo", "Halo")):
        c = COMPONENTS[name]
        num[f"fcRho{word}"] = support.sci(local_giants(c), 1)
        num[f"fcAlive{word}"] = f"{alive_fraction(c):.2f}"
        sel = t1 & det["numax_ok"] & (s["component"] == name)
        if sel.any():
            q = np.percentile(s["mass"][sel], [16, 50, 84])
            num[f"fcMass{word}"] = f"{q[1]:.2f}"
            num[f"fcMassLo{word}"], num[f"fcMassHi{word}"] = f"{q[0]:.2f}", f"{q[2]:.2f}"
    num.update({"fcWindow": sci(float(w[g_window].sum())), "fcTOne": sci(n_t1),
           "fcDetected": sci(float(w[t1 & det["detected"]].sum())),
           "fcNumax": sci(float(w[t1 & det["numax_ok"]].sum())), "fcDnu": sci(float(w[t1 & det["dnu_ok"]].sum())),
           "fcBeyondKepler": f"{100 * w[t1 & det['numax_ok'] & (s['numax'] < KEPLER_NUMAX)].sum() / max(w[t1 & det['numax_ok']].sum(), 1e-300):.0f}",
           "fcBeyondKeplerTenth": f"{100 * w[t1 & det['numax_ok'] & (s['numax'] < 0.1 * KEPLER_NUMAX)].sum() / max(w[t1 & det['numax_ok']].sum(), 1e-300):.0f}",
           "fcNumaxMin": f"{np.percentile(s['numax'][t1 & det['numax_ok']], 1):.2f}",
           "fcDistMedian": f"{np.median(s['dist'][t1]) / 1000:.1f}",
           "fcMetalPoor": sci(float(w[t1 & det["numax_ok"] & (s["feh"] < -1)].sum())),
           "fcFehSpread": f"{np.sqrt(np.cov(s['feh'][t1 & det['numax_ok']], aweights=w[t1 & det['numax_ok']])):.2f}"})
    for name, word in (("thin", "Thin"), ("thick", "Thick"), ("halo", "Halo")):
        sel = t1 & det["numax_ok"] & (s["component"] == name)
        num[f"fcNumax{word}"] = sci(float(w[sel].sum()))
    words = {"a100": "AOneHundred", "e3": "EThree"}                      # macro names: no digits
    for key, v in m.items():
        if key != "training_cpus":
            num["fcIn" + "".join(words.get(p, p.capitalize()) for p in key.split("_"))] = f"{v:.3g}"
    for label, n in (("TOne", n_t1), ("Window", float(w[g_window].sum())), ("Billion", 1e8)):
        for sh_label, share in (("Low", m["exact_tier_share"]), ("Mid", 0.2), ("High", 0.5)):
            num[f"fcMl{label}{sh_label}"] = sci(costs(n, share, m)["ml_gpu"])
        c = costs(n, m["exact_tier_share"], m)
        num[f"fcExactGpu{label}"] = sci(c["exact_gpu"])
        num[f"fcExactCpu{label}"] = sci(c["exact_cpu"])
    n_numax = float(w[t1 & det["numax_ok"]].sum())                      # the hybrid: exact on the measured, amortized on all
    hybrid = n_numax * m["exact_a100_s"] / 3600 + costs(n_t1, m["exact_tier_share"], m)["ml_gpu"]
    num["fcHybridTOne"] = sci(hybrid)
    num["fcHybridShare"] = f"{100 * hybrid / costs(n_t1, m['exact_tier_share'], m)['exact_gpu']:.0f}"
    exact = costs(n_t1, m["exact_tier_share"], m)["exact_gpu"]
    num["fcSpeedupLow"] = f"{exact / costs(n_t1, 0.5, m)['ml_gpu']:.0f}"
    num["fcSpeedupHigh"] = f"{exact / costs(n_t1, m['exact_tier_share'], m)['ml_gpu']:.0f}"
    num["fcExactDaysForty"] = f"{exact / 40 / 24:.0f}"
    for word, log_l in (("Low", 2.5), ("Tip", LOG_L_TIP)):              # where the selection sits in M_G (solar [Fe/H])
        teff = giant_teff(np.array([log_l]), 0.0, 0.0)
        num[f"fcMg{word}"] = f"{float(4.74 - 2.5 * log_l - bolometric_correction(teff)[0]):.1f}"
    num["fcTrainGpu"] = sci(costs(1, 0, m)["train_gpu"])
    num["fcTrainCpu"] = sci(costs(1, 0, m)["train_gpu"] * m["training_cpus"])
    return num


def main():
    support.apply_style()
    rng = np.random.default_rng(SEED)
    s = draw(rng)
    det = detection(s)
    m = measured()
    figure_counts(s, det)
    figure_laws(s, det, rng)
    figure_detection(s, det)
    figure_compute(m, float(s["weight"][det["t1"]].sum()))
    num = numbers(s, det, m)
    support.replace_numbers("fc", num)
    for k, v in num.items():
        print(f"{k:26s} {v}")


if __name__ == "__main__":
    main()
