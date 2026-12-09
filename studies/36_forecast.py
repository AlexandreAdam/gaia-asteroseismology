"""
Study 36: what Gaia DR4 will give the first paper, and what it will cost. (T1; notes/forecast.tex.)

A forward model, from a Galaxy to the stars T1 can use: how many luminous giants Gaia sees, at what magnitude and
distance; their seismic signal from the laws calibrated with *Kepler*, and how far T1 extrapolates them; which of them
Gaia's sparse epochs detect, measure ν_max for, and resolve Δν for; how many pass T1's domain; and what analysing them
costs, by the exact pipeline and by the amortized one, with the counts by component and by bin of metallicity. Every
assumption is a named constant below; the document (notes/forecast.tex) states each with its source; study 37 checks
the model against Gaia DR3's giants.

The model, in order:

1. **The Galaxy**: a thin disc, a thick disc and a halo; the disc densities ρ ∝ e^{−R/h_R − |z|/h_z}, the halo
   ρ ∝ r^{−2.5}; each component's mass normalized by its local density at the Sun, integrated over the Galaxy as
   2π h_R² · 2 h_z · ρ_⊙ e^{R₀/h_R} for a disc, 4π ρ_⊙ R₀^{2.5} · 2(√r_max − √r_min) for the halo.
2. **The giants**: from MIST v1.2 isochrones (Choi et al. 2016; Dotter 2016; v/v_crit = 0.4, Gaia EDR3 magnitudes; in
   data/isochrones/). Each draw is a star born in its component at a random time of the component's star formation
   history, with the [Fe/H] the component's law gives it (thin disc: falling with age and radius; thick disc and halo: a
   spread about their means); its luminous red giant (log L ≥ 2.5, T_eff ≤ 5500 K, the RGB, core helium burning, early
   and thermally pulsing AGB, M_init ≤ 8 M☉) comes from the nearest isochrone, drawn ∝ ξ(M_init) ΔM_init along it, so
   that the time spent at each luminosity, the AGB's share and the temperatures are the isochrone's. Its weight is the
   number of such giants per draw: the component's mass formed per draw times the isochrone's luminous red giants per
   M☉ formed. The component's mass formed is its local mass alive today over the share still alive (Kroupa's IMF and
   lifetimes t(M) = 10 Gyr M^{−2.5}) times its geometry's integral.
3. **Magnitudes**: M_G and G_BP − G_RP from the isochrone; a dust layer of scale height h_d giving
   A_V = a_V h_d / |sin b| (1 − e^{−d |sin b| / h_d}), A_G = 0.8 A_V, E(G_BP − G_RP) = 0.42 A_V, and
   G = M_G + 5 log₁₀(d / 10 pc) + A_G; a_V = 1.4 mag/kpc, set roughly by DR3's giants in the plane (study 37).
4. **Gaia**: the per-transit error σ_G(G) of the simulator (``simulation.photometric_noise``), as a relative flux; the
   number of transits from the ecliptic latitude, the median of the DR4 scanning law's epoch library in bins of |β|.
5. **The signal**: ν_max = ν_max,☉ M L^{−1} (T_eff/T_eff,☉)^{3.5} (with an optional metallicity factor 10^{γ [Fe/H]},
   γ = 0 here); Δν from Stello et al. (2009); the rms in G, A = 860 ppm (ν_max / 1 µHz)^{−0.71} (T_eff / 5934 K)^{−0.8}
   (Mosser et al. 2012, the simulator's amplitude relation), all three calibrated with *Kepler* and extrapolated below.
6. **Detection**: S = (A/σ_G) √(N / 70); detected if S ≥ 0.5, ν_max measured if S ≥ 1, Δν resolved if S ≥ 3, ν_max
   within the sampling's reach (periods 2 d to a third of the 2000-day baseline). Placeholders from studies 17 and E3,
   to be replaced by E4's and E5's measured curves.
7. **T1's domain** (``stars.selection.T1_BOX``): log L ∈ [2.5, 3.7], T_eff ∈ [3300, 5200] K, G ∈ [8, 13], at least 30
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

from gaia_asteroseismology.conventions import PER_DAY_PER_MICROHERTZ
from gaia_asteroseismology.simulation.photometric_noise import per_transit_error
from gaia_asteroseismology.simulation.star_data import relative_error
from gaia_asteroseismology.stars.selection import T1_BOX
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
# t(M) = 10 Gyr (M/M☉)^{−2.5} (for the share of the mass formed still alive), and the giants themselves from MIST v1.2
# isochrones (Choi et al. 2016; Dotter 2016; v/v_crit = 0.4, [α/Fe] = 0, Gaia EDR3 magnitudes): each giant's mass,
# luminosity, temperature, gravity, M_G and G_BP − G_RP from its age and metallicity.
IMF = ((0.08, 0.5, 1.3), (0.5, 100.0, 2.3))
LIFETIME_10, LIFETIME_SLOPE = 10.0, -2.5
MIST_RAW = support.ROOT / "data" / "isochrones" / "raw" / "MIST_v1.2_vvcrit0.4_UBVRIplus"
MIST_CACHE = support.ROOT / "data" / "isochrones" / "mist_giants.npz"
MIST_COLUMNS = {"log_age": 1, "m_init": 2, "mass": 3, "log_teff": 4, "logg": 5, "log_l": 6, "m_g": 30, "bp": 31,
                "rp": 32, "phase": 33}                                       # columns of the .iso.cmd files
GIANT_PHASES = (2.0, 3.0, 4.0, 5.0)      # MIST's RGB, core helium burning, early AGB, thermally pulsing AGB
LOG_L_MIN, TEFF_RED_MAX, MASS_MAX = 2.5, 5500.0, 8.0   # luminous red giants; heavier stars (supergiants) left out
DUST_A_V, DUST_H = 1.4, 100.0            # A_V per kpc in the plane [mag/kpc] (set by DR3's plane, study 37); h_d [pc]
A_G_OVER_A_V = 0.8
E_BPRP_OVER_A_V = 0.42                   # the dust's reddening of G_BP − G_RP per magnitude of A_V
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


def alive_fraction(c) -> float:
    """The share of the mass formed still in living stars, averaged over the component's ages."""
    lo, hi = c["ages"]
    m = np.geomspace(0.08, 100.0, 20_001)
    out = []
    for age in np.linspace(max(lo, 0.05), hi, 41):
        alive = m <= turnoff_mass(age)
        out.append(np.trapezoid(np.where(alive, m * imf(m), 0.0), m))
    return float(np.mean(out))


def component_mass_formed(c: dict) -> float:
    """The mass the component ever formed in stars [M☉]: its local mass alive today over the share still alive, times
    its geometry's integral (module docstring)."""
    rho = c["rho_alive"] / alive_fraction(c)
    if "r_range" in c:
        lo, hi = c["r_range"]
        return 4 * np.pi * rho * R0**2.5 * 2 * (np.sqrt(hi) - np.sqrt(lo))
    return 2 * np.pi * c["h_R"] ** 2 * 2 * c["h_z"] * rho * np.exp(R0 / c["h_R"])


def build_mist_cache():
    """The luminous red giants of every MIST isochrone, as plain arrays (cached): each EEP row with its number of stars
    per M☉ formed, dn = ξ(M_init) ΔM_init (ΔM_init the half-gaps to its neighbours along the isochrone)."""
    out = {k: [] for k in (*MIST_COLUMNS, "feh", "dn")}
    for path in sorted(MIST_RAW.glob("*.iso.cmd")):
        tag = path.name.split("_feh_")[1].split("_")[0]                      # e.g. m0.75, p0.25
        feh = float(tag[1:]) * (-1 if tag[0] == "m" else 1)
        d = np.loadtxt(path, comments="#")
        for age in np.unique(d[:, 1]):
            iso = d[d[:, 1] == age]
            m = iso[:, MIST_COLUMNS["m_init"]]
            dn = imf(m) * np.gradient(m)
            keep = (np.isin(iso[:, MIST_COLUMNS["phase"]], GIANT_PHASES) & (iso[:, MIST_COLUMNS["log_l"]] >= LOG_L_MIN)
                    & (10 ** iso[:, MIST_COLUMNS["log_teff"]] <= TEFF_RED_MAX) & (m <= MASS_MAX))
            for k, col in MIST_COLUMNS.items():
                out[k].append(iso[keep, col])
            out["feh"].append(np.full(keep.sum(), feh))
            out["dn"].append(dn[keep])
    arrays = {k: np.concatenate(v) for k, v in out.items()}
    MIST_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(MIST_CACHE, **arrays)
    return arrays


def mist():
    """The giants' table (``build_mist_cache``), indexed by isochrone: the grid of [Fe/H] and log age, each row's
    isochrone, and per isochrone the luminous red giants per M☉ formed, n_lum = Σ dn."""
    t = dict(np.load(MIST_CACHE)) if MIST_CACHE.exists() else build_mist_cache()
    fehs, ages = np.unique(t["feh"]), np.round(np.arange(5.0, 10.301, 0.05), 2)
    iso = np.searchsorted(fehs, t["feh"]) * ages.size + np.rint((t["log_age"] - 5.0) / 0.05).astype(int)
    order = np.argsort(iso, kind="stable")
    t = {k: v[order] for k, v in t.items()}
    iso = iso[order]
    n_iso = fehs.size * ages.size
    t.update({"iso": iso, "fehs": fehs, "ages": ages, "cum": np.cumsum(t["dn"]),
              "n_lum": np.bincount(iso, weights=t["dn"], minlength=n_iso),
              "first": np.searchsorted(iso, np.arange(n_iso)), "last": np.searchsorted(iso, np.arange(n_iso), "right")})
    return t


def nearest_isochrone(t, age, feh):
    """The isochrone nearest each star's age [Gyr] and [Fe/H] on MIST's grid."""
    ai = np.clip(np.rint((np.log10(np.maximum(age, 1e-4) * 1e9) - 5.0) / 0.05).astype(int), 0, t["ages"].size - 1)
    fi = np.searchsorted(0.5 * (t["fehs"][1:] + t["fehs"][:-1]), feh)
    return fi * t["ages"].size + ai


def giants_on_isochrones(t, iso, rng):
    """One luminous red giant per star from its isochrone, drawn with probability ∝ dn: the row index into ``t``. An
    isochrone without luminous red giants (n_lum = 0) gives row 0; such a star carries no weight."""
    start = np.where(t["first"][iso] > 0, t["cum"][np.maximum(t["first"][iso] - 1, 0)], 0.0)
    row = np.searchsorted(t["cum"], start + rng.random(iso.size) * t["n_lum"][iso], side="right")
    row = np.clip(row, t["first"][iso], np.maximum(t["last"][iso] - 1, t["first"][iso]))
    return np.where(t["n_lum"][iso] > 0, row, 0)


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
    """Every component's Monte Carlo stars with their properties, signal and weights (stars represented per draw). Each
    draw is a star born in the component at a random time of its history, with the metallicity its law gives it; its
    luminous red giant comes from the nearest MIST isochrone (``giants_on_isochrones``), and its weight is the number of
    such giants that much of the component holds: the mass formed per draw times the isochrone's n_lum."""
    t = mist()
    beta_c, n_med = transits_by_latitude()
    out = []
    for name, c in COMPONENTS.items():
        xyz = positions(c, N_MC, rng)
        dist, l, b = heliocentric(xyz)
        age = rng.uniform(*c["ages"], N_MC)
        radius = np.hypot(xyz[:, 0], xyz[:, 1])
        feh = metallicities(name, age, radius, rng)
        iso = nearest_isochrone(t, age, feh)
        row = giants_on_isochrones(t, iso, rng)
        weight = component_mass_formed(c) / N_MC * t["n_lum"][iso]
        log_l, mass, teff = t["log_l"][row], t["mass"][row], 10 ** t["log_teff"][row]
        m_g, colour = t["m_g"][row], t["bp"][row] - t["rp"][row]
        a_g = extinction_g(dist, b)
        g = m_g + 5 * np.log10(dist / 10.0) + a_g
        numax = NUMAX_SUN * mass * 10 ** (-log_l) * (teff / TEFF_SUN) ** 3.5                 # µHz
        dnu = large_separation(numax * PER_DAY_PER_MICROHERTZ) / PER_DAY_PER_MICROHERTZ      # the law in d⁻¹
        amp = AMP0 * numax**AMP_SLOPE * (teff / 5934.0) ** AMP_TEFF
        transits = np.interp(np.degrees(np.abs(ecliptic_latitude(l, b))), beta_c, n_med)
        out.append({"component": np.full(N_MC, name), "dist": dist, "l": l, "b": b, "log_l": log_l, "feh": feh,
                    "age": age, "teff": teff, "mass": mass, "logg": t["logg"][row], "phase": t["phase"][row],
                    "G": g, "m_g": m_g, "colour": colour, "colour_obs": colour + E_BPRP_OVER_A_V * a_g / A_G_OVER_A_V,
                    "a_g": a_g, "numax": numax, "dnu": dnu, "amp": amp, "transits": transits, "weight": weight,
                    "local": np.full(N_MC, c["rho_alive"] / alive_fraction(c) * t["n_lum"][iso].mean())})
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def wquantile(x, w, q):
    """Weighted quantiles of x (the draws carry unequal weights)."""
    order = np.argsort(x)
    c = np.cumsum(w[order])
    return np.interp(np.asarray(q) * c[-1], c, x[order])


# --- 6. detection, 7. T1's domain -------------------------------------------------------------------------------------
def detection(s: dict) -> dict:
    sigma = relative_error(per_transit_error(s["G"]))
    snr = s["amp"] / sigma * np.sqrt(s["transits"] / N_REF)
    reach = (s["numax"] < 1e6 / (2 * 86400.0)) & (s["numax"] > 3e6 / (BASELINE * 86400.0))
    in_t1 = ((s["log_l"] >= T1_BOX.log_l[0]) & (s["log_l"] <= T1_BOX.log_l[1]) & (s["teff"] >= T1_BOX.teff[0])
             & (s["teff"] <= T1_BOX.teff[1]) & (s["G"] >= T1_BOX.g[0]) & (s["G"] <= T1_BOX.g[1])
             & (s["transits"] >= T1_BOX.min_rows) & (s["amp"] <= T1_BOX.max_scale))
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
        axes[0].axvspan(*T1_BOX.g, color="0.85", zorder=-1)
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
        base = (s["log_l"] >= T1_BOX.log_l[0]) & (s["log_l"] <= T1_BOX.log_l[1]) & (s["amp"] <= T1_BOX.max_scale)
        for k, (key, label) in enumerate((("detected", "detected"), ("numax_ok", r"$\nu_{\max}$ measured"),
                                          ("dnu_ok", r"$\Delta\nu$ resolved"))):
            num, _ = np.histogram(s["G"][base & det[key]], G_BINS, weights=s["weight"][base & det[key]])
            den, _ = np.histogram(s["G"][base], G_BINS, weights=s["weight"][base])
            ax.plot(centres, np.where(den > 0, num / np.maximum(den, 1e-300), np.nan), lw=3, marker="o",
                    color=support.COLORS[k], label=label)
        ax.axvspan(*T1_BOX.g, color="0.9", zorder=-1)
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


PHASE_NAMES = {2.0: "red giant branch", 3.0: "core helium burning", 4.0: "early AGB", 5.0: "thermally pulsing AGB"}


def figure_isochrones():
    """What the model takes from MIST: isochrones in the HR diagram by phase, and along one of them, the number of stars
    per unit luminosity, which is the time spent there."""
    import matplotlib.pyplot as plt
    rows = {}
    for tag in ("p0.00", "m1.50"):
        d = np.loadtxt(next(MIST_RAW.glob(f"*_feh_{tag}_*.iso.cmd")), comments="#")
        rows[tag] = d
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
        ax = axes[0]
        for tag, ls, label in (("p0.00", "-", "[Fe/H] = 0"), ("m1.50", "--", "[Fe/H] = −1.5")):
            d = rows[tag]
            for k, log_age in enumerate((9.0, 9.5, 10.0)):
                iso = d[np.isclose(d[:, 1], log_age) & (d[:, 33] >= 0) & (d[:, 33] <= 5)]
                colour, m_g = iso[:, 31] - iso[:, 32], iso[:, 30]
                ax.plot(colour, m_g, ls=ls, lw=2, color=support.COLORS[k],
                        label=f"{10 ** (log_age - 9):.0f} Gyr" if tag == "p0.00" else None)
            ax.plot([], [], ls=ls, color="0.3", lw=2, label=label)
        ax.set(xlim=(0.3, 5.0), ylim=(6.0, -6.0), xlabel=r"$G_{BP}-G_{RP}$", ylabel=r"$M_G$",
               title="MIST isochrones")
        ax.legend(frameon=False, loc="lower right", fontsize=13)
        ax = axes[1]
        d = rows["p0.00"]
        iso = d[np.isclose(d[:, 1], 10.0)]
        m, log_l, ph = iso[:, 2], iso[:, 6], iso[:, 33]
        dn = imf(m) * np.gradient(m)                                   # stars per M☉ formed at each point
        edges = np.arange(1.0, 4.01, 0.1)
        for p_, name in PHASE_NAMES.items():
            sel = ph == p_
            h, _ = np.histogram(log_l[sel], edges, weights=dn[sel])
            ax.step(0.5 * (edges[1:] + edges[:-1]), h / 0.1, where="mid", lw=3, label=name)
        ax.axvline(LOG_L_MIN, color="0.4", ls="--", lw=1.5)
        ax.set(yscale="log", xlabel=r"$\log L/L_\odot$", ylabel=r"giants per dex, per $M_\odot$ formed",
               title="10 Gyr, [Fe/H] = 0", ylim=(1e-8, 1e-2))
        ax.legend(frameon=False, loc="upper right", fontsize=13)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ae05_isochrones.pdf")
        plt.close(fig)


def sci(x):
    return support.sci(x, 1) if x >= 1e4 else f"{x:,.0f}".replace(",", "\\,")


def numbers(s, det, m) -> dict:
    w = s["weight"]
    g_window = (s["G"] >= T1_BOX.g[0]) & (s["G"] <= T1_BOX.g[1])
    t1 = det["t1"]
    n_t1 = float(w[t1].sum())
    num = {"fcGalaxy": sci(float(w.sum()))}
    for name, word in (("thin", "Thin"), ("thick", "Thick"), ("halo", "Halo")):
        formed = component_mass_formed(COMPONENTS[name])
        num[f"fcFormed{word}"] = support.sci(formed, 1)
        num[f"fcPerMass{word}"] = support.sci(float(w[s["component"] == name].sum()) / formed, 1)
    for name, word in (("thin", "Thin"), ("thick", "Thick"), ("halo", "Halo")):
        c = COMPONENTS[name]
        num[f"fcRho{word}"] = support.sci(float(s["local"][s["component"] == name][0]), 1)
        num[f"fcAlive{word}"] = f"{alive_fraction(c):.2f}"
        sel = t1 & det["numax_ok"] & (s["component"] == name)
        if sel.any():
            q = wquantile(s["mass"][sel], w[sel], [0.16, 0.5, 0.84])
            num[f"fcMass{word}"] = f"{q[1]:.2f}"
            num[f"fcMassLo{word}"], num[f"fcMassHi{word}"] = f"{q[0]:.2f}", f"{q[2]:.2f}"
    num.update({"fcWindow": sci(float(w[g_window].sum())), "fcTOne": sci(n_t1),
           "fcDetected": sci(float(w[t1 & det["detected"]].sum())),
           "fcNumax": sci(float(w[t1 & det["numax_ok"]].sum())), "fcDnu": sci(float(w[t1 & det["dnu_ok"]].sum())),
           "fcBeyondKepler": f"{100 * w[t1 & det['numax_ok'] & (s['numax'] < KEPLER_NUMAX)].sum() / max(w[t1 & det['numax_ok']].sum(), 1e-300):.0f}",
           "fcBeyondKeplerTenth": f"{100 * w[t1 & det['numax_ok'] & (s['numax'] < 0.1 * KEPLER_NUMAX)].sum() / max(w[t1 & det['numax_ok']].sum(), 1e-300):.0f}",
           "fcNumaxMin": f"{wquantile(s['numax'][t1 & det['numax_ok']], w[t1 & det['numax_ok']], 0.01):.2f}",
           "fcDistMedian": f"{wquantile(s['dist'][t1], w[t1], 0.5) / 1000:.1f}",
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
    near_solar = np.abs(s["feh"]) < 0.15                                 # where the giants sit in M_G (MIST, near solar)
    for word, sel in (("Low", near_solar & (np.abs(s["log_l"] - 2.5) < 0.05)),
                      ("Tip", near_solar & (s["phase"] == 2) & (s["log_l"] > 3.3))):
        num[f"fcMg{word}"] = f"{wquantile(s['m_g'][sel], w[sel], 0.5):.1f}"
        num[f"fcTeff{word}"] = f"{wquantile(s['teff'][sel], w[sel], 0.5):.0f}"
    luminous = g_window & (s["log_l"] >= T1_BOX.log_l[0]) & (s["log_l"] <= T1_BOX.log_l[1])
    num["fcCoolShare"] = f"{100 * w[luminous & (s['teff'] < T1_BOX.teff[0])].sum() / w[luminous].sum():.0f}"
    num.update(metallicity_bins(s, det))
    num.update(mass_structure(s, det["t1"] & det["numax_ok"]))
    reach = (s["numax"] < 1e6 / (2 * 86400.0)) & (s["numax"] > 3e6 / (BASELINE * 86400.0))
    for word, thr in (("Lower", 0.7), ("Higher", 1.5)):                 # how much the ν_max count rests on its threshold
        num[f"fcNumaxThreshold{word}"] = sci(float(w[t1 & reach & (det["snr"] >= thr)].sum()))
    num["fcTrainGpu"] = sci(costs(1, 0, m)["train_gpu"])
    num["fcTrainCpu"] = sci(costs(1, 0, m)["train_gpu"] * m["training_cpus"])
    return num


def mass_structure(s, sel) -> dict:
    """How the giants' mass depends on luminosity, temperature and metallicity in the model (MIST): the weighted least
    squares log M = c + a_L (log L − 3) + a_T log(T_eff/T_eff,☉) + a_Fe [Fe/H], and its residual scatter. A population
    fit that leaves mass independent of these would put these slopes into the relations' exponents (A31)."""
    w = s["weight"][sel]
    x = np.column_stack([np.ones(sel.sum()), s["log_l"][sel] - 3, np.log10(s["teff"][sel] / 5772.0), s["feh"][sel]])
    y = np.log10(s["mass"][sel])
    root = np.sqrt(w / w.sum())
    coef, *_ = np.linalg.lstsq(x * root[:, None], y * root, rcond=None)
    resid = np.sqrt(np.sum(w * (y - x @ coef) ** 2) / w.sum())
    return {"fcMassOnL": f"{coef[1]:.2f}", "fcMassOnT": f"{coef[2]:.1f}", "fcMassOnFeh": f"{coef[3]:.2f}",
            "fcMassResidual": f"{resid:.3f}"}


FEH_BINS = ((-np.inf, -1.5, "BelowOneHalf"), (-1.5, -1.0, "OneHalfToOne"), (-1.0, -0.5, "OneToHalf"),
            (-0.5, 0.0, "HalfToZero"), (0.0, np.inf, "AboveZero"))


def metallicity_bins(s, det) -> dict:
    """The selection's stars, and those with ν_max measured, per bin of [Fe/H], by component and in all."""
    w, out = s["weight"], {}
    for lo, hi, word in FEH_BINS:
        inbin = (s["feh"] >= lo) & (s["feh"] < hi)
        out[f"fcFehSel{word}"] = sci(float(w[det["t1"] & inbin].sum()))
        out[f"fcFehNumax{word}"] = sci(float(w[det["t1"] & det["numax_ok"] & inbin].sum()))
        for name, cw in (("thin", "Thin"), ("thick", "Thick"), ("halo", "Halo")):
            sel = det["t1"] & det["numax_ok"] & inbin & (s["component"] == name)
            out[f"fcFehNumax{word}{cw}"] = sci(float(w[sel].sum()))
    return out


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
    figure_isochrones()
    num = numbers(s, det, m)
    support.replace_numbers("fc", num)
    for k, v in num.items():
        print(f"{k:26s} {v}")


if __name__ == "__main__":
    main()
