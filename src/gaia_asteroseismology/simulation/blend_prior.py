"""A physical prior for the blends: each star's chance of a companion inside Gaia's window and its flux ratio (T1.19 (f)).

**Why.** A companion at separation ρ and position angle θ enters the giant's window by a fraction that depends on the
scan angle, which the likelihood's blend columns absorb (model book B3, ``systematics.ScanAngleSignal``). How bright the
companion is cannot be drawn alike for every star: for a giant at log L = 2.5–3.7 a bound companion is a lighter star
still on the main sequence, which carries a small fraction of the light, smaller the more luminous the giant; an
unrelated star along the line of sight depends on the giant's magnitude and the crowding of its field instead. This
module gives, per star, the probability of a blend and the distribution of its flux ratio q in G, from those two
populations; the simulator draws from it and the likelihood marginalizes over it (``scale_mixture``).

**The giant's G luminosity and distance.** With L in L☉, T_eff in K and the bolometric correction of Andrae et al.
(2018, Gaia DR2's FLAME, ``bc_g``), M_G = M_bol,☉ − 2.5 log L − BC_G(T_eff), and the distance d = 10^{(G − M_G + 5)/5} pc
(extinction ignored: d is overestimated where it is not small, ρ underestimated).

**Bound companions.** A fraction ``binary_fraction`` of giants has a companion at semi-major axis a, log₁₀(a/AU) normal
(``log_a_mean``, ``log_a_sigma``; Raghavan et al. 2010 for solar-type primaries), seen at ρ = a/d arcsec. The mass ratio
q_m = M_c/M_g is uniform on [``q_m_min``, 1]. The giant evolved first, so the companion is on the main sequence unless its
mass is within a few percent of the giant's (lifetimes ∝ M^{−2.5}: below q_twin = 1.1^{−0.4} ≈ 0.963 it has not left the
main sequence while the giant is on the giant branch). On the main sequence, L_c = M_c⁴ (M_c ≥ 0.43 M☉; 0.23 M_c^{2.3}
below) and T_c = 5772 M_c^{0.6} K; above q_twin, log L_c is uniform between its main-sequence value and the giant's. Then

    q = (L_c / L) · 10^{0.4 (BC_G(T_c) − BC_G(T_eff))}.

**Chance alignments.** Sources brighter than G + Δ lie at a surface density Σ(<G + Δ; b) per arcsec², a provisional star
count model in galactic latitude b,

    log₁₀ N(<G; b) [deg⁻²] = log₁₀ [N_pole + (N_plane − N_pole) e^{−|sin b| / h}] + s (G − 21),

whose sky average at G < 21 is ~4 × 10⁴ deg⁻² (Gaia DR3's 1.8 × 10⁹ sources); the bulge and the spiral arms are not in
it. A neighbour of flux ratio q has ΔG = −2.5 log₁₀ q, so the number within ρ ∈ [ρ_min, ρ_max] above q is
λ(>q) = Σ(<G − 2.5 log₁₀ q) π(ρ_max² − ρ_min²), a power law in q: p(q) ∝ q^{−2.5 s − 1}, ρ uniform in area.

**What enters.** Only companions within [``rho_min``, ``rho_max``] modulate the flux with ψ (closer ones sit inside the
window at every scan angle: a constant dilution; farther ones never enter it), and only flux ratios above ``q_min``
matter (their harmonics, ~0.1 q, are below 10⁻⁴). A star may have both kinds; the brighter one is drawn.

**The likelihood's mixture.** Given (q, ρ) and θ uniform, the blend columns' coefficients have variance
τ² = q² ⟨a_k(ρ)²⟩ / 2, a_k the window's harmonic amplitudes per unit flux (``ScanAngleSignal.from_pair``). Over the
prior this is a scale mixture: no blend with weight 1 − P, and ``n_nodes`` nodes τ_m at quantiles of q given a blend,
the second moment of τ in bins of log₁₀ τ (edges ``TAU_EDGES``), each weighted by its probability; τ below the first
edge counts as no blend (``scale_mixture``). Bins, not quantiles: the tail (near-twin companions, crowded fields) is
where the false peaks come from, and it keeps a node of its own. The draws are vectorized, ``MIXTURE_DRAWS`` of them
(a node of weight 10⁻⁴ to ±7 %), the brightest of k neighbours drawn at once as the neighbours' quantile at U^{1/k}; the
likelihood does not know the giant's mass, so it is drawn from ``MASS_PRIOR``, log-normal (provisional, register row F5).

**The instrumental floor** (``ScanFloor``; T1.22, study 109). The quiet stars (48 580 dwarfs and subgiants on DR4)
want scan-angle harmonics far more often than companions explain, at the same rate in sparse and dense sky: a part of
the ψ signal is the instrument's. Its scale mixture, fitted by EM on their evidences at the best common jitter (1.1 ppt),
is τ = 0, 0.3, 1, 3, 10 ppt with weights 0.703, 0.229, 0.061, 0.005, 0.002 (the 30 ppt node's 0.001 merged into 10,
rounded to sum to 1).
The training stream (``calibrated_v3``) draws it for every star, independently of its companion: each star's τ from
the mixture, then ``systematics.ScanAngleHarmonics`` (cos and sin 2kψ per field of view, the likelihood's blend
columns' form).

Symbols
-------
=====================  ==========  ===============================================================================
code                   math        meaning
=====================  ==========  ===============================================================================
``log_l``              log L       the giant's luminosity [log₁₀ L☉]
``teff``               T_eff       the giant's effective temperature [K]
``mass``               M_g         the giant's mass [M☉]
``g_mag``              G           the giant's mean G magnitude
``b``                  b           galactic latitude [deg]
``q``                  q           the companion's flux ratio in G
``rho``                ρ           its separation [arcsec]
``binary_fraction``    f_b         giants with a bound companion (any separation)
``q_m``                q_m         mass ratio M_c / M_g
``slope``              s           d log₁₀ N(<G) / dG of the star counts
``q_min``              q_min       flux ratios below this are no blend
``tau``                τ_m         the blend columns' prior scale at node m
``MASS_PRIOR``         —           the giant's mass where it is not known: median [M☉] and scatter [dex]
=====================  ==========  ===============================================================================

Reference: the model and the code (notes/model), Chapter B3, "Blends"; PLAN T1.19 (f). Andrae et al. 2018, A&A 616, A8
(BC_G, their Table 8); Raghavan et al. 2010, ApJS 190, 1 (separations, mass ratios).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .systematics import G_PSF_SIGMA, G_WINDOW_HALF, window_fraction

M_BOL_SUN = 4.74
TEFF_SUN = 5772.0
BC_HOT = (6.000e-02, 6.731e-05, -6.647e-08, 2.859e-11, -7.197e-15)      # Andrae+2018, 4000–8000 K
BC_COOL = (1.749e00, 1.977e-03, 3.737e-07, -8.966e-11, -4.183e-14)       # Andrae+2018, 3300–4000 K
GALACTIC_POLE_RADEC = (192.85948, 27.12825)                               # ICRS [deg]
N_HARMONICS = 3
TAU_EDGES = (1e-4, 1e-3, 1e-2)                                            # bins of the likelihood's mixture
N_NODES = len(TAU_EDGES) + 1                                              # no blend, then one node a bin
MIXTURE_DRAWS = 200_000                                                   # resolves a node of weight 10⁻⁴ to ±7 %
MASS_PRIOR = (1.2, 0.15)                                                  # the giant's mass: median [M☉], dex (provisional)


def bc_g(teff) -> np.ndarray:
    """Gaia G's bolometric correction [mag] (Andrae et al. 2018), T_eff clipped to their 3300–8000 K."""
    t = np.clip(np.asarray(teff, float), 3300.0, 8000.0)
    x = t - TEFF_SUN
    hot = sum(a * x**i for i, a in enumerate(BC_HOT))
    cool = sum(a * x**i for i, a in enumerate(BC_COOL))
    return np.where(t >= 4000.0, hot, cool)


def galactic_latitude(ra_deg, dec_deg) -> np.ndarray:
    """b [deg] of ICRS positions."""
    ra, dec = np.deg2rad(np.asarray(ra_deg, float)), np.deg2rad(np.asarray(dec_deg, float))
    rp, dp = np.deg2rad(GALACTIC_POLE_RADEC[0]), np.deg2rad(GALACTIC_POLE_RADEC[1])
    s = np.sin(dec) * np.sin(dp) + np.cos(dec) * np.cos(dp) * np.cos(ra - rp)
    return np.rad2deg(np.arcsin(np.clip(s, -1.0, 1.0)))


def _ms_luminosity(m) -> np.ndarray:
    m = np.asarray(m, float)
    return np.where(m >= 0.43, m**4, 0.23 * m**2.3)


def harmonic_power(rho, n_harmonics: int = N_HARMONICS) -> np.ndarray:
    """⟨a_k(ρ)²⟩ over k = 1…K: the mean square harmonic amplitude per unit flux ratio of a companion at ρ (the
    window mechanism of ``ScanAngleSignal.from_pair``)."""
    rho = np.atleast_1d(np.asarray(rho, float))
    a = np.linspace(0.0, np.pi, 360, endpoint=False)
    k = np.arange(1, n_harmonics + 1)
    out = np.empty(rho.size)
    for i, r in enumerate(rho):
        frac = window_fraction(a, r, G_WINDOW_HALF, G_PSF_SIGMA)
        ak = 2.0 * np.mean(frac[None, :] * np.cos(2 * k[:, None] * a[None, :]), axis=1)
        out[i] = np.mean(ak**2)
    return out


@dataclass(frozen=True)
class BlendPrior:
    """Each star's blend prior (module docstring); all parameters provisional, to be calibrated (PLAN T1.19 (f))."""

    binary_fraction: float = 0.45
    log_a_mean: float = 1.70          # log₁₀ AU (50 AU)
    log_a_sigma: float = 1.52
    q_m_min: float = 0.1
    q_twin: float = 1.1 ** -0.4
    n_pole: float = 2.5e3             # sources per deg² at G < 21, galactic pole
    n_plane: float = 4.0e5            # … in the plane
    scale_height: float = 0.1         # in |sin b|
    slope: float = 0.35               # d log₁₀ N(<G) / dG
    rho_min: float = 0.25             # arcsec: closer companions sit in the window at every scan angle (dilution)
    rho_max: float = 1.2              # arcsec: farther ones never enter it (``harmonic_power`` < 10⁻⁴ outside)
    q_min: float = 1e-3

    # ---------------------------------------------------------------- the giant
    def distance(self, log_l, teff, g_mag) -> np.ndarray:
        """d [pc] from L, T_eff and G (no extinction)."""
        m_g = M_BOL_SUN - 2.5 * np.asarray(log_l, float) - bc_g(teff)
        return 10 ** ((np.asarray(g_mag, float) - m_g + 5.0) / 5.0)

    # ---------------------------------------------------------------- bound companions
    def bound_probability(self, log_l, teff, g_mag) -> np.ndarray:
        """P(a bound companion at ρ_min ≤ a/d ≤ ρ_max)."""
        from scipy.stats import norm
        log_d = np.log10(self.distance(log_l, teff, g_mag))
        lo, hi = np.log10(self.rho_min) + log_d, np.log10(self.rho_max) + log_d       # log₁₀ a [AU]
        return self.binary_fraction * (norm.cdf(hi, self.log_a_mean, self.log_a_sigma)
                                       - norm.cdf(lo, self.log_a_mean, self.log_a_sigma))

    def bound_flux_ratio(self, log_l, teff, mass, rng, size=None) -> np.ndarray:
        """q of bound companions drawn for a giant (module docstring)."""
        q_m = rng.uniform(self.q_m_min, 1.0, size)
        m_c = q_m * mass
        log_lc = np.log10(_ms_luminosity(m_c))
        twin = q_m > self.q_twin
        if np.any(twin):                              # evolved: between its main-sequence value and the giant's
            u = rng.uniform(0.0, 1.0, np.shape(q_m))
            log_lc = np.where(twin, log_lc + u * (log_l - log_lc), log_lc)
        t_c = np.where(twin, teff, TEFF_SUN * m_c ** 0.6)
        return 10 ** (log_lc - log_l) * 10 ** (0.4 * (bc_g(t_c) - bc_g(teff)))

    def bound_separation(self, log_l, teff, g_mag, rng, size=None) -> np.ndarray:
        """ρ [arcsec] of bound companions drawn within [ρ_min, ρ_max] (the log-normal truncated)."""
        from scipy.stats import norm
        log_d = np.log10(self.distance(log_l, teff, g_mag))
        lo = norm.cdf(np.log10(self.rho_min) + log_d, self.log_a_mean, self.log_a_sigma)
        hi = norm.cdf(np.log10(self.rho_max) + log_d, self.log_a_mean, self.log_a_sigma)
        u = rng.uniform(lo, hi, size)
        return 10 ** (norm.ppf(u, self.log_a_mean, self.log_a_sigma) - log_d)

    # ---------------------------------------------------------------- chance alignments
    def source_density(self, g_limit, b) -> np.ndarray:
        """Σ(<G; b): sources brighter than ``g_limit`` per arcsec² (the provisional star counts)."""
        n21 = self.n_pole + (self.n_plane - self.n_pole) * np.exp(-np.abs(np.sin(np.deg2rad(b))) / self.scale_height)
        return n21 * 10 ** (self.slope * (np.asarray(g_limit, float) - 21.0)) / 3600.0**2

    def chance_rate(self, g_mag, b) -> np.ndarray:
        """λ: the expected number of neighbours with q ≥ q_min within [ρ_min, ρ_max]."""
        area = np.pi * (self.rho_max**2 - self.rho_min**2)
        return self.source_density(np.asarray(g_mag, float) - 2.5 * np.log10(self.q_min), b) * area

    def chance_flux_ratio(self, rng, size=None) -> np.ndarray:
        """q of a neighbour: p(q) ∝ q^{−2.5 s − 1} on [q_min, 1]."""
        alpha = 2.5 * self.slope
        u = rng.uniform(0.0, 1.0, size)
        return self.q_min * (1.0 - u * (1.0 - self.q_min**alpha)) ** (-1.0 / alpha)

    def chance_separation(self, rng, size=None) -> np.ndarray:
        """ρ uniform in area on [ρ_min, ρ_max]."""
        return np.sqrt(rng.uniform(self.rho_min**2, self.rho_max**2, size))

    # ---------------------------------------------------------------- one star
    def blend_probability(self, log_l, teff, g_mag, b) -> np.ndarray:
        """P(a blend with q ≥ q_min): a bound companion bright enough, or at least one neighbour."""
        p_b = self.bound_probability(log_l, teff, g_mag) * self._bound_bright_share(log_l, teff)
        return 1.0 - (1.0 - p_b) * np.exp(-self.chance_rate(g_mag, b))

    def _bound_bright_share(self, log_l, teff, mass: float = 1.3, n: int = 4000) -> np.ndarray:
        """The share of bound companions with q ≥ q_min (a fixed draw, so that it is deterministic)."""
        rng = np.random.default_rng(12345)
        log_l, teff = np.broadcast_arrays(np.asarray(log_l, float), np.asarray(teff, float))
        out = np.empty(log_l.shape)
        for idx in np.ndindex(log_l.shape):
            out[idx] = np.mean(self.bound_flux_ratio(log_l[idx], teff[idx], mass, rng, n) >= self.q_min)
        return out

    def draw(self, log_l, teff, mass, g_mag, b, rng) -> tuple[float, float] | None:
        """One star's blend (q, ρ), or None: the brighter of a bound companion and the neighbours, if q ≥ q_min."""
        best = None
        if rng.random() < self.bound_probability(log_l, teff, g_mag):
            q = float(self.bound_flux_ratio(log_l, teff, mass, rng))
            if q >= self.q_min:
                best = (q, float(self.bound_separation(log_l, teff, g_mag, rng)))
        for _ in range(rng.poisson(self.chance_rate(g_mag, b))):
            q = float(self.chance_flux_ratio(rng))
            if best is None or q > best[0]:
                best = (q, float(self.chance_separation(rng)))
        return best

    # ---------------------------------------------------------------- the likelihood's mixture
    def tau_draws(self, log_l, teff, mass, g_mag, b, n_draws: int = MIXTURE_DRAWS, seed: int = 0) -> np.ndarray:
        """τ of ``n_draws`` draws of the star's prior (0 for no blend), from a fixed random stream, vectorized: the
        bound companion (if any, and bright enough) and the brightest of the Poisson number of neighbours, whose flux
        ratio is the neighbours' quantile at U^{1/k}; the brighter of the two. ``mass`` None: the giant's mass drawn
        from ``MASS_PRIOR`` (log-normal), since the stage does not know it."""
        rng = np.random.default_rng(seed)
        n = int(n_draws)
        m = (10 ** rng.normal(np.log10(MASS_PRIOR[0]), MASS_PRIOR[1], n)) if mass is None else np.full(n, float(mass))
        q = np.zeros(n)
        rho = np.zeros(n)
        bound = rng.random(n) < float(self.bound_probability(log_l, teff, g_mag))
        if bound.any():
            qb = self.bound_flux_ratio(float(log_l), float(teff), m[bound], rng, int(bound.sum()))
            rb = self.bound_separation(log_l, teff, g_mag, rng, int(bound.sum()))
            keep = qb >= self.q_min
            idx = np.flatnonzero(bound)[keep]
            q[idx], rho[idx] = qb[keep], rb[keep]
        k = rng.poisson(float(self.chance_rate(g_mag, b)), n)
        some = k > 0
        if some.any():
            alpha = 2.5 * self.slope
            u = rng.uniform(0.0, 1.0, int(some.sum())) ** (1.0 / k[some])          # the brightest of k neighbours
            qc = self.q_min * (1.0 - u * (1.0 - self.q_min**alpha)) ** (-1.0 / alpha)
            rc = self.chance_separation(rng, int(some.sum()))
            idx = np.flatnonzero(some)
            brighter = qc > q[idx]
            q[idx[brighter]], rho[idx[brighter]] = qc[brighter], rc[brighter]
        return np.where(q > 0, q * np.sqrt(np.interp(rho, *_POWER_TABLE) / 2.0), 0.0)

    def scale_mixture(self, log_l, teff, mass, g_mag, b, edges=None, n_draws: int = MIXTURE_DRAWS,
                      seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """(weights, τ): the blend columns' prior as a scale mixture (module docstring); node 0 is no blend (τ = 0),
        then one node a bin of log₁₀ τ holding draws, at its rms τ."""
        edges = np.asarray(TAU_EDGES if edges is None else edges, float)
        tau = self.tau_draws(log_l, teff, mass, g_mag, b, n_draws, seed)
        weights, nodes = [np.mean(tau < edges[0])], [0.0]
        for lo, hi in zip(edges, np.append(edges[1:], np.inf), strict=True):
            sel = (tau >= lo) & (tau < hi)
            if sel.any():
                weights.append(np.mean(sel))
                nodes.append(float(np.sqrt(np.mean(tau[sel] ** 2))))
        return np.array(weights), np.array(nodes)


FLOOR_TAUS = (0.0, 3e-4, 1e-3, 3e-3, 1e-2)                                # study 109's grid [relative flux]
FLOOR_WEIGHTS = (0.703, 0.229, 0.061, 0.005, 0.002)     # its EM weights, all quiet stars (rounded to sum to 1)


@dataclass(frozen=True)
class ScanFloor:
    """The instrumental scan-angle floor (module docstring): a scale mixture of the harmonics' τ."""

    taus: tuple = FLOOR_TAUS
    weights: tuple = FLOOR_WEIGHTS
    n_harmonics: int = N_HARMONICS

    def __post_init__(self):
        if len(self.taus) != len(self.weights) or abs(sum(self.weights) - 1.0) > 1e-6 or min(self.weights) < 0:
            raise ValueError("one weight per τ, non-negative, summing to 1")

    def draw(self, rng):
        """One star's harmonics (``systematics.ScanAngleHarmonics``), or None when its τ is 0."""
        from .systematics import ScanAngleHarmonics
        tau = float(self.taus[rng.choice(len(self.taus), p=np.asarray(self.weights, float))])
        return ScanAngleHarmonics.draw(rng, tau, self.n_harmonics) if tau > 0 else None


_RHO_GRID = np.linspace(0.02, 2.0, 100)
_POWER_TABLE = (_RHO_GRID, harmonic_power(_RHO_GRID))
