"""The analytic Gaia Nominal Scanning Law (NSL) and the field-of-view transits it produces.

Gaia spins every 6 h about an axis ẑ(t) kept at the solar aspect angle ξ = 45° from the Sun, and
the axis precesses about the Sun direction ŝ(t) with angle ν(t). In ecliptic coordinates, with
λ_☉(t) the Sun's longitude (Lindegren et al. 2012; de Bruijne et al.),

    ẑ = cos ξ · ŝ + sin ξ (cos ν · ê_λ + sin ν · ê_pole),
    dν/dt = λ̇_☉ (√(S² − cos² ξ) + cos ξ cos ν) / sin ξ,          S = 4.22 (5.8 loops / yr),
    dΩ/dt = ω_spin − cos ξ · ν̇ − sin ξ sin ν · λ̇_☉,               ω_spin = 2π / 6 h.

Before the NSL, the 28-day Ecliptic Pole Scanning Law (EPSL) holds ν = 0. A source at û crosses
the scan great circle when |û·ẑ| < sin(0.35°) (half the across-scan field), and is seen by the
preceding (fov = 1) or following (fov = 2) field of view when its along-scan phase reaches
±Γ/2, with basic angle Γ = 106.5°. Crossing times are found on a 10-minute grid and refined
by linear interpolation.

The NSL reproduces the *statistics* of the Gaia sampling (transit counts vs ecliptic latitude,
the 63-day precession and its aliases), not the exact phases of the real mission. Barycentric
light-time corrections (≤ 8.3 min) are ignored.

Symbols
-------
=====================  ==========  ============================================================
code                   math        meaning
=====================  ==========  ============================================================
``xi_deg``             ξ           solar aspect angle [deg]
``S``                  S           precession constant
``nu``                 ν           precession angle [rad]
``Omega``              Ω           spin phase [rad]
``lam``                λ_☉         ecliptic longitude of the Sun [rad]
``z``, ``a``, ``b``    ẑ, â, b̂     spin axis and two axes of the scan plane
``basic_angle_deg``    Γ           angle between the two fields of view [deg]
``fov``                —           1 = preceding, 2 = following field of view
``u_ecl``              û           ecliptic unit vector of the source
``psi``                ψ           scan position angle at the source [rad], east of north
=====================  ==========  ============================================================

Reference: LaTeX math reference, section "Simulation: Gaia sampling" (to be written in M6).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp

from ..conventions import TIME_REFERENCE_JD
from .data_gaps import T_DR4_END, T_EPSL_START, T_NSL_START


def sun_longitude(t):
    """Apparent ecliptic longitude of the Sun [rad], low-precision (~0.01 deg)."""
    d = t + TIME_REFERENCE_JD - 2451545.0
    L = np.deg2rad(280.460 + 0.9856474 * d)
    g = np.deg2rad(357.528 + 0.9856003 * d)
    return L + np.deg2rad(1.915) * np.sin(g) + np.deg2rad(0.020) * np.sin(2 * g)


@dataclass
class NominalScanningLaw:
    """The analytic NSL over the DR4 time range; see the module docstring."""

    xi_deg: float = 45.0            # solar aspect angle
    S: float = 4.22                 # precession constant (~5.8 loops / yr)
    spin_period_h: float = 6.0      # 60 arcsec / s
    basic_angle_deg: float = 106.5
    ac_halfwidth_deg: float = 0.35  # half across-scan extent of the astrometric field
    nu0_deg: float = 0.0
    omega0_deg: float = 0.0
    t_start: float = T_EPSL_START
    t_nsl: float = T_NSL_START
    t_end: float = T_DR4_END
    dt_min: float = 10.0            # grid step for spin-axis/phase tables

    def __post_init__(self):
        xi = np.deg2rad(self.xi_deg)
        dt = self.dt_min / 1440.0
        t = np.arange(self.t_start, self.t_end + dt, dt)
        lam = sun_longitude(t)
        lam_dot = np.gradient(lam, t)

        # EPSL: precession frozen at nu = 0, scan circles through the ecliptic poles
        def nudot(tt, nu):
            ld = np.interp(tt, t, lam_dot)
            return ld * (np.sqrt(self.S**2 - np.cos(xi)**2) + np.cos(xi) * np.cos(nu)) / np.sin(xi)

        nu = np.zeros_like(t)
        m = t >= self.t_nsl
        sol = solve_ivp(nudot, (t[m][0], t[-1]), [np.deg2rad(self.nu0_deg)],
                        t_eval=t[m], rtol=1e-10, atol=1e-12, max_step=0.5)
        nu[m] = sol.y[0]
        nu_dot = np.gradient(nu, t)

        omega_rate = 2 * np.pi / (self.spin_period_h / 24.0)
        Odot = omega_rate - np.cos(xi) * nu_dot - np.sin(xi) * np.sin(nu) * lam_dot
        Omega = np.deg2rad(self.omega0_deg) + cumulative_trapezoid(Odot, t, initial=0.0)

        s = np.stack([np.cos(lam), np.sin(lam), np.zeros_like(lam)], -1)
        e_lam = np.stack([-np.sin(lam), np.cos(lam), np.zeros_like(lam)], -1)
        e_pole = np.broadcast_to([0.0, 0.0, 1.0], s.shape)
        z = (np.cos(xi) * s + np.sin(xi) * (np.cos(nu)[:, None] * e_lam
                                             + np.sin(nu)[:, None] * e_pole))
        # Reference axis in the scan plane: projection of the Sun direction
        a = s - np.sum(s * z, -1, keepdims=True) * z
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        b = np.cross(z, a)

        self.t, self.z, self.a, self.b, self.Omega = t, z, a, b, Omega
        self.lam, self.nu = lam, nu

    def transits(self, u_ecl, gaps=None, transit_loss=0.0, rng=None):
        """FoV transit times for one source (ecliptic unit vector).

        Returns (times, fov) with fov in {1, 2}, sorted by time.
        gaps: (k, 2) array of [start, end] intervals to remove.
        transit_loss: independent probability of losing a transit (dead time, flags...).
        """
        u = np.asarray(u_ecl, float)
        w = np.sin(np.deg2rad(self.ac_halfwidth_deg))
        margin = np.sin(np.deg2rad(0.2))   # spin axis moves < 0.1 deg per step
        uz = self.z @ u
        idx = np.flatnonzero(np.abs(uz) < w + margin)
        if idx.size < 2:
            return np.empty(0), np.empty(0, int)
        psi = np.arctan2(self.b[idx] @ u, self.a[idx] @ u) - self.Omega[idx]
        consec = np.flatnonzero(np.diff(idx) == 1)
        i0, i1 = consec, consec + 1
        dpsi = np.angle(np.exp(1j * (psi[i1] - psi[i0])))
        dt = self.t[idx[i1]] - self.t[idx[i0]]

        out_t, out_f = [], []
        half = np.deg2rad(self.basic_angle_deg) / 2
        for fov, phi_k in ((1, +half), (2, -half)):
            g0 = np.angle(np.exp(1j * (psi[i0] - phi_k)))
            g1 = g0 + dpsi
            hit = (np.sign(g0) != np.sign(g1)) & (np.abs(g0) < np.pi / 2)
            frac = g0[hit] / (g0[hit] - g1[hit])
            tc = self.t[idx[i0[hit]]] + frac * dt[hit]
            uzc = uz[idx[i0[hit]]] + frac * (uz[idx[i1[hit]]] - uz[idx[i0[hit]]])
            keep = np.abs(uzc) < w
            out_t.append(tc[keep])
            out_f.append(np.full(keep.sum(), fov))
        tt = np.concatenate(out_t)
        ff = np.concatenate(out_f)
        o = np.argsort(tt)
        tt, ff = tt[o], ff[o]

        if gaps is not None and len(gaps):
            bad = np.zeros(tt.size, bool)
            for g0_, g1_ in gaps:
                bad |= (tt > g0_) & (tt < g1_)
            tt, ff = tt[~bad], ff[~bad]
        if transit_loss > 0:
            rng = np.random.default_rng(rng)
            keep = rng.random(tt.size) > transit_loss
            tt, ff = tt[keep], ff[keep]
        return tt, ff


def scan_angle(scanning_law, u_ecl, t):
    """Position angle of the scan direction at the source [rad], east of ecliptic north.

    Only psi mod pi matters for symmetric systematics (they enter through 2 psi).
    """
    u = np.asarray(u_ecl, float)
    z = np.stack([np.interp(t, scanning_law.t, scanning_law.z[:, k]) for k in range(3)], -1)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    d = np.cross(z, u)
    pole = np.array([0.0, 0.0, 1.0])
    east = np.cross(pole, u)
    if np.linalg.norm(east) < 1e-9:           # at the pole: any reference works
        east = np.array([0.0, 1.0, 0.0])
    east /= np.linalg.norm(east)
    north = np.cross(u, east)
    return np.arctan2(d @ east, d @ north)


