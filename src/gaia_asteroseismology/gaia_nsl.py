"""
Gaia scanning law -> per-source field-of-view (FoV) transit times for DR4.

Two back-ends:
  * NominalScanningLaw: analytic Nominal Scanning Law (NSL; Lindegren et al. 2012,
    de Bruijne et al.) integrated from the heliotropic angles (xi, nu, Omega),
    preceded by the 28-day Ecliptic Pole Scanning Law (EPSL). Self-contained.
  * commanded_law_times(): the ESA commanded scan law via gaiaunlimited
    ("full_operational_mission"), if its data file has been downloaded.

The NSL reproduces the *statistics* of Gaia sampling (6 h spin, 106.5 deg basic
angle, 63 d precession, yearly Sun motion -> transit counts vs ecliptic latitude,
alias structure). It does not reproduce the exact phases of the real mission, so
per-position epoch lists differ from GOST in detail but not in character.

Times are TCB days since 2010-01-01T00:00 (JD 2455197.5), the Gaia convention.
Barycentric light-time corrections (<= 8.3 min) are ignored.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid

from .conventions import TIME_REFERENCE_JD as JD_REF  # 2010-01-01 TCB


def obmt2tcb(obmt_rev):
    """OBMT [rev] -> TCB days since 2010.0 (same relation as gaiaunlimited)."""
    return (np.asarray(obmt_rev) - 1717.6256) / 4.0 - (JD_REF - 2457023.5 - 0.25)


# Data-release time ranges (TCB days since 2010)
T_EPSL_START = obmt2tcb(1078.3795)   # 2014-07-25, start of EPSL (in DR3/DR4)
T_NSL_START = obmt2tcb(1192.13)      # 2014-08-22, start of nominal scanning law
T_DR3_END = obmt2tcb(5230.09)        # 2017-05-28
T_DR4_END = 2458868.5 - JD_REF       # 2020-01-20

_GAPLIST_DR3 = None


def dr3_gaps(kind="Photometry"):
    """DR3 data gaps (TCB days) from the gap list shipped with gaiaunlimited."""
    import importlib.util
    spec = importlib.util.find_spec("gaiaunlimited")
    if spec is None:
        return np.empty((0, 2))
    path = Path(spec.origin).parent / "data" / "dr3" / f"{kind}.csv"
    rows = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=(0, 1))
    return obmt2tcb(rows)


def sun_longitude(t):
    """Apparent ecliptic longitude of the Sun [rad], low-precision (~0.01 deg)."""
    d = t + JD_REF - 2451545.0
    L = np.deg2rad(280.460 + 0.9856474 * d)
    g = np.deg2rad(357.528 + 0.9856003 * d)
    return L + np.deg2rad(1.915) * np.sin(g) + np.deg2rad(0.020) * np.sin(2 * g)


def radec_to_ecliptic_xyz(ra_deg, dec_deg):
    eps = np.deg2rad(23.4392911)
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    x = np.cos(dec) * np.cos(ra)
    y = np.cos(dec) * np.sin(ra)
    z = np.sin(dec)
    return np.stack([x, np.cos(eps) * y + np.sin(eps) * z,
                     -np.sin(eps) * y + np.cos(eps) * z], axis=-1)


def lonlat_to_xyz(lon_deg, lat_deg):
    lon, lat = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                     np.sin(lat)], axis=-1)


def galactic_to_ecliptic_xyz(l_deg, b_deg):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(l=np.atleast_1d(l_deg) * u.deg, b=np.atleast_1d(b_deg) * u.deg,
                 frame="galactic").icrs
    return radec_to_ecliptic_xyz(c.ra.deg, c.dec.deg)


@dataclass
class NominalScanningLaw:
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

    def transits(self, u_ecl, gaps=None, p_drop=0.0, rng=None):
        """FoV transit times for one source (ecliptic unit vector).

        Returns (times, fov) with fov in {1, 2}, sorted by time.
        gaps: (k, 2) array of [start, end] intervals to remove.
        p_drop: independent probability of losing a transit (dead time, flags...).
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
        if p_drop > 0:
            rng = np.random.default_rng(rng)
            keep = rng.random(tt.size) > p_drop
            tt, ff = tt[keep], ff[keep]
        return tt, ff


def scan_angle(sl, u_ecl, t):
    """Position angle of the scan direction at the source [rad], east of ecliptic north.

    Only psi mod pi matters for symmetric systematics (they enter through 2 psi).
    """
    u = np.asarray(u_ecl, float)
    z = np.stack([np.interp(t, sl.t, sl.z[:, k]) for k in range(3)], -1)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    d = np.cross(z, u)
    pole = np.array([0.0, 0.0, 1.0])
    east = np.cross(pole, u)
    if np.linalg.norm(east) < 1e-9:           # at the pole: any reference works
        east = np.array([0.0, 1.0, 0.0])
    east /= np.linalg.norm(east)
    north = np.cross(u, east)
    return np.arctan2(d @ east, d @ north)


def commanded_law_times(ra_deg, dec_deg, t_end=T_DR4_END):
    """FoV transits from the ESA commanded scan law (gaiaunlimited), DR4-truncated.

    Requires the 'full_operational_mission' file in $GAIAUNLIMITED_DATADIR.
    """
    from gaiaunlimited.scanninglaw import GaiaScanningLaw
    sl = GaiaScanningLaw("full_operational_mission", gaplist="dr3/Photometry")
    t1, t2 = sl.query(ra_deg, dec_deg)
    tt = np.sort(np.concatenate([t1, t2]))
    return tt[tt < t_end]


def commanded_law_available():
    d = Path(os.getenv("GAIAUNLIMITED_DATADIR", "~/.gaiaunlimited")).expanduser()
    return (d / "full_operational_mission.pkl").exists()
