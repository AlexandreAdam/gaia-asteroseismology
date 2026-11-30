"""The prior on each star's extinction A₀ from 3D dust maps, chosen by region (T1.7; lab notebook A34).

The thermometer's prior on A₀ (``thermometer.ExtinctionPrior``) is a Gaussian truncated at zero, of mean μ and width σ:
the extinction a dust map gives along the star's line of sight to its distance, with the map's error and the
distance's. Four maps (read through ``dustmaps``), each where it is best:

==========  ======================================  ===========================================================
region      where                                   map
==========  ======================================  ===========================================================
1 near      d < 1.25 kpc                            Edenhofer et al. (2024), parsec-scale, to 1.25 kpc
2 north     d ≥ 1.25 kpc, δ > −30°                  Bayestar19 (Green et al. 2019), its samples
3 south     d ≥ 1.25 kpc, δ ≤ −30°, |b| > 10°       Edenhofer at 1.25 kpc: the sightline has left the dust layer
4 plane     d ≥ 1.25 kpc, δ ≤ −30°, |b| ≤ 10°,      Marshall et al. (2006), 2MASS giants
            |l| < 100°
5 rest      the southern plane beyond Marshall,     between Edenhofer at 1.25 kpc and SFD's whole column
            or a map without a value there
==========  ======================================  ===========================================================

A star in region 2 beyond Bayestar's reliable distance moves to Marshall where Marshall covers it (else stays, with
the fallback's fractional floor). Units, each map to A₀ (A at 541.4 nm, the thermometer's):

    Bayestar19:  A_Ks = 0.3026 E          (Green et al. 2019, Table 1),     A₀ = A_Ks / k_K
    Marshall:    A_Ks given                                                 A₀ = A_Ks / k_K
    Edenhofer:   A(540 nm) = 2.8 E_ZGR23  (Edenhofer et al. 2024, Sect. 7)  A₀ = A(540 nm)
    SFD:         A₀ = 3.1 × 0.86 E(B − V)_SFD (Schlafly & Finkbeiner 2011's recalibration)

with k_K = A_Ks/A₀ = 0.118, from the MARCS grid (``synthetic_photometry``, R_V = 3.1) for giants of 3500–4500 K
(constant to 0.3 % there). Bayestar's own vector is R_V = 3.3: the K route keeps the law's difference small.

**The distance.** ``n_dist`` parallaxes at the Gaussian quantiles of ϖ ± σ_ϖ (zero point corrected by the caller),
d_k = 1/ϖ_k (ϖ_k floored at 0.05 mas); the map is read at each, giving (μ_k, σ_k), and the star's prior is the
mixture's moments,

    μ = ⟨μ_k⟩,        σ² = ⟨σ_k²⟩ + Var(μ_k) + (f μ)² + σ_floor²,

with a fractional floor f (``FRACTION``; ``FALLBACK_FRACTION`` in region 5 and beyond a map's reliable range) and an
absolute one σ_floor for what no map states (its zero point, the law). Each map's σ_k: Bayestar's samples' spread;
Marshall's σ_A; Edenhofer's density error summed along the sightline (as if fully correlated, an upper bound, since
its integrated error needs the 19.5 GB samples); region 5 the uniform spread between its two bounds.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``a0``              A₀          extinction at 541.4 nm [mag]
``mean``, ``sd``    μ, σ        the prior's mean and width [mag]
``k_ks``            k_K         A_Ks / A₀
``region``          —           1–5, the table above
``parallax``        ϖ, σ_ϖ      parallax and its error, zero point corrected [mas]
``a0_sfd``          —           SFD's whole column in A₀ [mag] (a bound and a check)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B12, "The prior on the extinction"; the lab notebook
(notes/lab_notebook), Chapter A34, "The fit: temperature and extinction together".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

K_KS = 0.118                  # A_Ks / A₀, MARCS (synthetic_photometry), R_V = 3.1, giants 3500–4500 K
BAYESTAR_RKS = 0.3026         # Green et al. 2019, Table 1
EDENHOFER_A0 = 2.8            # Edenhofer et al. 2024, Sect. 7: A(540 nm) per unit of E_ZGR23
SFD_A0 = 3.1 * 0.86           # Schlafly & Finkbeiner 2011
EDENHOFER_REACH = 1.25        # kpc
BAYESTAR_DEC = -30.0          # deg
PLANE_B, MARSHALL_L = 10.0, 100.0
FRACTION, FALLBACK_FRACTION, FLOOR = 0.10, 0.30, 0.03
PARALLAX_FLOOR = 0.05         # mas
N_DIST = 7
N_STEPS = 40                  # Edenhofer's density read at this many distances along the sightline
REGIONS = {1: "Edenhofer", 2: "Bayestar19", 3: "Edenhofer at 1.25 kpc", 4: "Marshall", 5: "between Edenhofer and SFD"}


def distance_samples(parallax, parallax_err, n: int = N_DIST):
    """d_k = 1/ϖ_k [kpc] at the Gaussian quantiles of ϖ ± σ_ϖ (module docstring); shape (stars, n)."""
    from scipy.stats import norm
    q = norm.ppf((np.arange(n) + 0.5) / n)
    plx = np.asarray(parallax, float)[:, None] + np.asarray(parallax_err, float)[:, None] * q[None, :]
    return 1.0 / np.maximum(plx, PARALLAX_FLOOR)


def regions(l, b, dec, distance):
    """The region of each star (module docstring) at its median distance, before reliability is checked."""
    l = (np.asarray(l, float) + 180.0) % 360.0 - 180.0
    b, dec, d = (np.asarray(v, float) for v in (b, dec, distance))
    out = np.full(l.shape, 5, int)
    plane = np.abs(b) <= PLANE_B
    out[(dec <= BAYESTAR_DEC) & plane & (np.abs(l) < MARSHALL_L)] = 4
    out[(dec <= BAYESTAR_DEC) & ~plane] = 3
    out[dec > BAYESTAR_DEC] = 2
    out[d < EDENHOFER_REACH] = 1
    return out


def clamp_distance(d, d_min: float, d_max: float):
    """Distances [kpc] kept within a 3D map's radial range [d_min, d_max] (its bins' first and last centres): the
    extinction at the edges is the map's value there (inside the first centre the dust is negligible; beyond the last,
    the line of sight's value at the map's reach is what region 3 asks for)."""
    return np.clip(np.asarray(d, float), d_min, d_max)


@dataclass
class DustMaps:
    """The four maps from ``map_dir`` (``dustmaps``' layout: bayestar/, edenhofer_2023/, marshall/, sfd/), loaded on
    first use. Each reader takes (l, b, d) arrays [deg, deg, kpc] and returns (A₀, σ) arrays; tests may pass their
    own in ``readers``."""

    map_dir: Path
    readers: dict = field(default_factory=dict)

    def _coords(self, l, b, d=None):
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        kw = {} if d is None else {"distance": np.asarray(d, float) * u.kpc}
        return SkyCoord(l=np.asarray(l, float) * u.deg, b=np.asarray(b, float) * u.deg, frame="galactic", **kw)

    def reader(self, name):
        if name not in self.readers:
            self.readers[name] = getattr(self, f"_load_{name}")()
        return self.readers[name]

    def _load_bayestar(self):
        from dustmaps.bayestar import BayestarQuery
        q = BayestarQuery(map_fname=str(Path(self.map_dir) / "bayestar" / "bayestar2019.h5"), version="bayestar2019")

        def read(l, b, d):
            samples, flags = q(self._coords(l, b, d), mode="samples", return_flags=True)
            a0 = BAYESTAR_RKS / K_KS * np.asarray(samples, float)
            return a0.mean(axis=-1), a0.std(axis=-1), np.asarray(flags["reliable_dist"], bool)
        return read

    def _load_marshall(self):
        from dustmaps.marshall import MarshallQuery
        q = MarshallQuery(map_fname=str(Path(self.map_dir) / "marshall" / "marshall.h5"))

        def read(l, b, d):
            a, s = q(self._coords(l, b, d), return_sigma=True)
            return np.asarray(a, float) / K_KS, np.asarray(s, float) / K_KS
        return read

    def _load_edenhofer(self):
        from dustmaps.edenhofer2023 import Edenhofer2023Query
        path = str(Path(self.map_dir) / "edenhofer_2023" / "mean_and_std_healpix.fits")
        integrated = Edenhofer2023Query(map_fname=path, integrated=True)
        density = Edenhofer2023Query(map_fname=path, integrated=False)
        # dustmaps interpolates between the radial bins' centres and returns NaN outside them: the last centre lies
        # just short of 1.25 kpc, so a read "at 1.25 kpc" must be at that centre (2026-11-23: every southern star off
        # the plane came out NaN before this)
        radii = np.asarray(getattr(integrated._rec, "radii", [70.0, 0.999 * 1e3 * EDENHOFER_REACH]), float) / 1e3

        def read(l, b, d):
            d = clamp_distance(np.minimum(np.asarray(d, float), EDENHOFER_REACH), radii[0], radii[-1])
            mean = EDENHOFER_A0 * np.asarray(integrated(self._coords(l, b, d), mode="mean"), float)
            steps = np.linspace(0.0, 1.0, N_STEPS + 1)[1:]                          # fractions of d
            dd = d[..., None] * steps
            ll, bb = (np.broadcast_to(np.asarray(v, float)[..., None], dd.shape) for v in (l, b))
            sd_density = np.asarray(density(self._coords(ll.ravel(), bb.ravel(), dd.ravel()), mode="std"),
                                    float).reshape(dd.shape)                        # per parsec
            sd = EDENHOFER_A0 * np.nansum(sd_density, axis=-1) * (1e3 * d / N_STEPS)  # linear sum: an upper bound
            return mean, sd
        return read

    def _load_sfd(self):
        from dustmaps.sfd import SFDQuery
        q = SFDQuery(map_dir=str(Path(self.map_dir) / "sfd"))

        def read(l, b, d=None):
            a = SFD_A0 * np.asarray(q(self._coords(l, b)), float)
            return a, np.zeros_like(a)
        return read

    def prior(self, l, b, dec, parallax, parallax_err, n_dist: int = N_DIST) -> dict:
        """Each star's prior on A₀ (module docstring): mean, sd, region, a0_sfd; arrays over the stars."""
        l, b, dec = (np.asarray(v, float) for v in (l, b, dec))
        d = distance_samples(parallax, parallax_err, n_dist)                         # (N, K)
        region = regions(l, b, dec, np.median(d, axis=1))
        lk, bk = (np.repeat(v[:, None], n_dist, axis=1) for v in (l, b))
        mu = np.full(d.shape, np.nan)
        sig = np.full(d.shape, np.nan)
        frac = np.full(l.shape, FRACTION)
        a0_sfd, _ = self.reader("sfd")(l, b)

        def fill(sel, name):
            if sel.any():
                out = self.reader(name)(lk[sel], bk[sel], d[sel])
                mu[sel], sig[sel] = out[0], out[1]
                return out
            return None

        fill(region == 1, "edenhofer")
        fill(region == 3, "edenhofer")
        north = region == 2
        out = fill(north, "bayestar")
        if out is not None:                                                         # beyond Bayestar's reach
            reliable = np.ones(d.shape, bool)
            reliable[north] = out[2]
            far = north & ~reliable.all(axis=1)
            lwrap = (l + 180.0) % 360.0 - 180.0
            to_marshall = far & (np.abs(b) <= PLANE_B) & (np.abs(lwrap) < MARSHALL_L)
            region[to_marshall] = 4
            frac[far & ~to_marshall] = FALLBACK_FRACTION
        fill(region == 4, "marshall")
        missing = ~np.isfinite(mu).all(axis=1) | (region == 5)
        if missing.any():                                                           # region 5: between two bounds
            low, _ = self.reader("edenhofer")(lk[missing], bk[missing], np.full(d[missing].shape, EDENHOFER_REACH))
            low = np.where(np.isfinite(low), low, 0.0)                          # no map value: zero is a lower bound
            high = np.repeat(a0_sfd[missing][:, None], n_dist, axis=1)
            high = np.maximum(high, low)
            mu[missing] = (low + high) / 2
            sig[missing] = (high - low) / np.sqrt(12)
            region[missing] = 5
            frac[missing] = FALLBACK_FRACTION
        mean = mu.mean(axis=1)
        if np.isnan(mean).any():                                                # no NaN prior leaves this function
            raise ValueError(f"{int(np.isnan(mean).sum())} stars got no prior (a map returned NaN)")
        var = (sig ** 2).mean(axis=1) + mu.var(axis=1) + (frac * mean) ** 2 + FLOOR ** 2
        return {"mean": mean, "sd": np.sqrt(var), "region": region, "a0_sfd": a0_sfd,
                "distance": np.median(d, axis=1)}
