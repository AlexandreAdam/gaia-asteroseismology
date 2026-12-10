"""Gaia's scan angle at each transit, from DR4's ``commanded_scan_law`` table (T1.19 (e)).

**Why.** A blend's flux depends on the scan direction, so the likelihood's blend columns (``cos 2kψ``, ``sin 2kψ``;
``star_inference.object_nuisance.scan_harmonics``) and the star encoder's inputs (``sin ψ``, ``cos ψ``) need ψ at
every transit. DR4's epoch photometry has no ψ column; DR4 publishes instead the commanded attitude, sampled every
10 s over the 66 months (draft data model, §5.2): for each field of view f its centre (``ra_fov<f>``, ``dec_fov<f>``),
its scan angle θ_f (``scan_angle_fov<f>``: the position angle of the direction in which the field moves, east of
equatorial north, in degrees) and the time (``bjd_fov<f>``, barycentric, TCB days since 2010.0, the epoch photometry's
own convention). The commanded attitude is within about 30″ of the real one.

**The spin axis.** Both fields move along one great circle, whose pole is the spin axis. From field f's centre f̂ and
its direction of motion d̂_f = cos θ_f n̂_eq + sin θ_f ê_eq (north and east of the equator at f̂),

    ẑ = f̂ × d̂_f,

the same for both fields (checked: ``AXIS_TOLERANCE_DEG``). Gaia spins positively about ẑ, kept at the solar aspect
angle ξ = 45° from the Sun (checked: ``SUN_TOLERANCE_DEG``, which catches a scan angle read with the opposite sense).
The axis moves by about 4° a day, so it is kept every ``every``-th sample (10 min by default) and interpolated
linearly, then normalised.

**The scan angle at a star.** A star û on the scan circle (|û·ẑ| ≤ sin 0.35°, half the across-scan field; checked with
``CIRCLE_TOLERANCE_DEG``, which catches a wrong time, field of view or star) is crossed in the direction d̂ = ẑ × û, and

    ψ = atan2(d̂·ê, d̂·n̂),        ê = p̂ × û / |p̂ × û|,   n̂ = û × ê,   p̂ the ecliptic pole,

the position angle east of **ecliptic** north: the convention of the simulator (``simulation.nominal_scanning_law
.scan_angle``), hence of every training set and of the head trained on them. It differs from θ, measured from
equatorial north, by the angle between the two norths at the star (up to ±23.4°); the likelihood's blend columns are
blind to that constant (their coefficients are free), the encoder is not.

**The time.** A transit is looked up on its field's barycentric time axis. The star's barycentric time differs from the
field centre's by the light time across their separation (a few seconds), which moves ẑ by ~10⁻⁴ degrees.

Symbols
-------
=======================  ==========  ===============================================================================
code                     math        meaning
=======================  ==========  ===============================================================================
``time``                 t           the axis' sample times per field of view [TCB d since 2010.0, barycentric]
``axis``                 ẑ           the spin axis, ecliptic unit vector
``theta``                θ_f         field f's scan angle, east of equatorial north [deg in the table]
``psi``                  ψ           the scan angle at a star, east of ecliptic north [rad]
``u``                    û           the star, ecliptic unit vector
``every``                —           keep one sample in ``every`` (60: 10 min)
``XI_DEG``               ξ           Gaia's solar aspect angle [deg]
``visit_angles``         ψ_v         ψ at each crossing û·ẑ(t) = 0 of a star's scan circle, from the law alone
=======================  ==========  ===============================================================================

Reference: the model and the code (notes/model), Chapter B1, "The DR4 sampler, and the commanded law"; the DR4 draft
data model (June 2026), §5.2 ``commanded_scan_law``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..conventions import TIME_REFERENCE_JD
from ..coordinates import OBLIQUITY_DEG, radec_to_ecliptic_unit_vector

XI_DEG = 45.0
AXIS_TOLERANCE_DEG = 0.05          # the two fields' axes agree to this (the table's float32 angles: ~10⁻⁵ deg)
SUN_TOLERANCE_DEG = 2.0            # ẑ's angle from the Sun within ξ ± this (low-precision Sun, ~0.01 deg)
CIRCLE_TOLERANCE_DEG = 0.5         # a transited star within this of the scan circle (half the field: 0.35 deg)
EVERY = 60                         # 10 s samples: one in 60 is every 10 min
GAP_DAYS = 0.05                    # samples further apart are a gap in the law (``visit_angles`` skips it)
JUMP_DEG = 0.5                     # an axis step beyond this in one sample is a jump (~0.03 deg in 10 min otherwise)
COLUMNS = tuple(f"{q}_fov{f}" for f in (1, 2) for q in ("bjd", "ra", "dec", "scan_angle"))


def _sun_direction(t) -> np.ndarray:
    """The Sun's ecliptic unit vector, low precision (~0.01 deg), the same formula as
    ``simulation.nominal_scanning_law.sun_longitude``."""
    d = np.asarray(t, float) + TIME_REFERENCE_JD - 2451545.0
    L = np.deg2rad(280.460 + 0.9856474 * d)
    g = np.deg2rad(357.528 + 0.9856003 * d)
    lam = L + np.deg2rad(1.915) * np.sin(g) + np.deg2rad(0.020) * np.sin(2 * g)
    return np.stack([np.cos(lam), np.sin(lam), np.zeros_like(lam)], -1)


def _north_east(u, pole) -> tuple[np.ndarray, np.ndarray]:
    """North and east unit vectors at the points ``u`` (..., 3) about the axis ``pole``."""
    east = np.cross(pole, u)
    norm = np.linalg.norm(east, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("a point at the pole: its scan angle is undefined")
    east = east / norm
    return np.cross(u, east), east


def _unit(v) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


EQUATORIAL_POLE = np.array([0.0, np.sin(np.deg2rad(OBLIQUITY_DEG)), np.cos(np.deg2rad(OBLIQUITY_DEG))])
ECLIPTIC_POLE = np.array([0.0, 0.0, 1.0])


def axis_from_field(ra_deg, dec_deg, theta_deg) -> np.ndarray:
    """The spin axis ẑ = f̂ × d̂ (ecliptic unit vectors) from a field's centre and scan angle (module docstring)."""
    f = radec_to_ecliptic_unit_vector(ra_deg, dec_deg)
    north, east = _north_east(f, EQUATORIAL_POLE)
    th = np.deg2rad(np.asarray(theta_deg, float))[..., None]
    d = np.cos(th) * north + np.sin(th) * east
    return _unit(np.cross(f, d))


def scan_angle_at(axis, u) -> np.ndarray:
    """ψ east of ecliptic north [rad] at the stars ``u`` crossed by scan circles of pole ``axis`` (module docstring);
    the simulator's convention (``simulation.nominal_scanning_law.scan_angle``)."""
    d = np.cross(axis, u)
    north, east = _north_east(u, ECLIPTIC_POLE)
    return np.arctan2(np.sum(d * east, -1), np.sum(d * north, -1))


@dataclass(frozen=True)
class ScanLaw:
    """The spin axis on each field's time axis (module docstring). Build with ``from_table``, store with ``write`` and
    ``read``."""

    time: np.ndarray                   # (2, n): each field's barycentric sample times, increasing
    axis: np.ndarray                   # (n, 3): ẑ at the samples, ecliptic
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.time.shape != (2, len(self.axis)) or self.axis.shape[-1] != 3:
            raise ValueError("time must be (2, n) and axis (n, 3)")
        if np.any(np.diff(self.time, axis=1) <= 0):
            raise ValueError("each field's sample times must increase")

    @classmethod
    def from_table(cls, cols, every: int = EVERY, check_sun: bool = True, **meta) -> ScanLaw:
        """From ``commanded_scan_law``'s columns (name → array, the draft's names: ``COLUMNS``), keeping one sample in
        ``every``; raises if the two fields disagree on the axis or the axis is not ξ from the Sun."""
        missing = [c for c in COLUMNS if c not in cols]
        if missing:
            raise KeyError(f"commanded_scan_law without {missing}: the data model changed? "
                           f"(design/dr4_assumptions.md A9)")
        c = {k: np.asarray(cols[k], float) for k in COLUMNS}
        order = np.argsort(c["bjd_fov1"], kind="stable")[::every]
        z1 = axis_from_field(c["ra_fov1"][order], c["dec_fov1"][order], c["scan_angle_fov1"][order])
        z2 = axis_from_field(c["ra_fov2"][order], c["dec_fov2"][order], c["scan_angle_fov2"][order])
        gap = np.rad2deg(np.arccos(np.clip(np.sum(z1 * z2, -1), -1, 1)))
        if np.max(gap) > AXIS_TOLERANCE_DEG:
            raise ValueError(f"the two fields give spin axes {np.max(gap):.3g} deg apart: the scan angles are not read "
                             f"as the data model defines them (east of north, the direction of motion)")
        axis = _unit(z1 + z2)
        t = np.stack([c["bjd_fov1"][order], c["bjd_fov2"][order]])
        if check_sun:
            xi = np.rad2deg(np.arccos(np.clip(np.sum(axis * _sun_direction(t[0]), -1), -1, 1)))
            if np.max(np.abs(xi - XI_DEG)) > SUN_TOLERANCE_DEG:
                raise ValueError(f"the spin axis is {np.min(xi):.1f}–{np.max(xi):.1f} deg from the Sun, not {XI_DEG}: "
                                 f"the scan angle's sense or the times are wrong")
        return cls(t, axis, {"every": int(every), "n_table_rows": int(len(c["bjd_fov1"])), **meta})

    @classmethod
    def read_table(cls, path, every: int = EVERY, **meta) -> ScanLaw:
        """``from_table`` on a file of the table as the archive serves it (VOTable, FITS, ECSV or CSV, by suffix)."""
        from astropy.table import Table
        path = Path(path)
        fmt = {".xml": "votable", ".vot": "votable", ".fits": "fits", ".ecsv": "ascii.ecsv",
               ".csv": "ascii.csv"}.get(path.suffix.lower())
        table = Table.read(path, format=fmt) if fmt else Table.read(path)
        return cls.from_table({k: np.asarray(table[k]) for k in COLUMNS}, every, source_file=path.name, **meta)

    def write(self, path) -> Path:
        """The compact form (the axis every ``every`` samples, ~10 MB for DR4) as an ``.npz`` of plain arrays."""
        path = Path(path)
        np.savez(path, time=self.time, axis=self.axis, meta=np.array(repr(sorted(self.meta.items()))))
        return path

    @classmethod
    def read(cls, path) -> ScanLaw:
        import ast
        with np.load(path) as z:
            return cls(z["time"], z["axis"], dict(ast.literal_eval(str(z["meta"]))))

    def covers(self, time, fov) -> np.ndarray:
        """Whether each transit (``time``, ``fov`` 1 or 2) lies within that field's sampled time range: the scan angle is
        interpolated only there (outside it the spin, 6 hours a turn, cannot be extrapolated)."""
        time, fov = np.asarray(time, float), np.asarray(fov, np.int64)
        lo = np.where(fov == 2, self.time[1][0], self.time[0][0])
        hi = np.where(fov == 2, self.time[1][-1], self.time[0][-1])
        return (time >= lo) & (time <= hi)

    def axis_at(self, time, fov) -> np.ndarray:
        """ẑ at each transit (``time`` barycentric, ``fov`` 1 or 2), interpolated on that field's time axis."""
        time, fov = np.asarray(time, float), np.asarray(fov, np.int64)
        if not np.all(np.isin(fov, (1, 2))):
            raise ValueError("fov must be 1 or 2 on every row")
        out = np.empty(time.shape + (3,))
        for f in (1, 2):
            sel = fov == f
            tf = self.time[f - 1]
            if np.any(time[sel] < tf[0]) or np.any(time[sel] > tf[-1]):
                raise ValueError(f"transits outside the scan law's time range [{tf[0]:.3f}, {tf[-1]:.3f}]")
            out[sel] = np.stack([np.interp(time[sel], tf, self.axis[:, k]) for k in range(3)], -1)
        return _unit(out)

    def scan_angles(self, time, fov, u) -> np.ndarray:
        """ψ [rad] at each transit of the stars ``u`` (ecliptic unit vectors, one per row); raises if a star is not on
        the scan circle at its transit (a wrong time, field or star)."""
        z = self.axis_at(time, fov)
        u = np.asarray(u, float)
        off = np.rad2deg(np.abs(np.arcsin(np.clip(np.sum(z * u, -1), -1, 1))))
        if np.any(off > CIRCLE_TOLERANCE_DEG):
            raise ValueError(f"{int(np.sum(off > CIRCLE_TOLERANCE_DEG))} of {off.size} transits put their star up to "
                             f"{np.max(off):.2f} deg off the scan circle (expected ≤ 0.35): wrong times, fields or "
                             f"stars for this scan law")
        return scan_angle_at(z, u)

    def visit_angles(self, u, t_min: float = -np.inf, t_max: float = np.inf, batch: int = 256) -> list:
        """Each star's scan directions over the mission, from the law alone (no epochs): ψ [rad] at every visit, a
        visit being a crossing of the star's scan circle, û·ẑ(t) = 0, between ``t_min`` and ``t_max`` (Gaia then scans
        the star on a few successive 6-hour turns in nearly one direction). ``u`` ecliptic unit vectors, one per row."""
        u = np.atleast_2d(np.asarray(u, float))
        keep = (self.time[0] >= t_min) & (self.time[0] <= t_max)
        t, z = self.time[0][keep], self.axis[keep]
        step = np.rad2deg(np.arccos(np.clip(np.sum(z[1:] * z[:-1], -1), -1, 1)))
        joined = (np.diff(t) < GAP_DAYS) & (step < JUMP_DEG)   # no crossing across a gap or a jump of the axis
        out = []
        for a in range(0, len(u), batch):
            ub = u[a:a + batch]
            c = z @ ub.T                                   # (samples, stars): û·ẑ
            for k in range(ub.shape[0]):
                i = np.flatnonzero((np.signbit(c[:-1, k]) != np.signbit(c[1:, k])) & joined)
                if not i.size:
                    out.append(np.array([]))
                    continue
                f = c[i, k] / (c[i, k] - c[i + 1, k])
                zz = _unit(z[i] + f[:, None] * (z[i + 1] - z[i]))
                out.append(scan_angle_at(zz, np.broadcast_to(ub[k], zz.shape)))
        return out

