"""Instrumental systematics of Gaia photometry, as functions of the instrument state (M4, D3).

Every systematic here is a function of what the instrument was doing at a transit, never of a
frequency: field of view f ∈ {1, 2}, scan angle ψ, time t, band b and, for a blend, the geometry of
the pair. The scanning law samples (f, ψ, t) with its own rhythms (6 h spin, ≈ 63 d precession,
1 yr), so the spurious periods Gaia shows come out of these functions by themselves.

S1 · Field-of-view offset
    Δy_i = o_{f_i, b_i}: a constant per field of view and band (0 when the FoV is unknown).

S2 · Scan-angle signal of a blend (Holl et al. 2023, A&A 674, A25)
    A companion at separation ρ, position angle θ and flux ratio q_b falls partly inside the
    primary's window depending on the scan direction. The flux excess is even and π-periodic in
    ψ − θ, so it is a cosine series

        Δy_i = m_{f_i} Σ_{k=1}^{K} a_{b_i,k} cos(2k(ψ_i − θ)),

    with m_f a per-FoV multiplier (the two telescopes differ). :meth:`ScanAngleSignal.from_pair`
    computes a_{b,k} from the mechanism: the fraction of a Gaussian image of width s at offset
    (ρ cos(ψ − θ), ρ sin(ψ − θ)) inside a window of half sizes (w_AL, w_AC),

        F(ψ) = q_b Π_{u ∈ AL, AC} [Φ((w_u − x_u)/s) − Φ((−w_u − x_u)/s)],

    projected onto cos 2k(ψ − θ); its mean (k = 0) only makes the star brighter and is dropped.

S2b · Instrumental scan-angle harmonics (T1.22; study 109)
    A scan-angle signal that is not a companion: the image's calibration with the scan direction. The quiet stars
    want it in 4–12 %, at ~0.3–1 ppt, not more in dense fields. The likelihood's blend columns' form, cos and sin
    2kψ per field of view (``object_nuisance.standard_nuisance``),

        Δy_i = Σ_{k=1}^{K} (c_{f_i,k} cos 2kψ_i + s_{f_i,k} sin 2kψ_i),   c, s ~ N(0, τ²),

    the same in every band (``ScanAngleHarmonics``); τ is drawn per star from a scale mixture
    (``blend_prior.ScanFloor``).

S3 · Shared calibration drift (population level, node φ_sys)
    One curve d_b(t) for every star of a band: a smooth Gaussian process of rms σ_d and timescale
    τ_d on a time grid, plus steps of rms σ_step at given epochs (decontaminations end the longer
    gaps of the DR3 list). Δy_i = d_{b_i}(t_i), linearly interpolated.

S4 · Error model
    The reported errors are too small: σ_true² = (s σ_rep)² + j², with scale s ≥ 1 and jitter j.
    The noise is ε = σ_true · z, with z standard normal or, for heavy tails, Student-t with ν
    degrees of freedom (scale σ_true, as in a Student-t likelihood). It changes the noise drawn
    (``star_data``), not the mean.

Sky-dependent jitter (for M5 tests)
    ``SkyJitter`` makes the jitter of S4 a smooth function of the direction û: the exponential of a
    random combination of the degree ≤ 2 polynomials in (x, y, z) (equivalently spherical harmonics
    with ℓ ≤ 2), normalised so that its mean over the sky is j₀:

        j(û) = j₀ exp(a f(û)) / ⟨exp(a f)⟩,   f = c · (x, y, z, xy, xz, yz, x² − y², 3z² − 1) / |c|.

S1–S3 add to the relative flux; all report their parameters for the truth table.

Symbols
-------
==================  ===========  ==============================================================
code                math         meaning
==================  ===========  ==============================================================
``fov``             f_i          field of view of row i (1, 2; −1 unknown)
``psi``             ψ_i          scan angle [rad]
``offsets``         o_{f,b}      S1 offset, shape (2, 3) [relative flux]
``theta``           θ            position angle of the companion [rad]
``coefficients``    a_{b,k}      S2 harmonic amplitudes, shape (3, K) [relative flux]
``fov_multiplier``  m_f          S2 per-FoV multiplier, shape (2,)
``separation``      ρ            pair separation [arcsec]
``flux_ratio``      q_b          companion / primary flux per band
``window``          w_AL, w_AC   window half sizes [arcsec]
``psf_sigma``       s            image width [arcsec]
``drift``           d_b(t)       S3 shared drift per band [relative flux]
``scale, jitter``   s, j         S4 error model
``dof``             ν            Student-t degrees of freedom of the noise (∞: Gaussian)
``SkyJitter``       j(û)         jitter as a smooth function of the direction
==================  ===========  ==============================================================

Reference: the model and the code (notes/model), Chapter B3, "What the simulator draws".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import ndtr

from ..stars.star_model import SHOMode
from .data_gaps import T_DR4_END, T_EPSL_START, dr3_gaps
from .light_curves import draw_light_curve

N_BANDS = 3
G_WINDOW_HALF = (0.354, 1.062)
"""Half sizes (AL, AC) of the G window of bright stars, 12 × 12 pixels of 59 × 177 mas [arcsec]."""
G_PSF_SIGMA = 0.06
"""Gaussian width approximating Gaia's along-scan image core [arcsec]."""


def _band_index(band) -> np.ndarray:
    return np.asarray(band, dtype=np.int64)


def _fov_index(fov) -> tuple[np.ndarray, np.ndarray]:
    """0/1 for FoV 1/2, and a mask of rows with a known FoV."""
    fov = np.asarray(fov, dtype=np.int64)
    known = (fov == 1) | (fov == 2)
    return np.where(fov == 2, 1, 0), known


# ---------------------------------------------------------------- S1
@dataclass(frozen=True)
class FieldOfViewOffset:
    """S1: one offset per field of view and band."""

    offsets: np.ndarray            # (2, 3)

    def __post_init__(self):
        o = np.array(self.offsets, float)
        if o.shape != (2, N_BANDS):
            raise ValueError(f"offsets must have shape (2, {N_BANDS}), got {o.shape}")
        object.__setattr__(self, "offsets", o)

    @classmethod
    def draw(cls, rng, rms: float, band_ratio=(1.0, 1.0, 1.0)) -> FieldOfViewOffset:
        """Offsets ~ N(0, rms²) per FoV, scaled per band."""
        return cls(rng.normal(0.0, rms, (2, 1)) * np.asarray(band_ratio)[None, :])

    def evaluate(self, t, band, fov, psi) -> np.ndarray:
        idx, known = _fov_index(fov)
        return np.where(known, self.offsets[idx, _band_index(band)], 0.0)

    def truth(self) -> dict:
        return {f"fov_offset_{f}_{b}": self.offsets[i, j]
                for i, f in enumerate(("fov1", "fov2"))
                for j, b in enumerate(("G", "BP", "RP"))}


# ---------------------------------------------------------------- S2
def window_fraction(psi_minus_theta, separation, window=G_WINDOW_HALF, psf_sigma=G_PSF_SIGMA):
    """Fraction of a Gaussian image at separation ρ, angle ψ − θ, inside the window (S2)."""
    a = np.asarray(psi_minus_theta, float)
    x = separation * np.cos(a)          # along scan
    y = separation * np.sin(a)          # across scan
    frac = np.ones_like(x)
    for offset, half in ((x, window[0]), (y, window[1])):
        frac = frac * (ndtr((half - offset) / psf_sigma) - ndtr((-half - offset) / psf_sigma))
    return frac


@dataclass(frozen=True)
class ScanAngleSignal:
    """S2: harmonic series in 2(ψ − θ), per band, with a per-FoV multiplier."""

    theta: float
    coefficients: np.ndarray                 # (3, K)
    fov_multiplier: tuple = (1.0, 1.0)
    pair: dict = field(default_factory=dict)  # mechanism parameters, for the truth

    def __post_init__(self):
        c = np.atleast_2d(np.array(self.coefficients, float))
        if c.shape[0] != N_BANDS or c.shape[1] < 1:
            raise ValueError(f"coefficients must have shape ({N_BANDS}, K ≥ 1), got {c.shape}")
        object.__setattr__(self, "coefficients", c)
        object.__setattr__(self, "fov_multiplier", tuple(float(m) for m in self.fov_multiplier))

    @property
    def n_harmonics(self) -> int:
        return self.coefficients.shape[1]

    @classmethod
    def from_pair(cls, separation: float, flux_ratio, theta: float, n_harmonics: int = 3,
                  fov_multiplier=(1.0, 1.0), window=G_WINDOW_HALF,
                  psf_sigma=G_PSF_SIGMA) -> ScanAngleSignal:
        """Harmonic amplitudes from the window mechanism (module docstring)."""
        q = np.broadcast_to(np.asarray(flux_ratio, float), (N_BANDS,))
        a = np.linspace(0.0, np.pi, 720, endpoint=False)
        frac = window_fraction(a, separation, window, psf_sigma)
        k = np.arange(1, n_harmonics + 1)
        proj = 2.0 * np.mean(frac[None, :] * np.cos(2 * k[:, None] * a[None, :]), axis=1)
        return cls(theta, q[:, None] * proj[None, :], fov_multiplier,
                   dict(separation=separation, flux_ratio_G=q[0], flux_ratio_BP=q[1],
                        flux_ratio_RP=q[2]))

    def evaluate(self, t, band, fov, psi) -> np.ndarray:
        psi = np.asarray(psi, float)
        if np.any(~np.isfinite(psi)):
            raise ValueError("the scan-angle signal needs a scan angle ψ for every row")
        idx, known = _fov_index(fov)
        m = np.where(known, np.asarray(self.fov_multiplier)[idx], 1.0)
        k = np.arange(1, self.n_harmonics + 1)
        harm = np.cos(2 * k[None, :] * (psi[:, None] - self.theta))
        return m * np.sum(self.coefficients[_band_index(band)] * harm, axis=1)

    def truth(self) -> dict:
        out = {"blended": True, "pair_angle": self.theta,
               "pair_separation": self.pair.get("separation", np.nan),
               "pair_flux_ratio": self.pair.get("flux_ratio_G", np.nan),
               "scan_fov2_multiplier": self.fov_multiplier[1] / self.fov_multiplier[0]}
        for k in range(self.n_harmonics):
            out[f"scan_a{k + 1}_G"] = self.coefficients[0, k]
        return out


@dataclass(frozen=True)
class ScanAngleHarmonics:
    """S2b: cos and sin 2kψ per field of view, the same in every band (module docstring); ``tau`` for the truth."""

    cos: np.ndarray                          # (2, K): per field of view
    sin: np.ndarray                          # (2, K)
    tau: float = 0.0

    @classmethod
    def draw(cls, rng, tau: float, n_harmonics: int = 3) -> ScanAngleHarmonics:
        return cls(tau * rng.standard_normal((2, n_harmonics)), tau * rng.standard_normal((2, n_harmonics)), tau)

    def evaluate(self, t, band, fov, psi) -> np.ndarray:
        psi = np.asarray(psi, float)
        if np.any(~np.isfinite(psi)):
            raise ValueError("the scan-angle harmonics need a scan angle ψ for every row")
        idx, known = _fov_index(fov)
        k = np.arange(1, np.shape(self.cos)[1] + 1)
        arg = 2 * k[None, :] * psi[:, None]
        out = np.sum(np.asarray(self.cos)[idx] * np.cos(arg) + np.asarray(self.sin)[idx] * np.sin(arg), axis=1)
        return np.where(known, out, 0.0)

    def truth(self) -> dict:
        return {"scan_floor_tau": float(self.tau),
                "scan_floor_rms": float(np.sqrt(0.5 * np.mean(np.square(self.cos) + np.square(self.sin)) *
                                                np.shape(self.cos)[1]))}


# ---------------------------------------------------------------- S3
def calibration_step_epochs(min_gap_days: float = 2.0) -> np.ndarray:
    """Ends of the DR3 photometry gaps longer than ``min_gap_days`` (decontaminations, refocusing)."""
    gaps = dr3_gaps("Photometry")
    long = gaps[:, 1] - gaps[:, 0] > min_gap_days
    return np.sort(gaps[long, 1])


@dataclass(frozen=True)
class SharedDrift:
    """S3: one calibration drift d_b(t) per band, shared by every star (population level)."""

    t_grid: np.ndarray            # (n,)
    values: np.ndarray            # (3, n)

    def __post_init__(self):
        t = np.array(self.t_grid, float)
        v = np.array(self.values, float)
        if t.ndim != 1 or v.shape != (N_BANDS, t.size) or np.any(np.diff(t) <= 0):
            raise ValueError("need increasing t_grid (n,) and values (3, n)")
        object.__setattr__(self, "t_grid", t)
        object.__setattr__(self, "values", v)

    @classmethod
    def draw(cls, rng, rms: float, timescale: float, step_rms: float = 0.0, step_epochs=(),
             band_ratio=(1.0, 1.0, 1.0), t_start: float = T_EPSL_START, t_end: float = T_DR4_END,
             spacing: float = 2.0) -> SharedDrift:
        """A smooth drift (critically damped GP of rms ``rms``, period ``timescale``) plus steps."""
        t = np.arange(t_start, t_end + spacing, spacing)
        smooth = draw_light_curve(_Kernel(SHOMode(rms, timescale, 1.0 / np.sqrt(2.0))), t, rng=rng)
        steps = np.zeros_like(t)
        for epoch in np.asarray(step_epochs, float):
            steps += np.where(t >= epoch, rng.normal(0.0, step_rms), 0.0)
        return cls(t, np.asarray(band_ratio, float)[:, None] * (smooth + steps)[None, :])

    def evaluate(self, t, band, fov=None, psi=None) -> np.ndarray:
        t = np.asarray(t, float)
        out = np.empty(t.size)
        b = _band_index(band)
        for j in range(N_BANDS):
            sel = b == j
            out[sel] = np.interp(t[sel], self.t_grid, self.values[j])
        return out

    def truth(self) -> dict:
        return {}        # population level: written once, to /truth_systematics (M4.5)


class _Kernel:
    def __init__(self, mode):
        self.mode = mode

    def kernel(self):
        return self.mode.term()


# ---------------------------------------------------------------- S4
@dataclass(frozen=True)
class ErrorModel:
    """S4: true per-row noise from the reported errors, σ_true² = (s σ_rep)² + j²."""

    scale: float = 1.0
    jitter: float = 0.0
    dof: float = np.inf

    def __post_init__(self):
        if self.scale <= 0 or self.jitter < 0 or not self.dof > 0:
            raise ValueError("need scale > 0, jitter ≥ 0 and dof > 0")

    def true_sigma(self, sigma_reported) -> np.ndarray:
        s = np.asarray(sigma_reported, float)
        return np.sqrt((self.scale * s) ** 2 + self.jitter ** 2)

    def draw_noise(self, sigma_reported, rng) -> np.ndarray:
        """ε = σ_true z, z Gaussian (ν = ∞) or Student-t with ν degrees of freedom."""
        sigma = self.true_sigma(sigma_reported)
        z = rng.standard_normal(sigma.size) if np.isinf(self.dof) else \
            rng.standard_t(self.dof, sigma.size)
        return sigma * z

    def truth(self) -> dict:
        return {"error_scale": self.scale, "error_jitter": self.jitter, "noise_dof": self.dof}


def _sky_basis(u) -> np.ndarray:
    x, y, z = np.asarray(u, float).T
    return np.stack([x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1], axis=-1)


@dataclass(frozen=True)
class SkyJitter:
    """A jitter that varies smoothly over the sky (module docstring); mean j₀ over the sky."""

    mean: float
    amplitude: float
    coefficients: np.ndarray
    normalisation: float

    @classmethod
    def draw(cls, rng, mean: float, amplitude: float = 0.5) -> SkyJitter:
        c = rng.standard_normal(8)
        c = c / np.linalg.norm(c)
        v = rng.standard_normal((20000, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        norm = float(np.mean(np.exp(amplitude * _sky_basis(v) @ c)))
        return cls(float(mean), float(amplitude), c, norm)

    def __call__(self, u) -> np.ndarray:
        """j at the unit vector(s) û (ecliptic or ICRS: any fixed frame)."""
        f = _sky_basis(np.atleast_2d(u)) @ self.coefficients
        out = self.mean * np.exp(self.amplitude * f) / self.normalisation
        return out if np.ndim(u) > 1 else float(out[0])
