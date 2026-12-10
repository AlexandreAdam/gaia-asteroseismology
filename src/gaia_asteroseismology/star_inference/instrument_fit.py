"""The instrument fitted on quiet stars: the jitter j(Ω, G, colour), the outlier rate and the calibration drift d(t), as
the giants' likelihood takes them (T1.16; lab notebook A46).

**The quiet stars** (``quiet_sample``): dwarfs and subgiants whose own variability is far below Gaia's floor (granulation
and oscillations of tens of ppm): absolute magnitude M_G = G + 5 log₁₀(ϖ/100 mas) fainter than 2, 7.5 ≤ G ≤ 13.5, not
flagged variable, RUWE < 1.4, ϖ/σ_ϖ > 10, at least 30 epochs. Their epochs y_ki are relative fluxes (the star's flux over
its median), with the reported errors σ_ki in the same units, at times t_ki, the bad epochs removed first.

**One star's likelihood.** Epoch i of star k, in bin b (G, colour) and sky pixel p (HEALPix level 4, nested, from the
source_id), is

    y_ki ~ (1 − ε_b) N(μ_k + d(t_ki), v_ki) + ε_b t_ν(μ_k + d(t_ki), v_ki + o_ki²),
    v_ki = s² σ_ki² + j_k²,   j_k = j₀(b) e^{η_p},

with o_ki = max(k_o σ_ki, o_min) the outlier width and t_ν the outlier component, the per-star likelihood's
(``instrument_model``: a Cauchy, ν = 1, k_o = 10, o_min = 0.1; decision 1, 2026-12-05: ε is the same quantity where it
is fitted and where the likelihood applies it; before, a Gaussian of width 10 σ without a floor), and d(t) the drift, one curve in time shared
by every star, piecewise constant in bins of ``drift_bin`` days (G only; in relative flux an additive and a multiplicative
drift are the same to first order). The star's mean μ_k is held at its EM value
for the current parameters (``star_means``) and integrated out by Laplace,

    log L_k = Σ_i log[(1 − ε) N(r_ki; 0, v_ki) + ε t_ν(r_ki; 0, v_ki + o_ki²)] − ½ log Σ_i w_ki,
    r_ki = y_ki − d(t_ki) − μ_k,   w_ki = (1 − γ_ki)/v_ki + γ_ki κ_ki/(v_ki + o_ki²),

γ_ki the outlier probability of the epoch and κ_ki its Student-t precision factor (``outlier_weight``). The −½ log Σ w term is the mean's integral (flat prior): without it the
fitted variance would be low by (n − 1)/n.

**The fit** (``fit_instrument``), by alternation:

1. μ_k by EM at the current (j_k, ε_b, d) (all stars);
2. with ``drift_bin``: per time bin m, d_m = Σ_{ki∈m} w_ki (y_ki − μ_k) / Σ_{ki∈m} w_ki, its error (Σ w)^{−½}; then d is
   centred, Σ_m W_m d_m = 0 with W_m = Σ_{ki∈m} w_ki (a constant drift is the stars' means), and μ re-estimated;
3. per bin b, (log j₀, logit ε) maximising Σ_{k∈b} log L_k, each star at its own sky factor e^{η_p}; errors from the
   curvature;
4. per pixel p, η_p on a grid maximising Σ_{k∈p} log L_k − η_p²/(2τ²) (a weak prior: an empty pixel's η is 0), refined by
   a parabola; the curvature gives its error; then η is centred, Σ_p n_p η_p = 0, and j₀ rescaled to keep j unchanged;

repeated ``iterations`` times.

**Stars that are not quiet** (``star_excess``). A selection on colour, magnitude and variability flags lets through stars
with a variability of their own below Gaia's flags (spotted or active dwarfs, low-amplitude pulsators, unresolved
binaries), which the fit would read as jitter. Each star is then quiet or carries a white excess x of its own,

    L_k = (1 − f_b) L_k(j) + f_b ⟨L_k(j, x)⟩_x,

the excess integrated over a log-uniform prior on ``excess_range`` (``excess_nodes`` nodes), f_b the bin's share of
variable stars. By EM, each iteration: every star's probability of being variable γ_k and its posterior mean x̄_k²; f_b
the bin's mean γ; then the bins' and pixels' fits weight each star by 1 − γ_k (the variable stars, their variance their
own, say little about j), and the means and the drift give it the variance j² + γ_k x̄_k².

The **error scale** s is not part of the likelihood (A46, "No error scale"): s = 1. With
``fit_scale`` it is fitted in step 2 beside j₀, as the check A46 keeps: s at 1 or degenerate with j₀ (its error large)
says the jitter absorbs it (its error is reported as σ(log s), large where the floor
dominates).

**The checks.** ``sky_halves``: the fit on the stars brighter and fainter than a magnitude apart, their pixels' η compared
(χ² per pixel about 1 if one sky factor serves every G; T1.16 (i)).

**The giants as their own calibrators** (``short_lag_pairs``, ``short_lag_jitter``): epochs 106.5 minutes apart in
Gaia's two fields of view; for a giant whose signal changes over days, half their difference's variance is the white
noise, σ² + j², at the giant's own G, colour and place: the jitter where no quiet star reaches.

**The output** (``InstrumentFit``): j₀ per (G, colour) bin, η per pixel, ε per bin, the drift per time bin, with their
errors. A giant's jitter
is j₀ interpolated in G (log-linear between the bins' centres, held beyond them) at its colour bin, times e^{η_p}
(``jitter``); the drift is ``TimeDrift`` (held beyond its first and last bins); ``instrument_for`` gives the
``InstrumentModel`` one star's likelihood takes, its jitter a constant, its drift the fitted curve.

**The giants' floor** (study 124, 2026-12-04; ``with_giants``). T1's red giants carry far more white noise than the
quiet stars' jitter, held at the reddest quiet bin, gives them: measured at zero lag on 903 546 giants (``tasks.
short_lag``), 1–3 ppt at BP − RP 2.5–3.2 and up to 6 ppt beyond 3.2, against ~0.7. With j_g(G, colour) the giants'
zero-lag white noise (the linear extrapolation, the lower of the two) on their own bins, interpolated as j₀ is (log-linear
in G at the star's colour bin, held beyond), every star's jitter becomes

    j = max(j₀(G, colour) e^{η_p}, j_g(G, colour)),

never lower than the quiet stars' (where the giants' extrapolation fails, as in the G ≈ 11 gate bins, it reads 0 and
the quiet stars' stands). The floor is stored in the instrument file (``giant_g_edges``, ``giant_colour_edges``,
``giant_j0``), so every stage reading it takes the floor.

**The calibrated error model** (study 124, ``with_error_model``; T1.25 (e)). The floor keeps the reported errors at
scale 1; T1's giants say otherwise: within a G × colour bin, pairs whose reported errors are larger scatter more, but
by a factor that depends on colour (0.5–0.75 for the blue, 2–3 for the red). Measured cell by cell in reported σ at
zero lag (``tasks.short_lag.error_table``) and fitted per bin as s σ² + j², every star's noise is

    v = s(G, colour) σ² + (j(G, colour) e^{η_p})²,

the scale passed to ``InstrumentModel.error_scale`` by ``instrument_for``, the floor taking the jitter's place; a bin
the table could not fit keeps the floor's rule. Stored as ``err_g_edges``, ``err_colour_edges``, ``err_scale``,
``err_floor``.

**The giants' noise curves** (study 124, ``with_noise_curves``; 2026-12-04). The line s σ² + j² fails the
cross-validation (pull widths 0.68–1.00): the real noise is near proportional to σ, by 1.4 to 3.7 with colour, and
steeper in the top tail. So each (G, colour) bin carries a curve, its variance at zero lag measured in cells of reported
σ and interpolated log-linearly onto a common grid of log σ (``curve_log_sigma``, ``curve_log_var``), the end segments
extended beyond. A star's curve is its colour bin's, interpolated in G; ``instrument_for`` passes it as
``InstrumentModel.error_curve``, the whole white noise (no jitter added), and its variance per epoch is v(σ). The curves
are sky averages. **The sky term stays** (Alexandre, 2026-12-06: until it is ruled out, and as the sign of physics
leaking into the instrument): where the file holds each curve bin's pair-weighted mean of the quiet stars' j² over
its giants (``curve_sky_j2``), a star's variance is v(σ) + j_q² − ⟨j_q²⟩, j_q = ``jitter`` (j₀ e^{η_p}) at its place,
the mean the bin it falls in (``InstrumentModel.curve_shift``). Files without it (giants-v1) keep the sky average alone.

**One drift and one white form** (2026-12-10; PLAN T1.35 (2) (a), (b), the pipeline audit's first two). The quiet
stars' noise model v5 was fitted on epochs with ``dr4-quiet-refit-v2``'s drift removed (1-day bins, the common windows
dropped), while the stage's instrument carried bright-v0's (30-day bins, the windows kept): 0.17 ppt rms apart, a common
variation in every giant that no term of v5 holds. ``with_drift`` gives a file another fit's drift (its edges, values
and errors), and records where it came from (``drift_source``), so the stage removes the drift v5 was fitted around.
The white noise is one form, the giants' own: their noise curve v(σ) at zero lag by G and colour (above), the whole
per-epoch white variance, its sky term the shift j_q² − ⟨j_q²⟩ with j_q = j₀ e^{η_p} the quiet stars' jitter at the
star's place (never the floor). v5's s and j and the giants' floor j_g are not added to it: j_g is that same white
noise at scale 1, and v5's s σ² + j² is the quiet stars' (bluer, fainter-noise) version of it, so either beside the curve
counts (s − 1) σ² twice. The curve holds the fields' renewed offset (the zero-lag pairs cross fields; each star's mean
over its pairs removes only the lasting part): once v5's τ_o is a term of the stage's covariance (T1.35 (2) (e)), τ_o²'s
renewed share comes off the curve.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``y``, ``sigma``    y, σ        epochs' relative fluxes and reported errors, (K, n) padded
``mask``            —           the real epochs, (K, n)
``j0``              j₀(b)       jitter per (G, colour) bin [relative flux]
``eta``             η_p         log sky factor per level-4 pixel
``eps``             ε_b         outlier rate per bin
``outlier_dof``     ν           the outlier component's degrees of freedom (1, the likelihood's Cauchy)
``eps_epoch``       ε           a pair fit's ε per epoch (``epoch_outlier_rate``)
``scale``           s           error scale, a check only (1 in the likelihood)
``tau``             τ           prior width of η
``mu``              μ_k         a star's mean relative flux
``gamma``           γ_k         a star's probability of a variability of its own (``star_excess``)
``variable``        f_b         a bin's share of such stars
``t``               t           epochs' times [d]
``drift``           d_m         the drift in time bin m [relative flux]
``drift_bin``       —           the drift's time bin [d]
``giant_j0``        j_g         the giants' zero-lag white noise per their (G, colour) bin [relative flux]
``err_scale``       s           the calibrated reported errors' variance scale per (G, colour) bin
``err_floor``       j           the calibrated floor per (G, colour) bin [relative flux]
``curve_log_var``   log v(σ)    the giants' noise curves at zero lag, per (G, colour) bin, on ``curve_log_sigma``
``curve_sky_j2``    ⟨j_q²⟩      per curve bin, the quiet stars' j² averaged over its giants' pairs [relative flux²]
``common_windows``  —           the common windows' version the quiet stars' clean-up dropped (``observations.common_dimming``)
``drift_source``    —           the file whose drift this one carries (``with_drift``); None: its own fit's
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A46, "How we will fit it on DR4 (T1.16)", "No error scale" and "The drift";
Chapter A75, "The giants' own white noise";
the model and the code (notes/model), Chapter B3, "The instrument level".
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .instrument_model import (
    OUTLIER_DOF,
    OUTLIER_FLOOR,
    OUTLIER_SCALE,
    log_outlier,
    outlier_variance,
    outlier_weight,
)

LEVEL = 4
NPIX = 12 * 4**LEVEL
SOURCE_ID_PER_LEVEL12 = 2**35
G_EDGES = (7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5)
COLOUR_EDGES = (-np.inf, 0.85, 1.3, np.inf)          # BP − RP: bluer, solar-like, red
LOG2PI = float(np.log(2 * np.pi))
ETA_GRID = np.linspace(-1.5, 1.5, 61)


def pixel_of(source_id, level: int = LEVEL) -> np.ndarray:
    """The HEALPix nested pixel at ``level`` of each source, from its source_id (Gaia's level-12 index × 2³⁵ + …)."""
    return (np.asarray(source_id, np.int64) // SOURCE_ID_PER_LEVEL12) // 4 ** (12 - level)


QUIET_G_RANGE = (7.5, 13.5)          # the quiet sample's cuts (module docstring), shared with DR4's query (study 81)
QUIET_ABSOLUTE_MIN = 2.0             # M_G fainter than this
QUIET_PARALLAX_SNR_MIN = 10.0
QUIET_RUWE_MAX = 1.4
QUIET_EPOCHS_MIN = 30


def quiet_query_mask(z: dict) -> np.ndarray:
    """The quiet sample's catalogue cuts on gaia_source's columns, before the epochs are counted (DR4's query, study
    81, and the mirror's selection, study 102): G in ``QUIET_G_RANGE``, ϖ/σ_ϖ above ``QUIET_PARALLAX_SNR_MIN``,
    M_G = G + 5 log₁₀ ϖ − 10 above ``QUIET_ABSOLUTE_MIN``, RUWE below ``QUIET_RUWE_MAX``, not flagged variable, a colour.
    Missing values fail."""
    G = np.asarray(z["phot_g_mean_mag"], float)
    plx, err = np.asarray(z["parallax"], float), np.asarray(z["parallax_error"], float)
    variable = np.char.upper(np.asarray(z["phot_variable_flag"]).astype(str)) == "VARIABLE"
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((G >= QUIET_G_RANGE[0]) & (G <= QUIET_G_RANGE[1]) & (plx / err > QUIET_PARALLAX_SNR_MIN)
                & (G + 5 * np.log10(plx) - 10 > QUIET_ABSOLUTE_MIN) & (np.asarray(z["ruwe"], float) < QUIET_RUWE_MAX)
                & ~variable & np.isfinite(np.asarray(z["bp_rp"], float)))


def quiet_sample(G, bp_rp, parallax, parallax_error, ruwe, n_epochs, variable=None,
                 g_range=QUIET_G_RANGE, absolute_min: float = QUIET_ABSOLUTE_MIN) -> np.ndarray:
    """The quiet stars (module docstring): a boolean mask. ``variable``: True where the star is flagged variable."""
    G, parallax = np.asarray(G, float), np.asarray(parallax, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        M = G + 5 * np.log10(parallax / 100.0)
        ok = ((G >= g_range[0]) & (G <= g_range[1])
              & (parallax / np.asarray(parallax_error, float) > QUIET_PARALLAX_SNR_MIN)
              & (M > absolute_min) & (np.asarray(ruwe, float) < QUIET_RUWE_MAX)
              & (np.asarray(n_epochs) >= QUIET_EPOCHS_MIN)
              & np.isfinite(np.asarray(bp_rp, float)))
    if variable is not None:
        ok &= ~np.asarray(variable, bool)
    return ok


@dataclass(frozen=True)
class QuietStars:
    """The quiet stars' epochs, padded to (K, n): relative fluxes, reported errors, the real epochs' mask and, for the
    drift, their times; per star its source_id, G and BP − RP; each epoch's field of view (1, 2; 0 unknown or padding),
    for the noise model's field offsets (``noise_parts.epoch_fields``); and each epoch's AF window field (``window``:
    DR4's ``transit_acq_flags`` bits 4–6, ``gaia_epochs.epoch_rows``' ``af_window``; −1 unknown or padding), for the
    window-class step at G ≈ 13."""

    source_id: np.ndarray
    G: np.ndarray
    colour: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    mask: np.ndarray
    t: np.ndarray | None = None
    fov: np.ndarray | None = None
    window: np.ndarray | None = None

    @classmethod
    def from_lists(cls, source_id, G, colour, ys, sigmas, ts=None, fovs=None, windows=None) -> QuietStars:
        """From per-star epoch arrays of any lengths."""
        n = max(len(y) for y in ys)
        Y, S, M = np.zeros((len(ys), n)), np.ones((len(ys), n)), np.zeros((len(ys), n), bool)
        T = None if ts is None else np.zeros((len(ys), n))
        F = None if fovs is None else np.zeros((len(ys), n), np.int8)
        W = None if windows is None else np.full((len(ys), n), -1, np.int8)
        for k, (y, s) in enumerate(zip(ys, sigmas, strict=True)):
            Y[k, : len(y)], S[k, : len(y)], M[k, : len(y)] = y, s, True
            if T is not None:
                T[k, : len(y)] = ts[k]
            if F is not None:
                F[k, : len(y)] = np.where(np.isin(fovs[k], (1, 2)), fovs[k], 0)
            if W is not None and windows[k] is not None:
                W[k, : len(y)] = windows[k]
        return cls(np.asarray(source_id, np.int64), np.asarray(G, float), np.asarray(colour, float), Y, S, M, T, F,
                   W)

    @classmethod
    def from_lightcurve_files(cls, paths, min_epochs: int = QUIET_EPOCHS_MIN) -> tuple[QuietStars, dict]:
        """From light-curve files (the clean files of ``epochs-to-clean``): each star's G rows in relative flux, F/F_ref − 1
        (``LightCurve.to``: F_ref the file's reference flux, or the error-weighted median without one, as the giants'
        rows are made; the offset from the simulator's 1 + … is the star's mean μ_k to the fit), its reported errors, times and fields of view, the
        unusable rows already removed by the files' cleaning; its G and BP − RP from the file's sources. Stars with
        fewer than ``min_epochs`` G rows, or no finite G or BP − RP, are left out. Returns the stars and the counts; the
        counts' ``common_windows`` is the number of files per windows' version their clean-up dropped
        (``observations.common_dimming.windows_of``: recorded, else read from the file's times)."""
        from ..observations.common_dimming import windows_of
        from ..observations.hdf5_files import read_lightcurves
        ids, G, colour, ys, sigmas, ts, fovs, wins = [], [], [], [], [], [], [], []
        any_window = False
        counts = {"files": 0, "stars_read": 0, "few_epochs": 0, "no_magnitude_or_colour": 0, "common_windows": {}}
        for path in paths:
            lcf = read_lightcurves(path)
            counts["files"] += 1
            w = windows_of(lcf.attrs, lcf.lightcurves.time)
            counts["common_windows"][w] = counts["common_windows"].get(w, 0) + 1
            lcs = lcf.lightcurves
            aw = lcf.extra_columns.get("af_window")                # DR4's AF window field per row, if the file has it
            for k, (lc, src) in enumerate(zip(lcs, lcf.sources, strict=True)):
                counts["stars_read"] += 1
                g = lc.in_band("G")
                if len(g) < min_epochs:
                    counts["few_epochs"] += 1
                    continue
                if not (np.isfinite(src.G) and np.isfinite(src.bp_rp)):
                    counts["no_magnitude_or_colour"] += 1
                    continue
                g = g.to("relative_flux")
                ids.append(src.source_id)
                G.append(src.G)
                colour.append(src.bp_rp)
                ys.append(np.asarray(g.value, float))
                sigmas.append(np.asarray(g.error, float))
                ts.append(np.asarray(g.t, float))
                fovs.append(np.asarray(g.epochs.fov, np.int8))
                if aw is not None:
                    r = slice(int(lcs.start[k]), int(lcs.start[k] + lcs.count[k]))
                    wk = np.asarray(aw[r], np.int8)[np.asarray(lcs.band[r]) == 0]  # the star's G rows, in its order
                    if wk.size != len(g):
                        raise ValueError(f"{path}: star {src.source_id}'s af_window has {wk.size} G rows, not {len(g)}")
                    wins.append(wk)
                    any_window = True
                else:
                    wins.append(None)
        if not ids:
            raise ValueError(f"no quiet star with ≥ {min_epochs} G epochs in the files ({counts})")
        counts["stars"] = len(ids)
        counts["with_window"] = int(sum(w is not None for w in wins))
        return cls.from_lists(ids, G, colour, ys, sigmas, ts, fovs, wins if any_window else None), counts

    def arrays(self) -> dict:
        """The ``instrument-fit`` task's ``.npz`` arrays."""
        out = {"source_id": self.source_id, "G": self.G, "bp_rp": self.colour, "y": self.y, "sigma": self.sigma,
               "mask": self.mask}
        if self.t is not None:
            out["t"] = self.t
        if self.fov is not None:
            out["fov"] = self.fov
        if self.window is not None:
            out["window"] = self.window
        return out

    @property
    def pixel(self) -> np.ndarray:
        return pixel_of(self.source_id)

    def subset(self, sel) -> QuietStars:
        return QuietStars(*(getattr(self, f)[sel] for f in ("source_id", "G", "colour", "y", "sigma", "mask")),
                          None if self.t is None else self.t[sel], None if self.fov is None else self.fov[sel],
                          None if self.window is None else self.window[sel])


def _bin(values, edges) -> np.ndarray:
    """Bin index of each value; −1 outside the edges."""
    i = np.searchsorted(np.asarray(edges, float), np.asarray(values, float), side="right") - 1
    return np.where((i >= 0) & (i < len(edges) - 1), i, -1)


def _terms(r, sig2, o2, mask, j2, s2, eps, nu):
    """Per-epoch log mixture, γ and the mean's weight w; j2, s2, eps broadcast against (K, n); ν the outlier
    component's degrees of freedom (``instrument_model.log_outlier``)."""
    v = s2 * sig2 + j2
    good = np.log1p(-eps) - 0.5 * (LOG2PI + np.log(v) + r * r / v)
    vb = v + o2
    bad = np.log(eps) + log_outlier(r, vb, nu)
    lm = np.logaddexp(good, bad)
    g = np.exp(bad - lm)
    w = (1 - g) / v + g * outlier_weight(r, vb, nu) / vb
    return np.where(mask, lm, 0.0), g, np.where(mask, w, 0.0)


def star_loglikes(r, sig2, o2, mask, j2, s2, eps, nu) -> np.ndarray:
    """log L_k of every star at its mean (module docstring), (K,)."""
    lm, _, w = _terms(r, sig2, o2, mask, j2, s2, eps, nu)
    return lm.sum(axis=1) - 0.5 * np.log(w.sum(axis=1))


def star_means(y, sig2, o2, mask, j2, s2, eps, nu, iterations: int = 6) -> np.ndarray:
    """μ_k by EM from the median (module docstring), (K,)."""
    ym = np.where(mask, y, np.nan)
    mu = np.nanmedian(ym, axis=1)
    for _ in range(iterations):
        _, _, w = _terms(y - mu[:, None], sig2, o2, mask, j2, s2, eps, nu)
        mu = (w * np.where(mask, y, 0.0)).sum(axis=1) / w.sum(axis=1)
    return mu


def _hessian(f, x, h: float = 1e-3) -> np.ndarray:
    x = np.asarray(x, float)
    n = x.size
    H = np.zeros((n, n))
    for a in range(n):
        for b in range(a, n):
            ea, eb = np.eye(n)[a] * h, np.eye(n)[b] * h
            H[a, b] = H[b, a] = (f(x + ea + eb) - f(x + ea - eb) - f(x - ea + eb) + f(x - ea - eb)) / (4 * h * h)
    return H


def _logit(p):
    return np.log(p) - np.log1p(-p)


def _expit(x):
    from scipy.special import expit
    return expit(x)


def _rate(x):
    """ε from its logit, kept in [10⁻¹², ½]: ε → 0 where no epoch needs the outlier component."""
    return np.clip(_expit(x), 1e-12, 0.5)


@dataclass(frozen=True)
class TimeDrift:
    """d(t), piecewise constant on ``edges`` (held beyond them), in G; ``InstrumentModel.drift`` calls it as d(t, band)."""

    edges: np.ndarray
    values: np.ndarray
    errors: np.ndarray

    def __call__(self, t, band) -> np.ndarray:
        band = np.asarray(band)
        if np.any(band != 0):
            raise ValueError("the drift is fitted in G only; BP and RP have none yet")
        m = np.clip(np.searchsorted(self.edges, np.asarray(t, float), side="right") - 1, 0, self.values.size - 1)
        return self.values[m]


def drift_edges(t, mask, width: float) -> np.ndarray:
    """Time bins of ``width`` days covering every real epoch."""
    tt = np.asarray(t)[np.asarray(mask, bool)]
    lo, hi = float(tt.min()), float(tt.max())
    n = max(1, int(np.ceil((hi - lo) / width)))
    return lo + width * np.arange(n + 1) + np.r_[np.zeros(n), 1e-9]


def _drift_step(y, mu, sig2, o2, mask, j2, s2, eps, nu, tbin, nbin, d_old):
    """d per time bin from the stars' mean-weighted residuals, centred (module docstring, step 2)."""
    _, _, w = _terms(y - d_old[tbin] - mu[:, None], sig2, o2, mask, j2, s2, eps, nu)
    W = np.bincount(tbin[mask], weights=w[mask], minlength=nbin)
    num = np.bincount(tbin[mask], weights=(w * (y - mu[:, None]))[mask], minlength=nbin)
    d = np.where(W > 0, num / np.where(W > 0, W, 1.0), 0.0)
    d = np.where(W > 0, d - np.sum(W * d) / W.sum(), 0.0)
    return d, np.where(W > 0, 1 / np.sqrt(np.where(W > 0, W, 1.0)), np.inf)


@dataclass
class InstrumentFit:
    """The fitted instrument (module docstring): bins' j₀, ε and their errors, the pixels' η and errors, the drift."""

    g_edges: np.ndarray
    colour_edges: np.ndarray
    j0: np.ndarray                 # (nG, nC)
    j0_error: np.ndarray           # (nG, nC), relative: σ(log j₀)
    eps: np.ndarray                # (nG, nC)
    n_bin: np.ndarray              # (nG, nC) stars
    eta: np.ndarray = field(default_factory=lambda: np.zeros(NPIX))
    eta_error: np.ndarray = field(default_factory=lambda: np.full(NPIX, np.inf))
    n_pixel: np.ndarray = field(default_factory=lambda: np.zeros(NPIX, np.int64))
    scale: np.ndarray | None = None          # (nG, nC), the check only
    scale_error: np.ndarray | None = None    # σ(log s): large where s is degenerate with j₀
    drift_edges: np.ndarray | None = None    # (M + 1,) [d]
    drift: np.ndarray | None = None          # (M,) [relative flux]
    drift_error: np.ndarray | None = None    # (M,)
    variable: np.ndarray | None = None       # (nG, nC): the share of stars with a variability of their own
    giant_g_edges: np.ndarray | None = None       # the giants' floor (module docstring): its G bins
    giant_colour_edges: np.ndarray | None = None  # its colour bins
    giant_j0: np.ndarray | None = None            # (nG', nC') [relative flux]; 0 or NaN: no floor there
    err_g_edges: np.ndarray | None = None         # the calibrated error model (module docstring): its G bins
    err_colour_edges: np.ndarray | None = None    # its colour bins
    err_scale: np.ndarray | None = None           # (nG'', nC''): s, the reported errors' variance scale
    err_floor: np.ndarray | None = None           # (nG'', nC''): j at zero lag [relative flux]; NaN: not fitted there
    curve_g_edges: np.ndarray | None = None       # the giants' noise curves (module docstring): their G bins
    curve_colour_edges: np.ndarray | None = None  # their colour bins
    curve_log_sigma: np.ndarray | None = None     # (K,): the common grid of log sigma
    curve_log_var: np.ndarray | None = None       # (nG3, nC3, K): log v at zero lag on it; NaN: no curve there
    curve_sky_j2: np.ndarray | None = None        # (nG3, nC3): ⟨j_q²⟩ over the bin's giants' pairs; None: no sky term
    common_windows: str | None = None             # the windows the fitted epochs' clean-up dropped (R5); None: unrecorded
    drift_source: str | None = None               # the file whose drift this carries (``with_drift``); None: its own

    def windows(self) -> str:
        """The common windows' version the fitted epochs' clean-up dropped (``observations.common_dimming``), or
        ``unrecorded`` for a file from before R5 (2026-12-06)."""
        return "unrecorded" if self.common_windows is None else str(self.common_windows)

    def with_drift(self, other: InstrumentFit, source: str) -> InstrumentFit:
        """This fit with ``other``'s drift (module docstring, "One drift and one white form"): its edges, values and
        errors, ``source`` recorded as ``drift_source``. Raises if ``other`` has no drift."""
        if other.drift is None:
            raise ValueError(f"{source} has no drift to give")
        return replace(self, drift_edges=np.asarray(other.drift_edges, float), drift=np.asarray(other.drift, float),
                       drift_error=None if other.drift_error is None else np.asarray(other.drift_error, float),
                       drift_source=str(source))

    def sky_jitter(self, source_id, G, colour) -> np.ndarray:
        """j_q = j₀(G, colour) e^{η_p}: the quiet stars' jitter at the star's place, never the floor or the error
        model (the noise curves' sky term)."""
        return self.base(G, colour) * np.exp(self.eta[pixel_of(np.atleast_1d(source_id))])

    def drift_curve(self) -> TimeDrift | None:
        """The fitted drift, or None if it was not fitted."""
        return None if self.drift is None else TimeDrift(self.drift_edges, self.drift, self.drift_error)

    def base(self, G, colour) -> np.ndarray:
        """j₀ at (G, colour): log-linear in G between the bins' centres of the star's colour bin, held beyond them."""
        G, colour = np.atleast_1d(np.asarray(G, float)), np.atleast_1d(np.asarray(colour, float))
        centres = 0.5 * (self.g_edges[1:] + self.g_edges[:-1])
        c = np.clip(np.searchsorted(self.colour_edges, colour, side="right") - 1, 0, len(self.colour_edges) - 2)
        out = np.full(G.shape, np.nan)
        for ci in np.unique(c):
            ok = np.isfinite(self.j0[:, ci]) & (self.j0[:, ci] > 0)
            if not ok.any():
                raise ValueError(f"no fitted G bin in colour bin {ci}")
            sel = c == ci
            out[sel] = np.exp(np.interp(G[sel], centres[ok], np.log(self.j0[ok, ci])))
        return out

    def jitter(self, source_id, G, colour) -> np.ndarray:
        """j of each star (module docstring): with the calibrated error model, its floor j(G, colour) e^{η_p} where
        fitted; else j₀(G, colour) e^{η_p}, at least the giants' floor where one is stored."""
        sky = np.exp(self.eta[pixel_of(np.atleast_1d(source_id))])
        j = self.base(G, colour) * sky
        if self.giant_j0 is not None:
            j = np.maximum(j, self.giant_floor(G, colour))
        if self.err_floor is not None:
            s_err, j_err = self.error_model(G, colour)
            j = np.where(np.isfinite(j_err), j_err * sky, j)
        return j

    def error_model(self, G, colour) -> tuple[np.ndarray, np.ndarray]:
        """(s, j) at (G, colour) from the calibrated error model: each linear in G between its bins' centres at the
        star's colour bin, held beyond; NaN where the colour bin has no fitted value (or no model is stored)."""
        G, colour = np.atleast_1d(np.asarray(G, float)), np.atleast_1d(np.asarray(colour, float))
        s_out, j_out = np.full(G.shape, np.nan), np.full(G.shape, np.nan)
        if self.err_floor is None:
            return s_out, j_out
        ge, ce = np.asarray(self.err_g_edges, float), np.asarray(self.err_colour_edges, float)
        sc, fl = np.asarray(self.err_scale, float), np.asarray(self.err_floor, float)
        centres = 0.5 * (ge[1:] + ge[:-1])
        c = np.clip(np.searchsorted(ce, colour, side="right") - 1, 0, len(ce) - 2)
        for ci in np.unique(c):
            ok = np.isfinite(sc[:, ci]) & np.isfinite(fl[:, ci]) & (sc[:, ci] > 0)
            if ok.any():
                sel = c == ci
                s_out[sel] = np.interp(G[sel], centres[ok], sc[ok, ci])
                j_out[sel] = np.interp(G[sel], centres[ok], fl[ok, ci])
        return s_out, j_out

    def noise_curve(self, G, colour):
        """The star's noise curve (log σ knots, log v knots) at (G, colour): the curves of its colour bin interpolated
        linearly in G between their bins' centres, held beyond; None where its colour bin has none."""
        if self.curve_log_var is None:
            return None
        ge, ce = np.asarray(self.curve_g_edges, float), np.asarray(self.curve_colour_edges, float)
        lv = np.asarray(self.curve_log_var, float)
        ci = int(np.clip(np.searchsorted(ce, colour, side="right") - 1, 0, len(ce) - 2))
        ok = np.all(np.isfinite(lv[:, ci]), axis=1)
        if not ok.any():
            return None
        centres = 0.5 * (ge[1:] + ge[:-1])[ok]
        y = np.array([np.interp(G, centres, lv[ok, ci, k]) for k in range(lv.shape[2])])
        return np.asarray(self.curve_log_sigma, float), y

    def with_noise_curves(self, g_edges, colour_edges, log_sigma, log_var, sky_j2=None) -> InstrumentFit:
        """This fit with the giants' noise curves (module docstring): ``log_var`` (nG, nC, K) on ``log_sigma``;
        ``sky_j2`` (nG, nC), each bin's ⟨j_q²⟩ over its giants' pairs, keeps the sky term on the curves."""
        log_var = np.asarray(log_var, float)
        if log_var.shape != (len(g_edges) - 1, len(colour_edges) - 1, len(log_sigma)):
            raise ValueError(f"the curves are {log_var.shape}, the edges and grid give "
                             f"{(len(g_edges) - 1, len(colour_edges) - 1, len(log_sigma))}")
        if sky_j2 is not None and np.shape(sky_j2) != log_var.shape[:2]:
            raise ValueError(f"sky_j2 is {np.shape(sky_j2)}, the curves' bins {log_var.shape[:2]}")
        return replace(self, curve_g_edges=np.asarray(g_edges, float),
                       curve_colour_edges=np.asarray(colour_edges, float),
                       curve_log_sigma=np.asarray(log_sigma, float), curve_log_var=log_var,
                       curve_sky_j2=None if sky_j2 is None else np.asarray(sky_j2, float))

    def curve_shift(self, source_id, G, colour) -> float:
        """Δ = j_q² − ⟨j_q²⟩ of one star on its noise curve (module docstring): 0 without ``curve_sky_j2`` or where
        its bin's mean is not finite."""
        if self.curve_sky_j2 is None:
            return 0.0
        ge, ce = np.asarray(self.curve_g_edges, float), np.asarray(self.curve_colour_edges, float)
        gi = int(np.clip(np.searchsorted(ge, G, side="right") - 1, 0, len(ge) - 2))
        ci = int(np.clip(np.searchsorted(ce, colour, side="right") - 1, 0, len(ce) - 2))
        mean = float(np.asarray(self.curve_sky_j2, float)[gi, ci])
        if not np.isfinite(mean):
            return 0.0
        return float(self.sky_jitter(source_id, G, colour)[0]) ** 2 - mean

    def with_error_model(self, g_edges, colour_edges, scale, floor) -> InstrumentFit:
        """This fit with the calibrated error model (module docstring): ``scale`` and ``floor`` (nG'', nC'')."""
        scale, floor = np.asarray(scale, float), np.asarray(floor, float)
        shape = (len(g_edges) - 1, len(colour_edges) - 1)
        if scale.shape != shape or floor.shape != shape:
            raise ValueError(f"the error model is {scale.shape} and {floor.shape}, the edges give {shape}")
        return replace(self, err_g_edges=np.asarray(g_edges, float), err_colour_edges=np.asarray(colour_edges, float),
                       err_scale=scale, err_floor=floor)

    def giant_floor(self, G, colour) -> np.ndarray:
        """j_g at (G, colour): log-linear in G between the giants' bins' centres of the star's colour bin, held beyond
        them; 0 where the colour bin has no positive value."""
        G, colour = np.atleast_1d(np.asarray(G, float)), np.atleast_1d(np.asarray(colour, float))
        out = np.zeros(G.shape)
        if self.giant_j0 is None:
            return out
        ge, ce, j = (np.asarray(a, float) for a in (self.giant_g_edges, self.giant_colour_edges, self.giant_j0))
        centres = 0.5 * (ge[1:] + ge[:-1])
        c = np.clip(np.searchsorted(ce, colour, side="right") - 1, 0, len(ce) - 2)
        for ci in np.unique(c):
            ok = np.isfinite(j[:, ci]) & (j[:, ci] > 0)
            if ok.any():
                sel = c == ci
                out[sel] = np.exp(np.interp(G[sel], centres[ok], np.log(j[ok, ci])))
        return out

    def with_giants(self, g_edges, colour_edges, j0) -> InstrumentFit:
        """This fit with the giants' floor (module docstring): ``j0`` (nG', nC') on those edges."""
        j0 = np.asarray(j0, float)
        if j0.shape != (len(g_edges) - 1, len(colour_edges) - 1):
            raise ValueError(f"giant_j0 is {j0.shape}, the edges give {(len(g_edges) - 1, len(colour_edges) - 1)}")
        return replace(self, giant_g_edges=np.asarray(g_edges, float), giant_colour_edges=np.asarray(colour_edges, float),
                       giant_j0=j0)

    def outlier_rate(self, G, colour) -> float:
        """ε at (G, colour): the star's bin; where that bin has no fit (too few quiet stars), the nearest fitted G bin of
        its colour bin, as the jitter is held beyond its fitted bins; else the median of every fitted bin. Never a
        default of zero (audit D3); raises if no bin is fitted."""
        gi = int(np.clip(np.searchsorted(self.g_edges, G, side="right") - 1, 0, len(self.g_edges) - 2))
        ci = int(np.clip(np.searchsorted(self.colour_edges, colour, side="right") - 1, 0, len(self.colour_edges) - 2))
        column = np.asarray(self.eps[:, ci], float)
        ok = np.flatnonzero(np.isfinite(column))
        if ok.size:
            return float(column[ok[np.argmin(np.abs(ok - gi))]])
        finite = np.asarray(self.eps, float)[np.isfinite(self.eps)]
        if finite.size:
            return float(np.median(finite))
        raise ValueError("the instrument fit has no fitted outlier rate in any bin")

    def instrument_for(self, source_id, G, colour, base=None):
        """One star's ``InstrumentModel``: ``base``'s with this star's jitter as a constant, its bin's ε
        (``outlier_rate``) and the drift (if fitted). Raises for a star without G or BP − RP, whose bin is unknown."""
        from .instrument_model import InstrumentModel
        if not (np.isfinite(G) and np.isfinite(colour)):
            raise ValueError(f"star {source_id}: G = {G}, BP − RP = {colour}: its instrument's bin is unknown")
        base = InstrumentModel() if base is None else base
        eps = self.outlier_rate(G, colour)
        drift = self.drift_curve()
        drift = base.drift if drift is None else drift
        curve = self.noise_curve(G, colour)
        if curve is not None:          # the giants' noise curve: the whole white noise, the sky term as its shift
            return replace(base, jitter=0.0, jitter_map=None, outlier_rate=eps, error_curve=curve, drift=drift,
                           curve_shift=self.curve_shift(source_id, G, colour))
        j = float(self.jitter(source_id, G, colour)[0])
        s_err = float(self.error_model(G, colour)[0][0])
        return replace(base, jitter=j, jitter_map=None, outlier_rate=eps,
                       error_scale=s_err if np.isfinite(s_err) else base.error_scale, drift=drift)

    def to_npz(self, path) -> None:
        arrays = {k: np.asarray(v) for k, v in self.__dict__.items() if v is not None}
        np.savez(path, **arrays)

    @classmethod
    def from_npz(cls, path) -> InstrumentFit:
        with np.load(path, allow_pickle=False) as f:
            return cls(**{k: f[k] for k in f.files})


def _bin_fit(r, sig2, o2, mask, fac2, start, fit_scale, nu, weights=None):
    """(log j₀, logit ε[, log s]) maximising the bin's Σ w_k log L_k; each star's j² = j₀² fac2_k."""
    from scipy.optimize import minimize
    w = np.ones(r.shape[0]) if weights is None else weights

    def nll(x):
        j2 = np.exp(2 * x[0]) * fac2[:, None]
        s2 = np.exp(2 * x[2]) if fit_scale else 1.0
        return -float(np.sum(w * star_loglikes(r, sig2, o2, mask, j2, s2, _rate(x[1]), nu)))

    res = minimize(nll, start, method="Nelder-Mead",
                   options={"xatol": 1e-5, "fatol": 1e-4, "maxiter": 4000, "maxfev": 8000})
    x = res.x
    try:
        cov = np.linalg.inv(_hessian(nll, x))
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        err = np.full(x.size, np.inf)
    return x, err


def _pixel_step(r, sig2, o2, mask, j2_base, s2, eps, nu, pixel, tau, grid, weights=None):
    """η_p on ``grid``, refined by a parabola; the error from its curvature (module docstring, step 3)."""
    K = r.shape[0]
    w = np.ones(K) if weights is None else weights
    L = np.empty((grid.size, NPIX))
    for gi, e in enumerate(grid):
        ll = star_loglikes(r, sig2, o2, mask, j2_base * np.exp(2 * e), s2, eps, nu)
        L[gi] = np.bincount(pixel, weights=w * ll, minlength=NPIX)
    L -= grid[:, None] ** 2 / (2 * tau**2)
    k = np.clip(np.argmax(L, axis=0), 1, grid.size - 2)
    cols = np.arange(NPIX)
    a, b, c = L[k - 1, cols], L[k, cols], L[k + 1, cols]
    h = grid[1] - grid[0]
    curv = (a - 2 * b + c) / h**2
    shift = np.where(curv < 0, -0.5 * h * (c - a) / np.where(curv < 0, a - 2 * b + c, -1.0), 0.0)
    eta = grid[k] + np.clip(shift, -h, h)
    err = np.where(curv < 0, 1 / np.sqrt(-np.minimum(curv, -1e-300)), np.inf)
    del K
    return eta, err


def _excess_step(r, sig2, o2, mask, j2, s2, eps, nu, frac, nodes):
    """Each star's probability of a variability of its own and its posterior mean x² (module docstring)."""
    l0 = star_loglikes(r, sig2, o2, mask, j2, s2, eps, nu)
    lm = np.stack([star_loglikes(r, sig2, o2, mask, j2 + x * x, s2, eps, nu) for x in nodes])
    l1 = np.logaddexp.reduce(lm, axis=0) - np.log(len(nodes))
    var, quiet = np.log(frac) + l1, np.log1p(-frac) + l0
    gamma = np.exp(var - np.logaddexp(var, quiet))
    post = np.exp(lm - np.logaddexp.reduce(lm, axis=0))
    return gamma, np.sum(post * (np.asarray(nodes)[:, None] ** 2), axis=0)


def fit_instrument(stars: QuietStars, g_edges=G_EDGES, colour_edges=COLOUR_EDGES, *, sky: bool = True,
                   fit_scale: bool = False, iterations: int = 4, tau: float = 0.5, min_stars: int = 20,
                   outlier_scale: float = OUTLIER_SCALE, outlier_floor: float = OUTLIER_FLOOR,
                   outlier_dof: float = OUTLIER_DOF,
                   eta_grid=None, drift_bin: float = 0.0, star_excess: bool = False, excess_range=(1e-4, 1e-2),
                   excess_nodes: int = 8, log=print) -> InstrumentFit:
    """The alternation of the module docstring; bins with fewer than ``min_stars`` stars are left unfitted (NaN).
    ``eta_grid``: the pixel step's grid of η (default ``ETA_GRID``); ``drift_bin`` > 0: the drift fitted in time bins of
    that many days (the stars need their times); ``star_excess``: the stars' own variability as a mixture (module
    docstring)."""
    if drift_bin > 0 and stars.t is None:
        raise ValueError("the drift needs the epochs' times (QuietStars.t)")
    eta_grid = ETA_GRID if eta_grid is None else np.asarray(eta_grid, float)
    g_edges, colour_edges = np.asarray(g_edges, float), np.asarray(colour_edges, float)
    gb, cb = _bin(stars.G, g_edges), _bin(stars.colour, colour_edges)
    use = (gb >= 0) & (cb >= 0)
    stars, gb, cb = stars.subset(use), gb[use], cb[use]
    pixel = stars.pixel
    nG, nC = len(g_edges) - 1, len(colour_edges) - 1
    sig2, o2 = stars.sigma**2, outlier_variance(stars.sigma, outlier_scale, outlier_floor)
    nu = float(outlier_dof)
    o2 = np.where(stars.mask, o2, 1.0)
    sig2 = np.where(stars.mask, sig2, 1.0)
    y = np.where(stars.mask, stars.y, 0.0)

    # start: j₀ from each bin's robust excess scatter, ε = 1 %
    j0 = np.full((nG, nC), np.nan)
    eps = np.full((nG, nC), np.nan)
    scale = np.full((nG, nC), np.nan) if fit_scale else None
    j0_err, scale_err = np.full((nG, nC), np.nan), (np.full((nG, nC), np.nan) if fit_scale else None)
    n_bin = np.zeros((nG, nC), np.int64)
    for g in range(nG):
        for c in range(nC):
            sel = (gb == g) & (cb == c)
            n_bin[g, c] = sel.sum()
            if n_bin[g, c] < min_stars:
                continue
            dev = stars.y[sel] - np.nanmedian(np.where(stars.mask[sel], stars.y[sel], np.nan), axis=1)[:, None]
            m = stars.mask[sel]
            mad2 = (1.4826 * np.median(np.abs(dev[m]))) ** 2
            j0[g, c] = np.sqrt(max(mad2 - np.median(sig2[sel][m]), 0.1 * mad2))
            eps[g, c] = 0.01
            if fit_scale:
                scale[g, c] = 1.0
    eta = np.zeros(NPIX)
    eta_err = np.full(NPIX, np.inf)
    fitted = np.isfinite(j0[np.clip(gb, 0, None), np.clip(cb, 0, None)])
    stars, gb, cb, pixel = stars.subset(fitted), gb[fitted], cb[fitted], pixel[fitted]
    y, sig2, o2 = y[fitted], sig2[fitted], o2[fitted]
    mask = stars.mask
    n_pixel = np.bincount(pixel, minlength=NPIX)
    if drift_bin > 0:
        d_edges = drift_edges(stars.t, mask, drift_bin)
        nbin = d_edges.size - 1
        tbin = np.where(mask, np.clip(np.searchsorted(d_edges, stars.t, side="right") - 1, 0, nbin - 1), 0)
        d, d_err = np.zeros(nbin), np.full(nbin, np.inf)
    else:
        d_edges, tbin, d, d_err = None, np.zeros(y.shape, np.int64), np.zeros(1), None

    nodes = np.exp(np.linspace(*np.log(excess_range), excess_nodes))
    gamma, extra = np.zeros(gb.size), np.zeros(gb.size)
    variable = np.where(np.isfinite(j0), 0.05, np.nan) if star_excess else None
    for it in range(iterations):
        j2 = (j0[gb, cb] * np.exp(eta[pixel])) ** 2 + extra
        s2 = (scale[gb, cb] ** 2) if fit_scale else np.ones(gb.size)
        e = eps[gb, cb][:, None]
        mu = star_means(y - d[tbin], sig2, o2, mask, j2[:, None], s2[:, None], e, nu)
        if drift_bin > 0:
            d, d_err = _drift_step(y, mu, sig2, o2, mask, j2[:, None], s2[:, None], e, nu, tbin, nbin, d)
            mu = star_means(y - d[tbin], sig2, o2, mask, j2[:, None], s2[:, None], e, nu)
        r = np.where(mask, y - d[tbin] - mu[:, None], 0.0)
        if star_excess:
            gamma, x2 = _excess_step(r, sig2, o2, mask, (j2 - extra)[:, None], s2[:, None], e, nu,
                                     variable[gb, cb], nodes)
            for g in range(nG):
                for c in range(nC):
                    sel = (gb == g) & (cb == c)
                    if sel.any() and np.isfinite(variable[g, c]):
                        variable[g, c] = float(np.clip(gamma[sel].mean(), 1e-3, 0.9))
            extra = gamma * x2
        weights = 1.0 - gamma
        for g in range(nG):
            for c in range(nC):
                sel = (gb == g) & (cb == c)
                if not np.isfinite(j0[g, c]) or not sel.any():
                    continue
                start = [np.log(j0[g, c]), _logit(eps[g, c])] + ([np.log(scale[g, c])] if fit_scale else [])
                x, err = _bin_fit(r[sel], sig2[sel], o2[sel], mask[sel], np.exp(2 * eta[pixel[sel]]), start, fit_scale,
                                  nu, weights[sel])
                j0[g, c], eps[g, c], j0_err[g, c] = np.exp(x[0]), _rate(x[1]), err[0]
                if fit_scale:
                    scale[g, c], scale_err[g, c] = np.exp(x[2]), err[2]
        if sky:
            s2 = (scale[gb, cb] ** 2) if fit_scale else np.ones(gb.size)
            eta, eta_err = _pixel_step(r, sig2, o2, mask, (j0[gb, cb] ** 2)[:, None], s2[:, None],
                                       eps[gb, cb][:, None], nu, pixel, tau, np.asarray(eta_grid, float), weights)
            eta = np.where(n_pixel > 0, eta, 0.0)
            centre = float(np.sum(n_pixel * eta) / max(n_pixel.sum(), 1))
            eta = np.where(n_pixel > 0, eta - centre, 0.0)
            j0 *= np.exp(centre)
        log(f"instrument fit: iteration {it + 1}, j0 {np.nanmedian(j0):.3g}, eps {np.nanmedian(eps):.3g}, "
            f"eta rms {np.sqrt(np.average(eta**2, weights=np.maximum(n_pixel, 1e-12))):.3g}"
            + (f", drift rms {np.std(d):.3g}" if drift_bin > 0 else "")
            + (f", variable {np.nanmedian(variable):.3g}" if star_excess else ""))
    return InstrumentFit(g_edges, colour_edges, j0, j0_err, eps, n_bin, eta, np.where(n_pixel > 0, eta_err, np.inf),
                         n_pixel, scale, scale_err, d_edges, d if drift_bin > 0 else None, d_err, variable)


def sky_halves(stars: QuietStars, split_g: float = 10.5, **kwargs) -> dict:
    """T1.16 (i)'s check that one sky factor per pixel serves every magnitude: the fit run on the stars brighter and
    fainter than ``split_g`` apart, and their pixels' η compared where both have stars,

        χ²/dof = mean over pixels of (η_bright − η_faint − Δ̄)² / (σ_bright² + σ_faint²),

    Δ̄ the weighted mean difference (each half is centred on its own stars). About 1: the factor is shared; well above:
    the sky pattern changes with G, and the map must be split in G."""
    bright, faint = stars.G < split_g, stars.G >= split_g
    a = fit_instrument(stars.subset(bright), **{**kwargs, "log": lambda *_: None})
    b = fit_instrument(stars.subset(faint), **{**kwargs, "log": lambda *_: None})
    both = np.isfinite(a.eta_error) & np.isfinite(b.eta_error) & (a.n_pixel > 0) & (b.n_pixel > 0)
    var = a.eta_error[both] ** 2 + b.eta_error[both] ** 2
    diff = a.eta[both] - b.eta[both]
    offset = float(np.sum(diff / var) / np.sum(1 / var)) if both.any() else 0.0
    chi2 = float(np.mean((diff - offset) ** 2 / var)) if both.any() else float("nan")
    corr = float(np.corrcoef(a.eta[both], b.eta[both])[0, 1]) if both.sum() > 2 else float("nan")
    return {"pixels": int(both.sum()), "chi2_per_dof": chi2, "correlation": corr, "offset": offset,
            "eta_bright": a.eta, "eta_faint": b.eta, "error_bright": a.eta_error, "error_faint": b.eta_error}


LAGS = (0.074, 0.176)            # Gaia's 106.5 min between its fields of view, and the next rotation's 4.2 h [d]


def short_lag_pairs(t, y, sigma, fov, lag: float, tol: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """One star's pairs of consecutive epochs ``lag`` ± ``tol`` days apart in different fields of view: the
    differences d = y(FoV 1) − y(FoV 2) (oriented by field, so that the fields' offset is one constant) and their
    reported variance σ₁² + σ₂² (``short_lag_jitter``)."""
    y, sigma = np.asarray(y, float), np.asarray(sigma, float)
    i1, i2 = short_lag_pair_epochs(t, fov, lag, tol)
    return y[i1] - y[i2], sigma[i1] ** 2 + sigma[i2] ** 2


def short_lag_pair_epochs(t, fov, lag: float, tol: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """The epochs of ``short_lag_pairs``' pairs, as indices into the star's arrays as given: (FoV 1's epoch, FoV 2's
    epoch) of each pair, in time order, whichever field came first. Lets a caller keep each epoch's own reported error,
    time, scan angle, flags and transit with its pair (design ``giants_noise_v2.md``, step 1)."""
    t, fov = np.asarray(t, float), np.asarray(fov)
    o = np.argsort(t, kind="stable")
    ts, fs = t[o], fov[o]
    k = np.flatnonzero((np.abs(np.diff(ts) - lag) < tol) & (fs[1:] != fs[:-1]))
    first_is_1 = fs[k] == 1
    return o[np.where(first_is_1, k, k + 1)], o[np.where(first_is_1, k + 1, k)]


def short_lag_jitter(pairs, outlier_scale: float = OUTLIER_SCALE, outlier_floor: float = OUTLIER_FLOOR,
                     interval: bool = True, outlier_dof: float = OUTLIER_DOF) -> dict:
    """The jitter of a set of stars from their short-lag pairs (lab notebook A46, "The giants as their own
    calibrators"). Across a lag of hours a T1 giant's signal (days) barely changes, so each pair's difference is the
    two epochs' white noise and the fields' offset o_k of star k, with the instrument fit's outlier mixture (an outlier
    epoch makes an outlier pair; clipping or a Student-t would bias j, the outliers' widths being broad):

        d_i ~ (1 − ε) N(o_k, v_i) + ε Cauchy(o_k, v_i + w_i²),   v_i = s_i² + 2 j²,   s_i² = σ₁² + σ₂²,

    w_i = max(k_o s_i, o_min) the outlier width (o_min = 0.1 as the likelihood's, A37: real outliers reach tens of percent
    of the flux), o_k the star's median difference (the residuals' variance shrunk by
    (n − 1)/n for its mean), the outlier component a Cauchy as the likelihood's (A37: outliers of any size cost
    log |d|, not d²), (j, ε) by maximum likelihood, j's 1σ interval from the profile. A large ε (above a few percent)
    says the pairs are not white: a signal changing over the lag has been pushed into the outliers. A signal that does change
    over the lag adds to j; compared at two lags (``LAGS``), it shows as a j growing with the lag. ``pairs``: a list of
    (d, s²) per star. Returns j, its interval (the profile's; skipped with ``interval`` False), ε (a pair's), ε per
    epoch (``epoch_outlier_rate``: the likelihood's ε, comparable with the quiet stars'), the number of stars and
    pairs. The outlier component is the likelihood's (``instrument_model.log_outlier``, ν = ``outlier_dof``)."""
    from scipy.optimize import minimize
    ds, ss, ws = [], [], []
    for d, s2 in pairs:
        d, s2 = np.asarray(d, float), np.asarray(s2, float)
        if d.size < 2:
            continue
        ds.append(d - np.median(d))
        ss.append(s2)
        ws.append(np.full(d.size, (d.size - 1.0) / d.size))
    if not ds:
        return {"j": float("nan"), "lo": float("nan"), "hi": float("nan"), "eps": float("nan"),
                "eps_epoch": float("nan"), "stars": 0, "pairs": 0}
    d, s2, w = np.concatenate(ds), np.concatenate(ss), np.concatenate(ws)
    o2 = outlier_variance(np.sqrt(s2), outlier_scale, outlier_floor)

    def nll(x, lj=None):
        j2 = 10 ** (2 * (x[0] if lj is None else lj))
        eps = _expit(x[-1])
        v = (s2 + 2 * j2) * w
        good = np.log1p(-eps) - 0.5 * (LOG2PI + np.log(v) + d * d / v)
        bad = np.log(eps) + log_outlier(d, v + o2, outlier_dof)
        return -float(np.sum(np.logaddexp(good, bad)))

    bounds = [(-6.0, -1.0), (_logit(1e-4), _logit(0.5))]
    best = None
    for lj0 in (-4.0, -3.0, -2.5):                          # a few starts: the likelihood is flat in j where j ≪ σ
        r = minimize(nll, [lj0, _logit(0.01)], method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    lj, le = best.x
    if not interval:                                        # the value alone (the error table's thousands of fits)
        return {"j": float(10**lj), "lo": float("nan"), "hi": float("nan"), "eps": float(_expit(le)),
                "eps_epoch": epoch_outlier_rate(_expit(le)), "stars": len(ds), "pairs": int(d.size),
                "at_edge": bool(lj <= -5.99)}
    grid = np.clip(lj + np.linspace(-0.15, 0.15, 121), -6.0, -1.0)
    prof = np.array([minimize(lambda e, g=g: nll([g, e[0]]), [le], method="L-BFGS-B", bounds=bounds[1:]).fun
                     for g in grid])
    inside = grid[prof <= best.fun + 0.5]
    lo, hi = (inside.min(), inside.max()) if inside.size else (lj, lj)
    return {"j": float(10**lj), "lo": float(10**lo), "hi": float(10**hi), "eps": float(_expit(le)),
            "eps_epoch": epoch_outlier_rate(_expit(le)), "stars": len(ds), "pairs": int(d.size),
            "at_edge": bool(lj <= -5.99)}


def epoch_outlier_rate(eps_pair) -> np.ndarray:
    """ε per epoch from ε per pair: a pair is an outlier when either of its epochs is, ε_pair = 1 − (1 − ε)², so
    ε = 1 − (1 − ε_pair)^½ (≈ ε_pair/2), the rate the likelihood applies to each epoch."""
    return 1.0 - np.sqrt(1.0 - np.asarray(eps_pair, float))


def zero_lag(short: dict, long: dict, lags=LAGS) -> dict:
    """The jitter extrapolated to zero lag from two lags' estimates (``short_lag_jitter``): a signal that changes
    smoothly over the lag adds c L² to j², so j²(0) = j²(L₁) − c L₁², c from the two lags; a c < 0 (noise) is taken as 0.
    Returns j(0) and c."""
    j1, j2 = short["j"] ** 2, long["j"] ** 2
    c = max((j2 - j1) / (lags[1] ** 2 - lags[0] ** 2), 0.0)
    return {"j": float(np.sqrt(max(j1 - c * lags[0] ** 2, 0.0))), "c": float(c)}
