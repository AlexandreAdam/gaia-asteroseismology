"""The quiet stars' noise model v5 fitted by each star's own likelihood (2026-12-09; PLAN T1.31 (0) (iii), T1.34 (1);
DR4 book, "The refit v5"; design ``noise_pipeline.md``, "The per-star fit").

The pair fit (``noise_parts.fit_v5``) pools pairs of epochs in a Student-t; its calibration as each star's likelihood
(``instrument_kernel.star_calibration``, ``dr4-noise-v5-calibrate-v0``) found a typical star quieter than the pairs'
variance, a spread of noise levels between stars narrower than the pairs' ν implies, and ~1 % of the quiet stars not
quiet at all. Here the same terms are fitted to the stars themselves. Star k's epochs y_k (n_k of them) are, in a
G bin,

    y_k | λ_k, μ_k ~ N(μ_k 1, λ_k S_k(θ)),   S_k(θ) = C_noise(θ; t_k, σ_k) + 2τ_o² f_k f_kᵀ   (``instrument_kernel``),
    λ_k ~ (1 − w) · c Inv-Gamma(ν/2, ν/2) + w · c_o Inv-Gamma(ν_o/2, ν_o/2),      c = (ν − 2)/ν,

f_k the second field's column, and the star's mean μ_k given a flat prior. Integrated over μ_k (a restricted
likelihood: the mean must not scale with λ, or its direction, which no datum constrains, pulls every λ_k down) and
then over λ_k, each class is a multivariate Student-t in d_k = n_k − 1 dimensions, exactly:

    log p(y_k) = log[(1 − w) T(M_k, d_k; ν, c) + w T(M_k, d_k; ν_o, c_o)] − ½ (log|S_k| + log 1ᵀS_k⁻¹1),
    log T(M, d; ν, c) = log Γ((ν + d)/2) − log Γ(ν/2) − (d/2) log(ν π c) − ((ν + d)/2) log(1 + M/(ν c)),
    M_k = y_kᵀ Π_k y_k,     Π_k = S_k⁻¹ − S_k⁻¹ 1 1ᵀ S_k⁻¹ / (1ᵀ S_k⁻¹ 1)

(the t of the contrasts Kᵀy, Kᵀ1 = 0, KᵀK = I, times n^{−1/2}, which cancels). M_k and the determinant term are blind
to any constant added to S_k, so the drift's constant part drops out. The core class has E[λ] = 1, so θ keeps the
pair fit's meaning (the population's mean covariance); ν is the stars' spread of noise levels, w the share of stars
that are not quiet (variables, blends) and c_o their scale. One Cholesky per star gives the two; the gradient in θ is

    ∂ log p(y_k)/∂θ = Σ_ij A_k,ij ∂S_k,ij/∂θ,     A_k = ½ G_k β_k β_kᵀ − ½ Π_k,    β_k = Π_k y_k,
    G_k = (1 − r_k) (ν + d_k)/(ν c + M_k) + r_k (ν_o + d_k)/(ν_o c_o + M_k),

r_k the star's probability of the outlier class. The stars are independent given θ, so the fit is a likelihood and
its errors the sandwich H⁻¹ J H⁻¹ (H the Hessian of −Σ log p, J = Σ_k g_k g_kᵀ of the per-star gradients), which
stays right if the model is somewhat wrong; this replaces the pair fit's bootstrap.

**Held-out checks** (``evaluate``): each star's probability integral transform, exact under the model,

    u_k = (1 − w) F_{d_k, ν}(M_k/(d_k c)) + w F_{d_k, ν_o}(M_k/(d_k c_o)),     F the F distribution's CDF,

uniform if the model is right (its deciles and Kolmogorov–Smirnov distance); its log likelihood beside the pair
fit's θ in the same form; and its core stars' pairs' z = d/√(λ̄_k V) by lag, λ̄_k = c (ν + M_k/c)/(ν + d_k − 2) the
star's posterior mean scale, V ``noise_parts.pair_variance``'s.

**v1: each star its own white level** (``white_spread``; 2026-12-09, after ``dr4-noise-v5-star-v0`` found the stars'
white noise to differ beyond one scale on the whole of S). The white terms are scaled per star,

    S_k(θ, ω_k) = C_corr,k(θ) + ω_k W_k,   W_k = diag(s σ² + j² + w_b² b),   ln ω_k ~ N(−τ_W²/2, τ_W²)  (E[ω] = 1),

λ_k and the outlier class on top, and ω_k integrated by Gauss–Hermite quadrature (``nodes``: x_m, a_m, NODES of them):

    p(y_k) = Σ_m π_m p(y_k | ω_m),   ω_m = exp(−τ_W²/2 + √2 τ_W x_m),   π_m = a_m/√π,

one Cholesky per node. The gradient in θ is the nodes' gradients weighted by ρ_km = π_m p(y_k | ω_m)/p(y_k), the white
terms' ∂S scaled by ω_m; in ln τ_W it is Σ_m ρ_km Σ_i A_km,ii W_k,ii ω_m τ_W (√2 x_m − τ_W), exact for the quadrature
sum. Each star's posterior white level is ω̄_k = Σ_m ρ_km ω_m. A mixture over shapes has no F-distribution PIT, so
``evaluate`` uses the PIT of the light curve's own log density, u_k = P(log p(y') ≥ log p(y_k)) over y' drawn from the
model at the star's epochs (``PIT_DRAWS`` draws; with one node it is the F-distribution PIT above).

**v2: the fainter AF window's offset** (2026-12-10; PLAN T1.35 (2) (g)). Below G ≈ 13 a transit read in DR4's
fainter AF window class (``transit_acq_flags`` bit 4, the epochs' ``window``) reads 1.0–1.7 ppt fainter. A star with
epochs in both classes gets a second column g_k (1 on the fainter window's epochs), integrated flat as the mean is, so
X_k = [1, g_k] and, with p_k = 2 columns (else 1),

    Π_k = S_k⁻¹ − S_k⁻¹ X_k (X_kᵀ S_k⁻¹ X_k)⁻¹ X_kᵀ S_k⁻¹,    log-det term log|S_k| + log|X_kᵀ S_k⁻¹ X_k|,    d_k = n_k − p_k;

the gradient keeps its form A_k = ½ G_k β_k β_kᵀ − ½ Π_k. The held-out pairs' z take the offset out first (the two
classes' medians).

**v3: saturation as a column, and the periodic stars out** (2026-12-11; PLAN T1.35). At G ≈ 10.8–12 a transit with
some of its AF CCDs corrected for saturation reads high, by up to a few ppt, and a star's corrected transits come in
runs of days: the 0.3–3 d excess no noise term removed. Its share is not in the epoch table, but the transit's error
ratio stands in for it (DR4 book, "Correcting saturation from the epoch table"):

    r_i = q_i / med_k q,   q_i = σ_i/(1 + y_i)   (the relative error),     f_i = max(0, 1 − (r₀/r_i)²),   r₀ = 1.465,

the shape fitted on the CCD sample (``SATURATION_R0``; zero below r₀, rising to 1 for a fully corrected transit). Its
amplitude differs between stars (a star's saturated share depends on its brightness and colour within the bin), so
each star k with some f_i > 0 gets the column f_k, integrated flat as the mean and the window are: X_k = [1, g_k, f_k],
p_k its non-zero columns; a column that adds nothing to the ones before it is left out (a star whose one
fainter-window epoch is also its one saturated epoch has f ∝ g: six stars in G 12.5–12.85, whose singular XᵀS⁻¹X
stopped ``dr4-noise-v5-star-v3``'s fits there). On the CCD sample's non-periodic quiet stars at Sky Mapper 11–11.5 this took the day-scale
covariance from 0.92 to 0.35 ppt², and with the transits of r > 3 dropped (9.5 % of them) to 0.26, against 0.24 for
the CCD flags themselves. The stars with a period of their own are left out before the fit (``periodic_stars``). The
held-out pairs' z take the window's and saturation's parts out first, by weighted least squares on X_k.

**The drift's constant, taken out** (2026-12-11, after ``dr4-noise-v5-star-v3``'s bin G 12.5–12.85 stopped on a
covariance not positive definite). The drift kernel κ_D² e^{−τ/ℓ_D} with ℓ_D = 10⁶ d is nearly a constant, which the
restricted likelihood cannot see, so the fit may let it grow until it swamps the white diagonal (an epoch's error can
be 0.06 ppt, and some stars have two epochs at one time) and the Cholesky factor fails. Each star's kernel is therefore

    κ_D² (e^{−τ/ℓ_D} − e^{−T_k/ℓ_D}),     T_k the star's time span,

which differs from it by a constant (log p unchanged, exactly) and is positive semidefinite on [0, T_k] (to first
order in τ/ℓ_D it is κ_D² (T_k − τ)/ℓ_D, the covariance of min(t, t′) + min(T_k − t, T_k − t′)).

**v4: the saturation offset wanders over days** (2026-12-11; PLAN T1.35, "v4 of the per-star fit"). v3's column
carries each star's mean saturation offset, yet at G 10.8–12 held-out var z stayed 1.06–1.21 at 0.3–3 d: with v2's θ
the column alone brought those lags to 0.93–1.01, and the refit brought the excess back, an excess that covaries over
about a day. So, beside the column (``sat_kernel``), a term scaled by the same shape f:

    S_k(θ) = C_noise(θ) + 2τ_o² f_k f_kᵀ + K_sat,k,     K_sat,k(i, j) = κ_s² f_i f_j exp(−|t_i − t_j| / ℓ_s),

ℓ_s in 0.1–10 d (``BOUNDS``), f_i the epochs' saturation shape (``saturation_shape``; here f_i of every epoch, also
where the column is left out). It is an exponential kernel scaled by a diagonal, so quasiseparable: the stage's cost
stays linear. With κ_s = 0 it is v3 exactly. Its gradient keeps the form above:

    ∂ log p/∂ ln κ_s = 2 κ_s² Σ_ij A_ij f_i f_j e^{−τ_ij/ℓ_s},     ∂ log p/∂ ln ℓ_s = κ_s² Σ_ij A_ij f_i f_j e^{−τ_ij/ℓ_s} τ_ij/ℓ_s.

Any of θ, ν, w, c_o may be **held** at the start (``held``: fixed bounds), as the colour thirds do (κ_W, ℓ_W
refitted, the rest held).

**v5: terms on every epoch, from the epochs alone** (2026-12-11; Alexandre: "a model that works on the epoch level
photometry", a per-visit offset and a term in the scan angle). K_sat and the large-error term act only on the epochs
the error ratio flags, but at G ≈ 11–12 the on-board readout (TDI gate, window class) is chosen per transit from the
Sky Mapper's magnitude, flips for stars near a threshold, is calibrated apart, and carries no flag; a visit's transits
repeat its geometry, and passages days apart see the star at nearly the same scan angle ψ (median |Δψ| 2° at
0.3–1 d, 7° at 1–3 d, 22° at 3–10 d, random beyond). Three terms, each an **arm** (``ARMS``) added to v3's S_k:

    visit:  K_v(i, j) = κ_v² 1[v(i) = v(j)],      v(i) the visit: epochs chained by gaps under ``VISIT_GAP``,
    day:    K_d(i, j) = (κ_d² + κ_df² 1[F(i) = F(j)]) e^{−|t_i − t_j|/ℓ_d},     ℓ_d in 0.05–10 d,
    ψ:      K_ψ(i, j) = τ_ψ² 1[F(i) = F(j)] Σ_{k=1}^{3} cos 2k(ψ_i − ψ_j),

the last the covariance of cos 2kψ, sin 2kψ columns per field with amplitudes of prior variance τ_ψ² (the giants'
stage's ``object_nuisance.scan_harmonics``, so the stage's ψ prior can come from here). The visit offset makes
covariance only within a visit (≲ 6 h); the day term reaches passages days apart and, as ℓ_d → 0.05 d, becomes a
visit offset; the ψ term also ties epochs years apart at the same ψ. They differ in the held-out pairs at lags of
60 d and more (``PSI_SPLIT``): pairs at matched scan angles (|Δψ| < 20°) against crossed (> 60°; ψ repeats every 180°, so |Δψ| ≤ 90°), the stt03 test, by
each pair's z under the fit. A fourth arm, **colour** (v4's colour thirds: κ_W 13–45 % larger in the reddest third at
G 11.25–13), lets the weeks term's amplitude change with the star's BP − RP c_k,

    κ_W(c_k) = κ_W γ^{c_k − c₀},    c₀ = ``COLOUR_REF``,    γ in 0.2–5 (1: flat),

so that one slope per G bin says whether the dependence is the instrument's (the same across the gate's G, continuing
the giants' rise beyond BP − RP 1.6) or the stars'. "all" fits the four together, so the data share the excess out. Each is zero at its
floor, where S_k is v3's. Gradients keep the form above (K_d's mask M = 1 or 1[F(i) = F(j)]):

    ∂/∂ ln κ_v = 2 κ_v² Σ A ∘ V,   ∂/∂ ln κ_d(f) = 2 κ_d(f)² Σ A ∘ M ∘ E,   ∂/∂ ln ℓ_d = Σ A ∘ (κ_d² + κ_df² M) E τ/ℓ_d,
    ∂/∂ ln τ_ψ = 2 τ_ψ² Σ A ∘ Ψ,     ∂/∂ ln γ = 2 (c_k − c₀) κ_W(c_k)² Σ A ∘ e^{−τ/ℓ_W},

with V, E, Ψ the matrices above before their amplitudes. The held-out pairs' variance gains K_aa + K_bb − 2 K_ab of the
terms beyond v5's pair variance (K_sat, K_v, K_d, K_ψ; ``_extra_kernel``) at each pair's epochs a, b
(``_pair_indices``), and κ_W is the star's κ_W(c_k).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``theta``           θ           a v5 θ (``noise_parts.NAMES_V5``), relative flux and days
``nu``              ν           the core class's degrees of freedom (the stars' spread of noise levels)
``w``               w           the share of stars in the outlier class
``c_out``           c_o         the outlier class's scale
``NU_OUT``          ν_o         the outlier class's degrees of freedom
``logdet``          —           log|S_k| + log 1ᵀS_k⁻¹1, the restricted determinant
``d``               d_k         n_k − p_k, the star's contrasts
``g``               g_k         the fainter AF window's column (v2; 0 where a star has one class only)
``p``               p_k         the columns integrated flat (the mean; g_k, f_k where the star has them)
``saturation``      f_k         the saturation shape max(0, 1 − (r₀/r)²) (v3; 0 where it never rises)
``SATURATION_R0``   r₀          the error ratio where it starts (the CCD sample's fit)
``m``               M_k         yᵀΠy
``r_out``           r_k         the star's probability of the outlier class
``lam_post``        λ̄_k         the star's posterior mean scale (core class)
``pit``             u_k         the star's probability integral transform
``kappa_s``         κ_s         the day-scale saturation term's amplitude (v4)
``ell_s``           ℓ_s         its memory [d] (v4)
``kappa_v``         κ_v         the visit offset's amplitude (v5)
``kappa_d``         κ_d         the day term's amplitude shared by the fields (v5)
``kappa_df``        κ_df        its amplitude within a field (v5)
``ell_d``           ℓ_d         its memory [d] (v5)
``tau_psi``         τ_ψ         the scan-angle harmonics' amplitude (v5)
``slope_w``         γ           the weeks term's change per magnitude of BP − RP (v5)
``colour``          c_k − c₀    the star's BP − RP less ``COLOUR_REF`` (v5)
``psi``             ψ_i         the epoch's scan angle [rad] (v5)
``visit``           v(i)        the epoch's visit (v5)
``held``            —           the fitted quantities held at their start values
``tau_w``           τ_W         the spread of ln ω between stars (v1)
``omega``           ω_k         the star's white level (v1); ω̄_k its posterior mean
``rho``             ρ_km        node m's posterior share for star k
==================  ==========  ===============================================================

Reference: the DR4 book (notes/dr4_book), "The refit v5"; design noise_pipeline.md, "The per-star fit".
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.special import gammaln

from . import instrument_kernel as ik
from . import noise_parts as npt

NU_OUT = 3.0              # ν_o: the outlier class's tail
CHUNK = 128               # stars per batch at most (sorted by epochs, padded to the batch's longest)
CHUNK_CELLS = 128 * 120 ** 2   # B N² at most per batch: ~15 MB an array
FREE = ("s", "j", "kappa_w", "ell_w", "drift", "tau_o", "white_big", "kappa_e1", "kappa_e2", "ell_e")
FREE_R = ("kappa_r", "ell_r")
FREE_S = ("kappa_s", "ell_s")             # v4: the day-scale saturation term
SAT_START = {"kappa_s": 5e-4, "ell_s": 1.0}   # where v4 starts when the start run has no κ_s (v3's fits)
BOUNDS = {"s": (0.05, 50.0), "j": (1e-6, 0.05), "kappa_w": (1e-6, 0.05), "ell_w": npt.ELL_W_RANGE,
          "drift": (1e-15, 1e-6), "tau_o": (1e-6, 0.05), "white_big": (1e-6, 0.05), "kappa_e1": (1e-6, 0.05),
          "kappa_e2": (1e-6, 0.05), "ell_e": npt.ELL_E_RANGE, "kappa_r": (1e-6, 0.05), "ell_r": npt.ELL_R_RANGE,
          "kappa_s": (1e-6, 0.05), "ell_s": (0.1, 10.0), "kappa_v": (1e-6, 0.05), "kappa_d": (1e-6, 0.05),
          "kappa_df": (1e-6, 0.05), "ell_d": (0.05, 10.0), "tau_psi": (1e-6, 0.05), "slope_w": (0.2, 5.0)}
FREE_V = ("kappa_v",)                     # v5: the visit offset
FREE_D = ("kappa_d", "kappa_df", "ell_d")  # v5: the day term, shared and within a field
FREE_P = ("tau_psi",)                     # v5: the scan-angle harmonics
FREE_C = ("slope_w",)                     # v5: the weeks term's change with colour
ARMS = {"visit": FREE_V, "day": FREE_D, "psi": FREE_P, "colour": FREE_C,
        "all": FREE_V + FREE_D + FREE_P + FREE_C}
V5_TERMS = FREE_V + FREE_D + FREE_P + FREE_C     # in the order θ's names take them
V5_START = {"kappa_v": 3e-4, "kappa_d": 3e-4, "kappa_df": 3e-4, "ell_d": 1.0, "tau_psi": 3e-4, "slope_w": 1.0}
COLOUR_REF = 1.0           # BP − RP where κ_W(c) = κ_W
VISIT_GAP = 0.5            # d: epochs closer than this are one visit (a visit spans ≲ 0.25 d; the next is days away)
PSI_HARMONICS = 3          # k = 1 … 3, as the giants' stage's ``scan_harmonics``
PSI_SPLIT = {"min_lag": 60.0, "matched": 20.0, "crossed": 60.0}   # d, deg, deg: |Δψ| mod 180° is at most 90°
EXTRA_BOUNDS = ((np.log(0.5), np.log(200.0)), (-12.0, 0.0), (np.log(1.5), np.log(1e7)))   # ln(ν − 2), logit w, ln c_o
TAU_BOUNDS = (np.log(0.01), np.log(2.0))   # ln τ_W
WHITE = ("s", "j", "white_big")            # the terms ω scales
NODES = 8                                  # Gauss–Hermite nodes over ln ω
PIT_DRAWS = 400                            # draws per star for the log-density PIT


SATURATION_R0 = 1.465        # the form's r₀ on the CCD sample's quiet stars (``saturation_offset.fit_form``; csr02)


def saturation_shape(y, sigma, r0: float = SATURATION_R0) -> tuple[np.ndarray, np.ndarray]:
    """Each epoch's saturation shape f and error ratio r against the star's median (module docstring, v3)."""
    q = np.asarray(sigma, float) / (1 + np.asarray(y, float))
    r = q / np.median(q)
    return np.maximum(0.0, 1 - (r0 / r) ** 2), r


class Chunk:
    """A batch of stars padded to its longest: times' distances, masks and per-epoch columns (B, N)."""

    def __init__(self, stars: list, index):
        self.index = np.asarray(index)
        n = np.array([len(stars[i]["t"]) for i in index])
        B, N = len(index), int(n.max())
        self.n = n.astype(float)
        self.v = np.zeros((B, N))
        self.y, self.sig2 = np.zeros((B, N)), np.ones((B, N))
        self.e1, self.e2, self.b1, self.b2, self.f2 = (np.zeros((B, N)) for _ in range(5))
        self.fs = np.zeros((B, N))                     # every epoch's saturation shape, for K_sat (v4)
        cols = np.zeros((B, N, 2))                     # the columns beside the mean: window (v2), saturation (v3)
        self.tau = np.zeros((B, N, N))
        self.same, self.visit, self.psi = (np.zeros((B, N, N)) for _ in range(3))   # v5: same field, visit, Ψ
        self.has_psi = np.zeros(B, bool)
        self.colour = np.array([float(stars[i].get("bp_rp", COLOUR_REF)) - COLOUR_REF for i in index])   # c_k − c₀
        for a, i in enumerate(index):
            s = stars[i]
            k = len(s["t"])
            X = ik.epoch_inputs(s["t"], s["sigma"], s["fov"])
            fov = np.asarray(s["fov"], int)
            self.v[a, :k] = 1.0
            self.y[a, :k] = s["y"]
            self.sig2[a, :k] = np.asarray(s["sigma"], float) ** 2
            self.e1[a, :k], self.e2[a, :k] = X.early_1, X.early_2
            self.b1[a, :k], self.b2[a, :k] = X.big_1, X.big_2
            if (fov == 1).any() and (fov == 2).any():
                self.f2[a, :k] = (fov == 2).astype(float)
            win = s.get("window")
            if win is not None:                       # the fainter AF window's column, where it varies (v2)
                gw = (np.asarray(win) > 0).astype(float)
                if 0 < gw.sum() < k:
                    cols[a, :k, 0] = gw
            sat = s.get("saturation")
            if sat is not None:                       # the saturation shape f(r), where it varies (v3)
                fs = np.asarray(sat, float)
                self.fs[a, :k] = fs
                if (fs > 0).any() and (fs == 0).any():
                    cols[a, :k, 1] = fs
            for c in range(cols.shape[2]):            # a column that adds nothing (e.g. f ∝ g: one epoch with both) out
                if cols[a, :k, c].any():
                    Xa = np.column_stack([np.ones(k), cols[a, :k, :c], cols[a, :k, c]])
                    if np.linalg.matrix_rank(Xa[:, np.abs(Xa).sum(axis=0) > 0]) < np.sum(np.abs(Xa).sum(axis=0) > 0):
                        cols[a, :k, c] = 0.0
            t = np.asarray(s["t"], float)
            self.tau[a, :k, :k] = np.abs(t[:, None] - t[None, :])
            self.same[a, :k, :k] = fov[:, None] == fov[None, :]
            vis = np.r_[0, np.cumsum(np.diff(t) >= VISIT_GAP)]
            self.visit[a, :k, :k] = vis[:, None] == vis[None, :]
            psi = s.get("psi")
            if psi is not None:                       # the scan-angle harmonics' covariance within a field (v5)
                psi = np.asarray(psi, float)
                if not np.all(np.isfinite(psi)):
                    raise ValueError(f"star {s.get('source_id')}: scan angle not finite at "
                                     f"{int(np.sum(~np.isfinite(psi)))} epochs")
                dp = psi[:, None] - psi[None, :]
                self.psi[a, :k, :k] = self.same[a, :k, :k] * sum(np.cos(2 * h * dp)
                                                                 for h in range(1, PSI_HARMONICS + 1))
                self.has_psi[a] = True
        used = np.abs(cols).sum(axis=1) > 0
        self.p = 1.0 + used.sum(axis=1)                  # columns integrated flat: the mean, the window, saturation
        self.X = np.concatenate([self.v[:, :, None], cols], axis=2)
        self.unused = np.concatenate([np.zeros((B, 1), bool), ~used], axis=1)
        self.vv = self.v[:, :, None] * self.v[:, None, :]
        span = self.tau.max(axis=(1, 2))                 # T_k, the star's time span
        self.ed = np.exp(-self.tau / ik.DRIFT_MEMORY) - np.exp(-span / ik.DRIFT_MEMORY)[:, None, None]
        self.diag = np.arange(N)


def chunks(stars: list, size: int = CHUNK, budget: float = CHUNK_CELLS) -> list:
    """The stars in batches by number of epochs: at most ``size`` stars and B N² ≤ ``budget`` a batch (memory)."""
    n = np.array([len(s["t"]) for s in stars])
    order = np.argsort(n, kind="stable")
    out, cur = [], []
    for i in order:
        if cur and (len(cur) >= size or (len(cur) + 1) * n[i] ** 2 > budget):
            out.append(Chunk(stars, cur))
            cur = []
        cur.append(i)
    if cur:
        out.append(Chunk(stars, cur))
    return out


def _outer(a, b=None):
    b = a if b is None else b
    return a[:, :, None] * b[:, None, :]


def nodes(tau: float, k: int = NODES):
    """The white levels ω_m and log weights log π_m that integrate over ln ω ~ N(−τ²/2, τ²) (Gauss–Hermite);
    one node at ω = 1 when τ = 0."""
    if tau <= 0:
        return np.ones(1), np.zeros(1)
    x, wt = np.polynomial.hermite.hermgauss(k)
    return np.exp(-tau ** 2 / 2 + np.sqrt(2) * tau * x), np.log(wt / np.sqrt(np.pi))


def _cov(th: dict, ch: Chunk, with_r: bool, omega=1.0):
    """S for every star of the chunk (padding: identity) at white level ``omega`` (a number or one per star), and
    the kernels reused by the gradient (``wd``: the white diagonal W_k before ω)."""
    C, K = _cov_corr(th, ch, with_r)
    om = np.broadcast_to(np.asarray(omega, float), (ch.n.size,))
    C[:, ch.diag, ch.diag] += om[:, None] * K["wd"] * ch.v
    return C, K


def _cov_corr(th: dict, ch: Chunk, with_r: bool):
    """The correlated part of S (padding: identity on the diagonal) and the kernels; ``K["wd"]`` the white diagonal."""
    Kw = np.exp(-ch.tau / th["ell_w"])
    if "slope_w" in th:                                # v5: κ_W(c_k)² = κ_W² γ^{2(c_k − c₀)}
        Kw = Kw * (th["slope_w"] ** (2 * ch.colour))[:, None, None]
    Ke = np.exp(-ch.tau / th["ell_e"])
    e = th["kappa_e1"] * ch.e1 + th["kappa_e2"] * ch.e2
    S = (th["kappa_w"] ** 2 * Kw + th["drift"] * ik.DRIFT_MEMORY * ch.ed + _outer(e) * Ke
         + 2 * th["tau_o"] ** 2 * _outer(ch.f2))
    Kr = None
    if with_r:
        Kr = np.exp(-ch.tau / th["ell_r"])
        S = S + th["kappa_r"] ** 2 * (_outer(ch.b1) + _outer(ch.b2)) * Kr
    Ks = None
    if "ell_s" in th:                                  # v4: K_sat
        Ks = np.exp(-ch.tau / th["ell_s"])
        S = S + th["kappa_s"] ** 2 * _outer(ch.fs) * Ks
    if "kappa_v" in th:                                # v5: the visit offset
        S = S + th["kappa_v"] ** 2 * ch.visit
    Kd = None
    if "ell_d" in th:                                  # v5: the day term
        Kd = np.exp(-ch.tau / th["ell_d"])
        S = S + (th["kappa_d"] ** 2 + th["kappa_df"] ** 2 * ch.same) * Kd
    if "tau_psi" in th:                                # v5: the scan-angle harmonics
        if not ch.has_psi.all():
            raise ValueError("the ψ term needs every star's scan angles (records' 'psi')")
        S = S + th["tau_psi"] ** 2 * ch.psi
    S = S * ch.vv
    wd = th["s"] * ch.sig2 + th["j"] ** 2 + th["white_big"] ** 2 * (ch.b1 + ch.b2)
    S[:, ch.diag, ch.diag] += 1.0 - ch.v
    return S, {"w": Kw, "e": Ke, "r": Kr, "s": Ks, "d": Kd, "e_amp": e, "wd": wd}


def _dS_dot(name: str, A, th: dict, ch: Chunk, K: dict):
    """Σ_ij A_ij ∂S_ij/∂(ln θ_name), per star."""
    if name == "s":
        return th["s"] * np.einsum("bii,bi->b", A, ch.sig2 * ch.v)
    if name == "j":
        return 2 * th["j"] ** 2 * np.einsum("bii,bi->b", A, ch.v)
    if name == "white_big":
        return 2 * th["white_big"] ** 2 * np.einsum("bii,bi->b", A, (ch.b1 + ch.b2) * ch.v)
    if name == "kappa_w":
        return 2 * th["kappa_w"] ** 2 * np.sum(A * K["w"] * ch.vv, axis=(1, 2))
    if name == "ell_w":
        return th["kappa_w"] ** 2 * np.sum(A * K["w"] * ch.tau / th["ell_w"] * ch.vv, axis=(1, 2))
    if name == "drift":
        return th["drift"] * ik.DRIFT_MEMORY * np.sum(A * ch.ed * ch.vv, axis=(1, 2))
    if name == "tau_o":
        return 4 * th["tau_o"] ** 2 * np.einsum("bij,bi,bj->b", A, ch.f2, ch.f2)
    if name in ("kappa_e1", "kappa_e2"):
        m = ch.e1 if name == "kappa_e1" else ch.e2
        AK = A * K["e"]
        return 2 * th[name] * np.einsum("bij,bi,bj->b", AK, m, K["e_amp"])
    if name == "ell_e":
        return np.einsum("bij,bi,bj->b", A * K["e"] * ch.tau / th["ell_e"], K["e_amp"], K["e_amp"])
    if name in ("kappa_r", "ell_r"):
        f = 2 * th["kappa_r"] ** 2 if name == "kappa_r" else th["kappa_r"] ** 2
        AK = A * K["r"] * (1.0 if name == "kappa_r" else ch.tau / th["ell_r"])
        return f * (np.einsum("bij,bi,bj->b", AK, ch.b1, ch.b1) + np.einsum("bij,bi,bj->b", AK, ch.b2, ch.b2))
    if name in ("kappa_s", "ell_s"):
        f = 2 * th["kappa_s"] ** 2 if name == "kappa_s" else th["kappa_s"] ** 2
        AK = A * K["s"] * (1.0 if name == "kappa_s" else ch.tau / th["ell_s"])
        return f * np.einsum("bij,bi,bj->b", AK, ch.fs, ch.fs)
    if name == "slope_w":
        return 2 * ch.colour * th["kappa_w"] ** 2 * np.sum(A * K["w"] * ch.vv, axis=(1, 2))
    if name == "kappa_v":
        return 2 * th["kappa_v"] ** 2 * np.sum(A * ch.visit * ch.vv, axis=(1, 2))
    if name == "kappa_d":
        return 2 * th["kappa_d"] ** 2 * np.sum(A * K["d"] * ch.vv, axis=(1, 2))
    if name == "kappa_df":
        return 2 * th["kappa_df"] ** 2 * np.sum(A * K["d"] * ch.same * ch.vv, axis=(1, 2))
    if name == "ell_d":
        amp = th["kappa_d"] ** 2 + th["kappa_df"] ** 2 * ch.same
        return np.sum(A * amp * K["d"] * ch.tau / th["ell_d"] * ch.vv, axis=(1, 2))
    if name == "tau_psi":
        return 2 * th["tau_psi"] ** 2 * np.sum(A * ch.psi * ch.vv, axis=(1, 2))
    raise KeyError(name)


def log_t(m, n, nu, c):
    """log T(M, n; ν, c) (module docstring), without −½ log|S|."""
    return (gammaln((nu + n) / 2) - gammaln(nu / 2) - n / 2 * np.log(nu * np.pi * c)
            - (nu + n) / 2 * np.log1p(m / (nu * c)))


def star_loglike(logdet, m, n, nu, w, c_out):
    """Each star's log p(y_k) and its outlier probability r_k (module docstring); ``n`` its contrasts d_k."""
    c = (nu - 2) / nu
    a = np.log1p(-w) + log_t(m, n, nu, c) if w < 1 else np.full(np.shape(m), -np.inf)
    b = np.log(w) + log_t(m, n, NU_OUT, c_out) if w > 0 else np.full(np.shape(m), -np.inf)
    lp = np.logaddexp(a, b)
    return lp - 0.5 * logdet, np.exp(b - lp)


def _unpack(x, names):
    p = len(names)
    th = {k: float(np.exp(v)) for k, v in zip(names, x[:p], strict=True)}
    nu = 2.0 + float(np.exp(x[p]))
    w = float(1 / (1 + np.exp(-x[p + 1])))
    c_out = float(np.exp(x[p + 2]))
    tau = float(np.exp(x[p + 3])) if x.size > p + 3 else 0.0
    return th, nu, w, c_out, tau


def _complete(th: dict, with_r: bool, nu: float) -> dict:
    out = {k: th.get(k, 0.0) for k in npt.NAMES_V5}
    out["nu"] = nu
    if not with_r:
        out["kappa_r"], out["ell_r"] = 0.0, 1.0
    for k in FREE_S + V5_TERMS:                        # v4's and v5's terms, where they were fitted
        if k in th:
            out[k] = th[k]
    out["model"] = "v5"
    return out


def names_for(theta: dict, with_r: bool) -> tuple:
    """The θ names a fit or an evaluation uses: ``FREE``, ``FREE_R`` with κ_r, ``FREE_S`` where θ has κ_s > 0, and
    v5's terms (``V5_TERMS``) that θ has."""
    return (FREE + (FREE_R if with_r else ()) + (FREE_S if theta.get("kappa_s", 0.0) > 0 else ())
            + tuple(k for k in V5_TERMS if theta.get(k, 0.0) > 0))


def _logsumexp(a, axis=0):
    top = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(top, axis=axis) + np.log(np.sum(np.exp(a - top), axis=axis))


def _restricted(S, X, y, unused):
    """Cholesky, restricted determinant, Π and M of a batch of covariances (module docstring); ``X`` the columns
    integrated flat (B, N, P: the mean's, then the window's and saturation's, zero where a star has none), ``unused``
    (B, P) the zero columns, each given a unit block in XᵀS⁻¹X, so nothing changes for them."""
    L = np.linalg.cholesky(S)
    logdet = 2 * np.sum(np.log(np.diagonal(L, axis1=1, axis2=2)), axis=1)
    Sinv = np.linalg.inv(S)
    U = np.einsum("bij,bjc->bic", Sinv, X)
    Q = np.einsum("bic,bid->bcd", X, U)
    P = X.shape[2]
    Q[:, np.arange(P), np.arange(P)] += unused
    Qi = np.linalg.inv(Q)
    Pi = Sinv - np.einsum("bic,bcd,bjd->bij", U, Qi, U)
    beta = np.einsum("bij,bj->bi", Pi, y)
    m = np.einsum("bi,bi->b", beta, y)
    return L, logdet + np.linalg.slogdet(Q)[1], Pi, beta, m


def _pass(x, names, chs, with_r, per_star=False):
    """−Σ log p and its gradient in x (θ's logs, then ln(ν − 2), logit w, ln c_o and, with the white spread, ln τ_W);
    with ``per_star``, each star's log p and gradient too (rows in the chunks' order) and what ``evaluate`` reads."""
    th, nu, w, c_out, tau = _unpack(x, names)
    p = len(names)
    spread = x.size > p + 3
    om, lpi = nodes(tau) if spread else nodes(0.0)
    xn = np.sqrt(2) * np.polynomial.hermite.hermgauss(NODES)[0] if spread else np.zeros(1)
    c = (nu - 2) / nu
    f, g = 0.0, np.zeros(x.size)
    rows = []
    for ch in chs:
        C, K = _cov_corr(th, ch, with_r)
        d = ch.n - ch.p
        LP, R, LD, MM, GK, GT = [], [], [], [], [], []
        for a, o in enumerate(om):
            S = C.copy()
            S[:, ch.diag, ch.diag] += o * K["wd"] * ch.v
            _, logdet, Pi, beta, m = _restricted(S, ch.X, ch.y, ch.unused)
            lp, r = star_loglike(logdet, m, d, nu, w, c_out)
            G = (1 - r) * (nu + d) / (nu * c + m) + r * (NU_OUT + d) / (NU_OUT * c_out + m)
            A = 0.5 * G[:, None, None] * _outer(beta) - 0.5 * Pi
            GK.append(np.column_stack([_dS_dot(k, A, th, ch, K) * (o if k in WHITE else 1.0) for k in names]))
            if spread:   # ∂ω_m/∂ln τ = ω_m τ (−τ + √2 x_m)
                GT.append(np.einsum("bii,bi->b", A, K["wd"] * ch.v) * o * tau * (xn[a] - tau))
            LP.append(lp)
            R.append(r)
            LD.append(logdet)
            MM.append(m)
        LP, R, LD, MM = np.array(LP), np.array(R), np.array(LD), np.array(MM)
        lpn = lpi[:, None] + LP
        lp = _logsumexp(lpn)
        rho = np.exp(lpn - lp)
        gk = np.einsum("mb,mbp->bp", rho, np.array(GK))

        def mixed(nu_, w_, c_, LD=LD, MM=MM, d=d):
            return _logsumexp(lpi[:, None] + np.array([star_loglike(LD[a], MM[a], d, nu_, w_, c_)[0]
                                                       for a in range(om.size)]))
        ge = np.zeros((ch.n.size, 3))
        for j in range(3):
            h = 1e-5
            xp, xm = x.copy(), x.copy()
            xp[p + j] += h
            xm[p + j] -= h
            _, nup, wp, cp, _ = _unpack(xp, names)
            _, num, wm, cm, _ = _unpack(xm, names)
            ge[:, j] = (mixed(nup, wp, cp) - mixed(num, wm, cm)) / (2 * h)
        cols = [gk, ge] + ([np.sum(rho * np.array(GT), axis=0)[:, None]] if spread else [])
        grad = np.column_stack(cols)
        f -= float(lp.sum())
        g -= grad.sum(axis=0)
        if per_star:
            lam = c * (nu + MM / c) / (nu + d - 2)
            rows.append({"index": ch.index, "lp": lp, "grad": grad, "n": ch.n, "p": ch.p, "r": np.sum(rho * R, axis=0),
                         "omega": rho.T @ om, "lam": np.sum(rho * lam, axis=0), "logdet": LD, "m": MM, "rho": rho})
    return (f, g, rows) if per_star else (f, g)


def _start(theta0: dict, names, nu0: float, w0: float, c0: float, tau0: float | None, held=()):
    """The start and bounds in x; a ``held`` quantity (a θ name, ``nu``, ``w``, ``c_out``, ``tau_w``) gets its start
    value, inside its bounds, as both bounds."""
    x, lo, hi = [], [], []
    for k in names:
        b = BOUNDS[k]
        v = theta0.get(k, 0.0) or 0.0
        v = float(np.clip(v, *b) if k in held else np.clip(v, b[0] * 10, b[1] / 2))
        x.append(np.log(v))
        lo.append(np.log(b[0]))
        hi.append(np.log(b[1]))
    extra = [np.log(max(nu0 - 2, 0.6)), np.log(w0 / (1 - w0)), np.log(c0)]
    bounds = list(EXTRA_BOUNDS)
    labels = list(names) + ["nu", "w", "c_out"]
    if tau0 is not None:
        extra.append(np.log(tau0))
        bounds.append(TAU_BOUNDS)
        labels.append("tau_w")
    x += extra
    lo += [b[0] for b in bounds]
    hi += [b[1] for b in bounds]
    unknown = set(held) - set(labels)
    if unknown:
        raise ValueError(f"held {sorted(unknown)}: not among {labels}")
    for i, k in enumerate(labels):
        if k in held:
            x[i] = float(np.clip(x[i], lo[i], hi[i]))
            lo[i] = hi[i] = x[i]
    return np.array(x), list(zip(lo, hi, strict=True))


def fit(stars: list, theta0: dict, with_r: bool | None = None, nu0: float = 10.0, w0: float = 0.01,
        c0: float = 100.0, maxiter: int = 500, errors: bool = True, white_spread: bool = False,
        tau0: float = 0.3, sat_kernel: bool = False, held=(), arm: str = "") -> dict:
    """The per-star fit (module docstring) of ``stars`` (dicts of sorted ``t``, ``y``, ``sigma``, ``fov``), started at
    ``theta0`` (the pair fit's); κ_r, ℓ_r free if ``with_r`` (default: ``theta0`` has κ_r > 0); each star's own white
    level ω_k (spread τ_W, started at ``tau0``) if ``white_spread``. Returns θ, ν, w, c_o, τ_W, their sandwich and
    Hessian errors (with ``errors``), the fit's state and each star's r_k and posterior mean ω_k. With ``sat_kernel``
    (v4), κ_s and ℓ_s free too (started at ``theta0``'s or ``SAT_START``); ``held`` names the quantities kept at their
    start (no errors for them). ``arm`` (v5, ``ARMS``): its terms free too, started at ``theta0``'s or ``V5_START``."""
    from scipy.optimize import minimize
    if with_r is None:
        with_r = bool(theta0.get("kappa_r", 0.0))
    if sat_kernel:
        theta0 = {**theta0, **{k: v for k, v in SAT_START.items() if not theta0.get("kappa_s", 0.0) > 0}}
    if arm and arm not in ARMS:
        raise ValueError(f"arm {arm!r}: not among {sorted(ARMS)}")
    extra = ARMS[arm] if arm else ()
    theta0 = {**theta0, **{k: V5_START[k] for k in extra if not theta0.get(k, 0.0) > 0}}
    names = FREE + (FREE_R if with_r else ()) + (FREE_S if sat_kernel else ()) + tuple(k for k in V5_TERMS if k in extra)
    chs = chunks(stars)
    x0, bounds = _start(theta0, names, nu0, w0, c0, tau0 if white_spread else None, held)
    res = minimize(lambda x: _pass(x, names, chs, with_r), x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": maxiter})
    th, nu, w, c_out, tau = _unpack(res.x, names)
    labels = list(names) + ["nu", "w", "c_out"] + (["tau_w"] if white_spread else [])
    out = {"theta": _complete(th, with_r, nu), "nu": nu, "w": w, "c_out": c_out, "tau_w": tau,
           "white_spread": white_spread, "nll": float(res.fun), "converged": bool(res.success),
           "iterations": int(res.nit), "evaluations": int(res.nfev), "stars": len(stars), "with_r": with_r,
           "free": labels, "held": list(held), "sat_kernel": sat_kernel, "arm": arm}
    at_bound = [bool(min(abs(v - lo), abs(v - hi)) < 1e-3) for v, (lo, hi) in zip(res.x, bounds, strict=True)]
    out["at_bound"] = {k: a for k, a in zip(labels, at_bound, strict=True)}
    _, _, rows = _pass(res.x, names, chs, with_r, per_star=True)
    r, om = np.empty(len(stars)), np.empty(len(stars))
    for row in rows:
        r[row["index"]], om[row["index"]] = row["r"], row["omega"]
    out["r_out"] = r.tolist()
    out["star_omega"] = om.tolist()
    if errors:
        out.update(_errors(res.x, names, chs, with_r, rows, labels, at_bound))
    return out


def _errors(x, names, chs, with_r, rows, labels, at_bound, h: float = 1e-3) -> dict:
    """The sandwich and Hessian-only errors of each fitted quantity (module docstring), parameters at a bound held."""
    free = [i for i, a in enumerate(at_bound) if not a]
    H = np.zeros((len(free), len(free)))
    for a, i in enumerate(free):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        H[:, a] = (_pass(xp, names, chs, with_r)[1][free] - _pass(xm, names, chs, with_r)[1][free]) / (2 * h)
    H = 0.5 * (H + H.T)
    Gs = np.concatenate([row["grad"] for row in rows])[:, free]
    J = Gs.T @ Gs
    Hi = np.linalg.pinv(H)
    sand = Hi @ J @ Hi
    th, nu, w, c_out, tau = _unpack(x, names)
    spread = x.size > len(names) + 3
    value = [th[k] for k in names] + [nu, w, c_out] + ([tau] if spread else [])
    # d value / d x: θ = e^x; ν = 2 + e^x; w = logistic(x); c_o = e^x; τ_W = e^x
    jac = [th[k] for k in names] + [nu - 2, w * (1 - w), c_out] + ([tau] if spread else [])
    err, err_h = {}, {}
    for a, i in enumerate(free):
        err[labels[i]] = float(jac[i] * np.sqrt(max(sand[a, a], 0.0)))
        err_h[labels[i]] = float(jac[i] * np.sqrt(max(Hi[a, a], 0.0)))
    for i in range(len(labels)):
        if i not in free:
            err[labels[i]] = err_h[labels[i]] = None
    return {"errors": err, "errors_hessian": err_h, "values": dict(zip(labels, value, strict=True))}


def _x_of(theta: dict, names, nu: float, w: float, c_out: float, tau: float = 0.0):
    return np.array([np.log(max(theta[k], 1e-300)) for k in names]
                    + [np.log(nu - 2), np.log(w / (1 - w)), np.log(c_out)] + ([np.log(tau)] if tau > 0 else []))


def _draw_scales(rng, shape, nu: float, w: float, c_out: float):
    """λ under the two classes (Inv-Gamma(a, a) = a/Gamma(a, 1))."""
    c = (nu - 2) / nu
    o = rng.random(shape) < w
    core = c * (nu / 2) / rng.gamma(nu / 2, size=shape)
    out = c_out * (NU_OUT / 2) / rng.gamma(NU_OUT / 2, size=shape)
    return np.where(o, out, core), o


def _mc_pit(chs, th, nu, w, c_out, tau, with_r, lp_obs, rng, draws: int):
    """Each star's u_k = P(log p(y') ≥ log p(y_k)), y' drawn from the model at its epochs (module docstring)."""
    om, lpi = nodes(tau)
    pit = np.empty(lp_obs.size)
    for ch in chs:
        C, K = _cov_corr(th, ch, with_r)
        B, N = ch.v.shape
        d = (ch.n - ch.p)[:, None]
        pick = rng.choice(om.size, size=(B, draws), p=np.exp(lpi))
        lam, _ = _draw_scales(rng, (B, draws), nu, w, c_out)
        z = rng.standard_normal((B, draws, N))
        Pis, LDs = [], []
        Y = np.zeros((B, draws, N))
        for a, o in enumerate(om):
            S = C.copy()
            S[:, ch.diag, ch.diag] += o * K["wd"] * ch.v
            L, logdet, Pi, _, _ = _restricted(S, ch.X, ch.y, ch.unused)
            Pis.append(Pi)
            LDs.append(logdet)
            Ya = np.matmul(z, np.transpose(L, (0, 2, 1)))
            Y = np.where((pick == a)[:, :, None], Ya, Y)
        Y = Y * np.sqrt(lam)[:, :, None] * ch.v[:, None, :]
        lps = []
        for a in range(om.size):
            M = np.sum(np.matmul(Y, Pis[a]) * Y, axis=2)
            lps.append(lpi[a] + star_loglike(LDs[a][:, None], M, d, nu, w, c_out)[0])
        lp_draw = _logsumexp(np.array(lps))
        pit[ch.index] = np.mean(lp_draw >= lp_obs[ch.index][:, None], axis=1)
    return pit


def evaluate(stars: list, theta: dict, nu: float, w: float, c_out: float, rng, per_bin: int = 40,
             with_r: bool | None = None, tau_w: float = 0.0, draws: int = PIT_DRAWS) -> dict:
    """Held-out stars under a fit (module docstring): each star's log p, r_k, λ̄_k, ω̄_k and u_k (analytic with one
    white level, by ``draws`` draws with τ_W > 0), and its pairs' z by lag (``noise_parts.LAG_EDGES``) at λ = 1 and at
    λ̄_k (white terms at ω̄_k) over the core stars (r_k < ½)."""
    from scipy.stats import f as fdist
    if with_r is None:
        with_r = bool(theta.get("kappa_r", 0.0))
    names = names_for(theta, with_r)
    chs = chunks(stars)
    _, _, rows = _pass(_x_of(theta, names, nu, w, c_out, tau_w), names, chs, with_r, per_star=True)
    K = len(stars)
    lp, r, n, lam, om, ncol = (np.empty(K) for _ in range(6))
    m = np.empty(K)
    for row in rows:
        i = row["index"]
        lp[i], r[i], n[i], lam[i], om[i] = row["lp"], row["r"], row["n"], row["lam"], row["omega"]
        ncol[i] = row["p"]
        m[i] = np.sum(row["rho"] * row["m"], axis=0)
    c = (nu - 2) / nu
    d = n - ncol
    if tau_w > 0:
        pit = _mc_pit(chs, {k: theta[k] for k in names}, nu, w, c_out, tau_w, with_r, lp, rng, draws)
    else:
        pit = (1 - w) * fdist.cdf(m / (d * c), d, nu) + w * fdist.cdf(m / (d * c_out), d, NU_OUT)
    full = _complete(theta, with_r, nu)
    edges = np.asarray(npt.LAG_EDGES)
    zs = {"one": [], "lam_post": []}
    lags, dpsi = [], []
    extra = full.get("kappa_s", 0.0) > 0 or any(full.get(k, 0.0) > 0 for k in ("kappa_v", "ell_d", "tau_psi"))
    for k, s in enumerate(stars):
        if r[k] >= 0.5:
            continue
        has_psi = s.get("psi") is not None
        before = copy.deepcopy(rng) if (extra or has_psi) else None   # the same pairs again, for their epochs
        P = npt.star_pairs_v3(np.asarray(s["t"]), _columns_corrected(s), np.asarray(s["sigma"]), rng,
                              per_bin=per_bin, fov=np.asarray(s["fov"]))
        th_k = full
        if full.get("slope_w", 0.0) > 0:               # v5: the star's own κ_W(c_k)
            th_k = {**full, "kappa_w": full["kappa_w"] * full["slope_w"] ** (s.get("bp_rp", COLOUR_REF) - COLOUR_REF)}
        V_extra = 0.0
        if before is not None:
            a, b = _pair_indices(s, before, per_bin)
            if extra:
                Kx = _extra_kernel(s, full)
                V_extra = Kx[a, a] + Kx[b, b] - 2 * Kx[a, b]
            if has_psi:
                ps_ = np.asarray(s["psi"], float)
                dd = np.abs(np.rad2deg(ps_[a] - ps_[b])) % 180
                dpsi.append(np.minimum(dd, 180 - dd))
        elif any(s.get("psi") is not None for s in stars):
            raise ValueError("some stars have scan angles and some not")
        V = npt.pair_variance(th_k, P) + V_extra
        zs["one"].append(P["d"] / np.sqrt(V))
        if tau_w > 0:
            V = npt.pair_variance({**th_k, "s": th_k["s"] * om[k], "j": th_k["j"] * np.sqrt(om[k]),
                                   "white_big": th_k["white_big"] * np.sqrt(om[k])}, P) + V_extra
        zs["lam_post"].append(P["d"] / np.sqrt(lam[k] * V))
        lags.append(P["lag"])
    lb = np.digitize(np.concatenate(lags), edges) - 1 if lags else np.array([], int)
    psi_split = None
    if dpsi:                                           # v5: the stt03 test on the held-out pairs (``PSI_SPLIT``)
        z, dp, lg = np.concatenate(zs["lam_post"]), np.concatenate(dpsi), np.concatenate(lags)
        far = lg >= PSI_SPLIT["min_lag"]
        mt, cr = far & (dp < PSI_SPLIT["matched"]), far & (dp > PSI_SPLIT["crossed"])
        psi_split = {**PSI_SPLIT, "matched_var_z": float(np.var(z[mt])) if mt.sum() >= 50 else None,
                     "crossed_var_z": float(np.var(z[cr])) if cr.sum() >= 50 else None,
                     "matched_pairs": int(mt.sum()), "crossed_pairs": int(cr.sum())}
    by_lag = {}
    for name, z in zs.items():
        z = np.concatenate(z) if z else np.array([])
        cells = [z[lb == j] for j in range(len(edges) - 1)]
        by_lag[name] = {"var_z": [float(np.var(cc)) if cc.size >= 50 else None for cc in cells],
                        "above3": [float(np.mean(np.abs(cc) > 3)) if cc.size >= 50 else None for cc in cells],
                        "pairs": [int(cc.size) for cc in cells]}
    hist = np.histogram(pit, bins=10, range=(0, 1))[0]
    u = np.sort(pit)
    ks = float(np.max(np.maximum(np.arange(1, K + 1) / K - u, u - np.arange(K) / K))) if K else None
    return {"stars": K, "loglike": float(lp.sum()), "loglike_per_star": float(lp.mean()) if K else None,
            "outliers": float(np.mean(r >= 0.5)) if K else None, "pit_deciles": hist.tolist(), "ks": ks,
            "ks_critical_5pc": float(1.36 / np.sqrt(K)) if K else None, "lag_edges": list(npt.LAG_EDGES),
            "by_lag": by_lag, "psi_split": psi_split, "star_lp": lp.tolist(), "star_r": r.tolist(), "star_m": m.tolist(),
            "star_n": n.astype(int).tolist(), "star_lam_post": lam.tolist(), "star_omega": om.tolist(),
            "star_pit": pit.tolist()}


def _pair_indices(star: dict, rng, per_bin: int) -> tuple[np.ndarray, np.ndarray]:
    """The epochs a, b of the pairs ``noise_parts.star_pairs_v3`` draws for ``star`` from a generator in ``rng``'s
    state, read back exactly by drawing the same pairs of the epochs' indices i and of i² (b − a and b² − a² give
    a + b)."""
    t, sig, fov = np.asarray(star["t"], float), np.asarray(star["sigma"], float), np.asarray(star["fov"])
    i = np.arange(t.size, dtype=float)
    r2 = copy.deepcopy(rng)
    d1 = npt.star_pairs_v3(t, i, sig, rng, per_bin=per_bin, fov=fov)["d"]
    total = npt.star_pairs_v3(t, i ** 2, sig, r2, per_bin=per_bin, fov=fov)["d"] / d1
    return np.rint((total - d1) / 2).astype(int), np.rint((total + d1) / 2).astype(int)


def _extra_kernel(star: dict, theta: dict) -> np.ndarray:
    """The covariance of ``star``'s epochs from the terms beyond v5's pair variance (module docstring, v4 and v5):
    K_sat + K_v + K_d + K_ψ, the white part and the rest left out, for the held-out pairs' variance."""
    th = {k: theta[k] for k in ("kappa_s", "ell_s", *V5_TERMS) if theta.get(k, 0.0) > 0}
    th.pop("slope_w", None)
    if "ell_d" in th:
        th.setdefault("kappa_d", 0.0)
        th.setdefault("kappa_df", 0.0)
    ch = Chunk([star], [0])
    k = len(star["t"])
    S = np.zeros((1, ch.v.shape[1], ch.v.shape[1]))
    if "ell_s" in th:
        S = S + th["kappa_s"] ** 2 * _outer(ch.fs) * np.exp(-ch.tau / th["ell_s"])
    if "kappa_v" in th:
        S = S + th["kappa_v"] ** 2 * ch.visit
    if "ell_d" in th:
        S = S + (th["kappa_d"] ** 2 + th["kappa_df"] ** 2 * ch.same) * np.exp(-ch.tau / th["ell_d"])
    if "tau_psi" in th:
        S = S + th["tau_psi"] ** 2 * ch.psi
    return S[0, :k, :k]


def projections(stars: list, theta: dict, nu: float, with_r: bool | None = None):
    """Each star's restricted projection under θ at one white level and λ = 1 (module docstring): yields
    (index, Π_k, β_k = Π_k y_k, M_k, d_k), padding cut off; for tests against the noise model (``periodic_stars``)."""
    if with_r is None:
        with_r = bool(theta.get("kappa_r", 0.0))
    th = _complete(theta, with_r, nu)
    for ch in chunks(stars):
        S, _ = _cov(th, ch, with_r)
        _, _, Pi, beta, m = _restricted(S, ch.X, ch.y, ch.unused)
        for a, i in enumerate(ch.index):
            k = int(ch.n[a])
            yield int(i), Pi[a, :k, :k], beta[a, :k], float(m[a]), float(ch.n[a] - ch.p[a])


def _columns_corrected(star: dict) -> np.ndarray:
    """y with the window's offset (v2) and the saturation shape's amplitude (v3) taken out where the star has them
    (``Chunk``'s rule), by weighted least squares on [1, g, f] (weights 1/σ²), for the pairs' z, whose variance has no
    term for either."""
    y = np.asarray(star["y"], float)
    ch = Chunk([star], [0])
    k = y.size
    X = ch.X[0, :k][:, ~ch.unused[0]]
    if X.shape[1] == 1:
        return y
    wt = 1.0 / np.asarray(star["sigma"], float) ** 2
    coef = np.linalg.lstsq(X * np.sqrt(wt)[:, None], y * np.sqrt(wt), rcond=None)[0]
    return y - X[:, 1:] @ coef[1:]


def simulate(stars: list, theta: dict, nu: float, w: float, c_out: float, rng, with_r: bool | None = None,
             tau_w: float = 0.0) -> list:
    """The stars' epochs redrawn under the model (module docstring) at their own times, errors and fields; each
    record gains ``outlier`` (its class), ``lam`` (its scale) and ``omega`` (its white level, 1 if τ_W = 0)."""
    from scipy.stats import invgamma
    if with_r is None:
        with_r = bool(theta.get("kappa_r", 0.0))
    out = [dict(s) for s in stars]
    c = (nu - 2) / nu
    for ch in chunks(stars):
        om = (np.exp(-tau_w ** 2 / 2 + tau_w * rng.standard_normal(ch.n.size)) if tau_w > 0
              else np.ones(ch.n.size))
        S, _ = _cov(theta, ch, with_r, omega=om)
        L = np.linalg.cholesky(S)
        for a, i in enumerate(ch.index):
            k = int(ch.n[a])
            o = bool(rng.random() < w)
            lam = (c_out * invgamma.rvs(NU_OUT / 2, scale=NU_OUT / 2, random_state=rng) if o
                   else c * invgamma.rvs(nu / 2, scale=nu / 2, random_state=rng))
            y = np.sqrt(lam) * (L[a, :k, :k] @ rng.standard_normal(k))
            out[i] = {**stars[i], "y": y - y.mean(), "outlier": o, "lam": float(lam), "omega": float(om[a])}
    return out
