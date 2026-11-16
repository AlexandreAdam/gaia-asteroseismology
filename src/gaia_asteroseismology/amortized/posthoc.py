"""Post-hoc moving averages: the average of any width, built after training from saved snapshots (M10.4e; Karras,
Aittala, Lehtinen, Hellsten, Aila & Laine 2024, "Analyzing and improving the training dynamics of diffusion models",
Section 3 and Appendix C).

**The averages.** A power-law average at step t with exponent γ weighs the weights θ_τ of every earlier step by the
profile p(τ) = (γ + 1) τ^γ / t^{γ+1} on [0, t]; its relative width is σ_rel = √((γ + 1)/(γ + 3)) / (γ + 2)
(``trainer.power_gamma`` inverts it). Training saves snapshots θ̄_i, each an average of profile p_i (t_i, γ_i).

**The synthesis.** The average of profile p_r (t_r, γ_r) is approximated by a combination Σ_i x_i θ̄_i whose profile
Σ_i x_i p_i is closest to p_r in L²: the normal equations A x = b, with

    A_ij = ⟨p_i, p_j⟩,   b_i = ⟨p_i, p_r⟩,   ⟨p_a, p_b⟩ = (γ_a + 1)(γ_b + 1) (t_a/t_b)^{e} / ((γ_a + γ_b + 1) max(t_a, t_b)),
    e = γ_b if t_a < t_b else −γ_a,

under the constraint Σ_i x_i = 1 (every profile integrates to one, and so must the result: weights that do not sum to
one rescale the whole network, layer-norm scales included; unconstrained, a few snapshots give sums a few percent
off), solved by least squares on the bordered system [[A, 1], [1ᵀ, 0]] (``numpy.linalg.lstsq``), not by inversion: with many close snapshots A is nearly singular,
and a direct solve gives large weights of alternating sign whose sum, taken in float32 over millions of weights,
cancels to noise (the likely failure of ``score_models``' ``PostHocEMA`` on large networks). Here the condition number
of A, the largest |x_i| and the profile's relative L² error ‖Σ x_i p_i − p_r‖ / ‖p_r‖ are returned and checked, and
the sum is accumulated in float64, reading one snapshot at a time (memory: two copies of the model).

Only snapshots taken at or before t_r are used. A target that is one of the tracked averages at a snapshot step is
reproduced exactly (x = the indicator of that snapshot).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``sigma_rel``       σ_rel       the relative width of the average wanted
``step``            t_r         the step at which it is wanted (default: the last snapshot)
``weights``         x_i         the snapshots' coefficients
``condition``       κ(A)        the condition number of the Gram matrix
``profile_error``   —           ‖Σ x_i p_i − p_r‖ / ‖p_r‖
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A24, "The benchmark of the head", section "What is built";
the model book (notes/model), Chapter B11, "The score head", Table "The default training configuration".
"""
from __future__ import annotations

import warnings
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

from . import checkpoints as ck
from .trainer import power_gamma

MAX_WEIGHT = 1e3
MAX_PROFILE_ERROR = 0.05


def profile_dot(t_a, gamma_a, t_b, gamma_b):
    """⟨p_a, p_b⟩ of two power-law profiles (module docstring), broadcast; float64."""
    t_a, gamma_a, t_b, gamma_b = (np.asarray(v, np.float64) for v in (t_a, gamma_a, t_b, gamma_b))
    exponent = np.where(t_a < t_b, gamma_b, -gamma_a)
    return ((gamma_a + 1) * (gamma_b + 1) * (t_a / t_b) ** exponent
            / ((gamma_a + gamma_b + 1) * np.maximum(t_a, t_b)))


def solve_weights(steps, gammas, step, gamma) -> tuple[np.ndarray, dict]:
    """The coefficients x of the snapshots (steps t_i, exponents γ_i) for the target (t_r, γ_r), and diagnostics."""
    t, g = np.asarray(steps, np.float64)[:, None], np.asarray(gammas, np.float64)[:, None]
    gram = profile_dot(t, g, t.T, g.T)
    target = profile_dot(t[:, 0], g[:, 0], step, gamma)
    n = len(target)
    kkt = np.block([[gram, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    x = np.linalg.lstsq(kkt, np.append(target, 1.0), rcond=None)[0][:n]
    norm2 = float(profile_dot(step, gamma, step, gamma))
    residual2 = max(float(x @ gram @ x - 2 * x @ target + norm2), 0.0)
    info = {"condition": float(np.linalg.cond(gram)), "max_weight": float(np.abs(x).max()),
            "profile_error": float(np.sqrt(residual2 / norm2)), "n_snapshots": len(x)}
    return x, info


def synthesize(path, sigma_rel: float, step: int | None = None, lengths=None, model=None, check: bool = True):
    """The average of relative width ``sigma_rel`` at ``step`` (default: the last snapshot), from the snapshots in
    ``path`` (those of relative widths ``lengths``, default all). Returns (model, info): info holds the step, the
    weights and the diagnostics. ``model`` is the skeleton the snapshots are read into (default: rebuilt from
    ``hyperparameters.json``). With ``check``, a profile error above 5% or a weight above 10³ raises; above 1%, warns."""
    if not 0 < sigma_rel < 0.28:
        raise ValueError("sigma_rel must be in (0, 0.28)")
    found = ck.snapshots(path)
    if lengths is not None:
        found = [f for f in found if any(abs(f[1] - r) < 5e-4 for r in lengths)]
    if not found:
        raise FileNotFoundError(f"no post-hoc snapshots in {path}")
    step = max(f[0] for f in found) if step is None else int(step)
    found = [f for f in found if f[0] <= step]
    x, info = solve_weights([f[0] for f in found], [power_gamma(f[1]) for f in found], step, power_gamma(sigma_rel))
    info.update(step=step, sigma_rel=sigma_rel, weights=x.tolist(),
                snapshots=[(f[0], f[1]) for f in found])
    if check and (info["profile_error"] > MAX_PROFILE_ERROR or info["max_weight"] > MAX_WEIGHT):
        raise ValueError(f"post-hoc average σ_rel = {sigma_rel} at step {step} is not representable by these "
                         f"snapshots: profile error {info['profile_error']:.3g}, largest weight "
                         f"{info['max_weight']:.3g}, condition {info['condition']:.3g}")
    if check and info["profile_error"] > 0.01:
        warnings.warn(f"post-hoc profile error {info['profile_error']:.3g}", stacklevel=2)

    skeleton = model if model is not None else ck.build_model(ck.load_hyperparameters(path))
    params, static = eqx.partition(skeleton, eqx.is_inexact_array)
    total = None
    for xi, (_, _, file) in zip(x, found, strict=True):
        if xi == 0.0:
            continue
        leaves = jax.tree.leaves(eqx.filter(eqx.tree_deserialise_leaves(file, skeleton), eqx.is_inexact_array))
        term = [xi * np.asarray(a, np.float64) for a in leaves]
        total = term if total is None else [u + v for u, v in zip(total, term, strict=True)]
    treedef = jax.tree.structure(params)
    dtypes = [a.dtype for a in jax.tree.leaves(params)]
    averaged = jax.tree.unflatten(treedef, [np.asarray(a, d) for a, d in zip(total, dtypes, strict=True)])
    return eqx.combine(averaged, static), info


def export_posthoc(path, file, sigma_rel: float, step: int | None = None, lengths=None) -> Path:
    """Write the post-hoc average of ``sigma_rel`` as one portable file (``checkpoints.write_portable``)."""
    model, info = synthesize(path, sigma_rel, step, lengths)
    path = Path(path)
    header = {"hyperparameters": ck.load_hyperparameters(path),
              "source": {"directory": path.name, "posthoc": {k: info[k] for k in
                                                             ("sigma_rel", "step", "profile_error", "condition",
                                                              "max_weight", "n_snapshots")}},
              "script_params": ck.load_hyperparameters(path, ck.SCRIPT_PARAMS)
              if (path / f"{ck.SCRIPT_PARAMS}.json").exists() else None}
    return ck.write_portable(file, model, header)
