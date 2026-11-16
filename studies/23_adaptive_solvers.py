"""
Study 23: is the solver what limits the narrowest posteriors? Adaptive and stiffness-aware steps for the probability-flow
ODE (M10.4; lab notebook A23).

Study 20 found the score head poor at widths of 10⁻³ under every SDE, with errors that stop falling at 32 steps for the
straight path and cosine but still fall at 64 for VE. This study separates the integration's error from the network's,
on the same exact targets (study 20's, imported), for three heads (VE, straight, cosine; conditioned on λ, the default;
trained with λ drawn uniformly, which study 20 shows is what the narrowest posteriors need), trained once and saved:

  fixed       Heun on a grid uniform in λ = log(μ/σ), N = 16 … 512 (the samplers of the package)
  embedded    adaptive steps in λ with error control, per sample: Heun–Euler 2(1) and Bogacki–Shampine 3(2); the local
              error is measured against tol × σ_t (the noise in x at the step's low-noise end, the scale on which the
              path has structure there); steps grow or shrink by 0.9 err^(−1/(p+1)), within [0.2, 5]×
  stiffness   Heun with Δλ = c / ρ, ρ the spectral radius of the drift's Jacobian in λ-time,
              |dt/dλ| (f I + ½ g² ∇²E), exact (a 3 × 3 Hessian of the energy); Δλ within [10⁻³, 1]
  reverse SDE Euler–Maruyama, N = 256 and 1024 (samples only)

Steps are chosen in λ and taken in t (the field of ``solvers.probability_flow``), as the package's samplers do. Every
ODE solver starts from the same noise, so each one's distance to the 512-step solution is its integration error alone
(in units of the true widths, RMS over coordinates, median over samples); the distance to exact samples (sliced
Wasserstein) is the total, network included. Densities (log q at exact points; importance-sampling efficiency at the
solver's own samples) use the same solver forwards, with the divergence carried along and the error controlled on x.
The cost is counted in network evaluations per sample (NFE; the stiffness solver also takes one Hessian per step, about
d evaluations more).

Caches: the heads in data/solver_heads/ (plain arrays, .npz), the results in data/adaptive_solvers.pkl (--rerun starts
over; --quick: short training, few settings, no cache). Figures o01 (integration and total error at the narrowest width
against NFE) and o02 (importance-sampling efficiency at the narrowest widths against NFE); the table
``notes/tables/adaptive_solvers.tex``; the numbers ``so…``.

Usage: ``python studies/23_adaptive_solvers.py`` (about half an hour on a laptop).
"""
from __future__ import annotations

import importlib.util
import pickle
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import study_support as support

from gaia_asteroseismology.amortized.score import (
    EnergyHead,
    HeadConfig,
)
from gaia_asteroseismology.amortized.solvers import (
    probability_flow,
    time_grid,
)

F32 = jnp.float32
QUICK = "--quick" in sys.argv
CACHE = support.DATA / "adaptive_solvers.pkl"
HEADS = support.DATA / "solver_heads"

_spec = importlib.util.spec_from_file_location("diffusion_choice", Path(__file__).parent / "20_diffusion_choice.py")
s20 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s20)

MODELS = ("ve", "straight", "cosine")
FIXED = (16, 32) if QUICK else (16, 32, 64, 128, 256, 512)
REFERENCE = 512 if not QUICK else 32
TOLERANCES = (3e-2,) if QUICK else (1e-1, 3e-2, 1e-2, 3e-3)
STIFFNESS = (0.5,) if QUICK else (1.0, 0.5, 0.25)
SDE_STEPS = (64,) if QUICK else (256, 1024)
N_SAMPLES, N_DENSITY = (200, 50) if QUICK else (1000, 200)
DLAM_INIT, DLAM_MIN, DLAM_MAX, MAX_ITER = 0.5, 1e-3, 1.0, 4000
NARROW = (0, 1)                     # indices of widths 10⁻³ and 10⁻²·⁵ in study 20's WIDTHS
TABLEAUS = {
    "heun_euler": {"c": (0.0, 1.0), "a": ((), (1.0,)), "b": (0.5, 0.5), "b_low": (1.0, 0.0), "order": 1},
    "bs3": {"c": (0.0, 0.5, 0.75, 1.0), "a": ((), (0.5,), (0.0, 0.75), (2 / 9, 1 / 3, 4 / 9)),
            "b": (2 / 9, 1 / 3, 4 / 9, 0.0), "b_low": (7 / 24, 0.25, 1 / 3, 0.125), "order": 2},
}
LABELS = {"fixed": "fixed grid", "heun_euler": "adaptive 2(1)", "bs3": "adaptive 3(2)", "stiffness": "stiffness"}
COLORS = dict(zip(LABELS, support.COLORS))
BIG = s20.BIG


# ---------------------------------------------------------------------------------------------------- heads

def head_path(name):
    return HEADS / f"{name}.npz"


def get_head(name):
    """Study 20's training for the SDE ``name`` (λ drawn uniformly, conditioned on λ), saved as plain arrays."""
    config = HeadConfig(parameters=("amplitude", "frequency", "linewidth"), sde=s20.matched(name), width=s20.WIDTH,
                        blocks=s20.BLOCKS, time_sampling="log_snr")
    template = EnergyHead(config, s20.Z_DIM, jax.random.PRNGKey(0))
    params, static = eqx.partition(template, eqx.is_inexact_array)
    leaves, treedef = jax.tree.flatten(params)
    path = head_path(name)
    if path.exists() and not QUICK and "--rerun" not in sys.argv:
        saved = np.load(path)
        return eqx.combine(jax.tree.unflatten(treedef, [jnp.asarray(saved[f"a{i}"]) for i in range(len(leaves))]),
                           static)
    head, seconds, _ = s20.train(name, "log_snr", 0, "log_snr")
    if not QUICK:
        HEADS.mkdir(exist_ok=True)
        trained = jax.tree.leaves(eqx.partition(head, eqx.is_inexact_array)[0])
        np.savez(path, **{f"a{i}": np.asarray(v) for i, v in enumerate(trained)})
    print(f"{name}: trained in {seconds:.0f} s", flush=True)
    return head


# ---------------------------------------------------------------------------------------------------- solvers

def _time_at(sde, lam):
    """t(λ), exact at the two ends."""
    lam_T, lam_eps = sde.log_snr(jnp.asarray(sde.T, F32)), sde.log_snr(jnp.asarray(sde.epsilon, F32))
    t = sde.time_at_log_snr(lam)
    return jnp.where(lam <= lam_T + 1e-6, sde.T, jnp.where(lam >= lam_eps - 1e-6, sde.epsilon, t)).astype(F32)


def _fields(head, z, density):
    sde, d = head.sde, len(head.config.parameters)

    def one(x, t):
        v = probability_flow(head, x, t, z)
        if not density:
            return v, jnp.zeros((), F32)
        return v, d * sde.f(t) + 0.5 * sde.g2(t) * jnp.trace(jax.hessian(head.energy)(x, t, z))

    return jax.vmap(one)


def fixed_solve(head, z, x0, steps, density=False):
    """Heun on the λ-uniform grid from x0, towards the data (sampling) or the noise (density)."""
    sde = head.sde
    ts = time_grid(sde, steps, "log_snr")
    if density:
        ts = ts[::-1]
    field = _fields(head, z, density)

    def step(carry, pair):
        x, acc = carry
        t0, t1 = pair
        h = t1 - t0
        k1, d1 = field(x, jnp.full(x.shape[0], t0))
        k2, d2 = field(x + h * k1, jnp.full(x.shape[0], t1))
        return (x + h * (k1 + k2) / 2, acc + h * (d1 + d2) / 2), None

    def step32(carry, pair):
        (x, acc), _ = step(carry, pair)
        return (x.astype(F32), acc.astype(F32)), None

    (x, acc), _ = jax.lax.scan(step32, (x0, jnp.zeros(x0.shape[0], F32)), (ts[:-1], ts[1:]))
    return x, acc, jnp.full(x0.shape[0], 2.0 * steps, F32)


def adaptive_solve(head, z, x0, tableau, tol, density=False):
    """An embedded Runge–Kutta pair with per-sample steps in λ (module docstring)."""
    sde, tab = head.sde, TABLEAUS[tableau]
    n = x0.shape[0]
    lam_T, lam_eps = sde.log_snr(jnp.asarray(sde.T, F32)), sde.log_snr(jnp.asarray(sde.epsilon, F32))
    start, end = (lam_eps, lam_T) if density else (lam_T, lam_eps)
    sign = jnp.sign(end - start)
    field = _fields(head, z, density)
    stages = len(tab["c"])

    def body(state):
        lam, dlam, x, acc, nfe, it = state
        done = jnp.abs(lam - end) < 1e-6
        lam1 = jnp.where(sign * (lam + sign * dlam - end) > 0, end, lam + sign * dlam)
        t0, t1 = _time_at(sde, lam), _time_at(sde, lam1)
        h = (t1 - t0)[:, None]
        ks, dks = [], []
        for i in range(stages):
            xi = x + h * sum((a * k for a, k in zip(tab["a"][i], ks)), jnp.zeros_like(x))
            k, dk = field(xi, t0 + tab["c"][i] * (t1 - t0))
            ks.append(k)
            dks.append(dk)
        x_high = x + h * sum(b * k for b, k in zip(tab["b"], ks))
        x_low = x + h * sum(b * k for b, k in zip(tab["b_low"], ks))
        acc_high = acc + (t1 - t0) * sum(b * k for b, k in zip(tab["b"], dks))
        scale = tol * jnp.minimum(sde.sigma(t0), sde.sigma(t1))[:, None]
        err = jnp.sqrt(jnp.mean(((x_high - x_low) / scale) ** 2, -1))
        used = jnp.abs(lam1 - lam)
        accept = ((err <= 1) | (used <= DLAM_MIN * 1.0001)) & ~done
        factor = jnp.clip(0.9 * jnp.maximum(err, 1e-10) ** (-1.0 / (tab["order"] + 1)), 0.2, 5.0)
        new = (jnp.where(accept, lam1, lam), jnp.where(done, dlam, jnp.clip(used * factor, DLAM_MIN, DLAM_MAX)),
               jnp.where(accept[:, None], x_high, x), jnp.where(accept, acc_high, acc), nfe + stages * (~done))
        return (*(a.astype(F32) for a in new), it + 1)

    def cond(state):
        lam, *_, it = state
        return jnp.any(jnp.abs(lam - end) >= 1e-6) & (it < MAX_ITER)

    init = (jnp.full(n, start, F32), jnp.full(n, DLAM_INIT, F32), x0, jnp.zeros(n, F32), jnp.zeros(n, F32),
            jnp.asarray(0))
    _, _, x, acc, nfe, _ = jax.lax.while_loop(cond, body, init)
    return x, acc, nfe


def stiffness_solve(head, z, x0, c, density=False):
    """Heun with Δλ = c / ρ, ρ the drift Jacobian's spectral radius in λ-time (module docstring)."""
    sde = head.sde
    n = x0.shape[0]
    lam_T, lam_eps = sde.log_snr(jnp.asarray(sde.T, F32)), sde.log_snr(jnp.asarray(sde.epsilon, F32))
    start, end = (lam_eps, lam_T) if density else (lam_T, lam_eps)
    sign = jnp.sign(end - start)
    field = _fields(head, z, density)
    d = x0.shape[1]

    def radius(x, t):
        hess = jax.hessian(head.energy)(x, t, z)
        jac = sde.f(t) * jnp.eye(d) + 0.5 * sde.g2(t) * hess
        rate = jnp.abs(jax.grad(sde.log_snr)(t))
        return jnp.max(jnp.abs(jnp.linalg.eigvalsh(jac))) / jnp.maximum(rate, 1e-12)

    def body(state):
        lam, x, acc, nfe, it = state
        done = jnp.abs(lam - end) < 1e-6
        t0 = _time_at(sde, lam)
        dlam = jnp.clip(c / jnp.maximum(jax.vmap(radius)(x, t0), 1e-6), DLAM_MIN, DLAM_MAX)
        lam1 = jnp.where(sign * (lam + sign * dlam - end) > 0, end, lam + sign * dlam)
        t1 = _time_at(sde, lam1)
        h = t1 - t0
        k1, d1 = field(x, t0)
        k2, d2 = field(x + h[:, None] * k1, t1)
        x_new = x + h[:, None] * (k1 + k2) / 2
        acc_new = acc + h * (d1 + d2) / 2
        new = (jnp.where(done, lam, lam1), jnp.where(done[:, None], x, x_new), jnp.where(done, acc, acc_new),
               nfe + 2 * (~done))
        return (*(a.astype(F32) for a in new), it + 1)

    def cond(state):
        lam, *_, it = state
        return jnp.any(jnp.abs(lam - end) >= 1e-6) & (it < MAX_ITER)

    init = (jnp.full(n, start, F32), x0, jnp.zeros(n, F32), jnp.zeros(n, F32), jnp.asarray(0))
    _, x, acc, nfe, _ = jax.lax.while_loop(cond, body, init)
    return x, acc, nfe


def solve(kind, setting, head, z, x0, density=False):
    if kind == "fixed":
        return fixed_solve(head, z, x0, setting, density)
    if kind == "stiffness":
        return stiffness_solve(head, z, x0, setting, density)
    return adaptive_solve(head, z, x0, kind, setting, density)


def settings():
    return ([("fixed", n) for n in FIXED] + [(k, tol) for k in ("heun_euler", "bs3") for tol in TOLERANCES]
            + [("stiffness", c) for c in STIFFNESS])


# ---------------------------------------------------------------------------------------------------- evaluation

def evaluate(head, conditions, exact):
    sde = head.sde
    Z = s20.condition_vector(*conditions)
    C, d = Z.shape[0], exact.shape[-1]
    x0 = sde.prior_sample(jax.random.PRNGKey(23), (C, N_SAMPLES, d))
    rng = np.random.default_rng(7)
    projections = rng.normal(size=(s20.N_PROJECTIONS, d))
    projections /= np.linalg.norm(projections, axis=1, keepdims=True)
    exact_points = jnp.asarray(exact[:, :N_DENSITY])
    lp_exact = np.asarray(jax.vmap(s20.log_target)(exact_points, *conditions))
    widths = exact.std(1)                                                          # (C, d)

    def run(kind, setting, X0, density):
        f = eqx.filter_jit(lambda h, Z, X0: jax.vmap(lambda z, x: solve(kind, setting, h, z, x, density))(Z, X0))
        return [np.asarray(a) for a in f(head, Z, X0)]

    reference, _, _ = run("fixed", REFERENCE, x0, False)
    out = {}
    for kind, setting in settings():
        x, _, nfe = run(kind, setting, x0, False)
        end_exact, div_exact, nfe_density = run(kind, setting, exact_points, True)
        lq_exact = div_exact + np.asarray(sde.prior_log_prob(jnp.asarray(end_exact)))
        own = jnp.asarray(x[:, :N_DENSITY])
        end_own, div_own, _ = run(kind, setting, own, True)
        lq_own = div_own + np.asarray(sde.prior_log_prob(jnp.asarray(end_own)))
        lp_own = np.asarray(jax.vmap(s20.log_target)(own, *conditions))
        integration = np.median(np.sqrt(np.mean(((x - reference) / widths[:, None, :]) ** 2, -1)), -1)
        out[kind, setting] = {
            "nfe": float(np.mean(nfe)), "nfe_density": float(np.mean(nfe_density)),
            "integration": integration,
            "sliced": s20.sample_metrics(x, exact, conditions, projections)["sliced"],
            "scatter": s20.density_metrics(lq_exact, lp_exact)["scatter"],
            "ess": s20.ess_fraction(lq_own, lp_own),
        }
        print(f"  {kind:10s} {setting:<8g} NFE {out[kind, setting]['nfe']:7.1f}  integration (10⁻³) "
              f"{np.median(integration.reshape(len(s20.KINDS), -1)[:, 0]):.3f}  ESS (10⁻³) "
              f"{np.median(out[kind, setting]['ess'].reshape(len(s20.KINDS), -1)[:, 0]):.2f}", flush=True)
    for steps in SDE_STEPS:
        x = np.asarray(s20._samples_sde(head, Z, jax.random.PRNGKey(99), N_SAMPLES, steps))
        out["sde", steps] = {"nfe": float(steps),
                             "sliced": s20.sample_metrics(x, exact, conditions, projections)["sliced"]}
    return out


def run():
    results = pickle.loads(CACHE.read_bytes()) if CACHE.exists() and "--rerun" not in sys.argv and not QUICK else {}
    conditions = s20.test_conditions()
    exact = s20.exact_samples(conditions)
    for name in MODELS:
        if name in results:
            continue
        print(name, flush=True)
        results[name] = evaluate(get_head(name), conditions, exact)
        if not QUICK:
            CACHE.write_bytes(pickle.dumps(results))
    return results


# ---------------------------------------------------------------------------------------------------- reports

def by_width(values, which=0):
    """The median over the four kinds at one width (study 20's WIDTHS index)."""
    return float(np.median(np.asarray(values).reshape(len(s20.KINDS), len(s20.WIDTHS))[:, which]))


def figure_errors(results):
    """Integration error and total error at width 10⁻³ against NFE, one panel per SDE."""
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(2, len(MODELS), figsize=(16, 9), sharex=True)
        for col, name in enumerate(MODELS):
            for kind in LABELS:
                pts = sorted((r["nfe"], by_width(r["integration"]), by_width(r["sliced"]))
                             for (k, _), r in results[name].items() if k == kind)
                if not pts:
                    continue
                nfe, integ, total = map(np.array, zip(*pts))
                axes[0, col].plot(nfe, integ, "o-", color=COLORS[kind], lw=2, label=LABELS[kind])
                axes[1, col].plot(nfe, total, "o-", color=COLORS[kind], lw=2)
            sde_pts = sorted((r["nfe"], by_width(r["sliced"])) for (k, _), r in results[name].items() if k == "sde")
            if sde_pts:
                axes[1, col].plot(*zip(*sde_pts), "s--", color="0.4", lw=2, label="reverse SDE")
            axes[0, col].set_title(s20.NAMES[name])
            for ax in axes[:, col]:
                ax.set(xscale="log", yscale="log")
            axes[1, col].set_xlabel("evaluations per sample")
        axes[0, 0].set_ylabel("integration error")
        axes[1, 0].set_ylabel("total error")
        axes[0, 0].legend(frameon=False, fontsize=13)
        axes[1, 0].legend(frameon=False, fontsize=13)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "o01_solver_errors.pdf")
        plt.close(fig)


def figure_efficiency(results):
    """Importance-sampling efficiency at widths 10⁻³ and 10⁻²·⁵ against NFE (densities by the same solver)."""
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, len(MODELS), figsize=(16, 5), sharey=True)
        for ax, name in zip(axes, MODELS):
            for kind in LABELS:
                for which, style in zip(NARROW, ("o-", "o:")):
                    pts = sorted((r["nfe_density"], by_width(r["ess"], which))
                                 for (k, _), r in results[name].items() if k == kind)
                    if pts:
                        ax.plot(*zip(*pts), style, color=COLORS[kind], lw=2,
                                label=LABELS[kind] if which == NARROW[0] else None)
            ax.set(xscale="log", title=s20.NAMES[name], xlabel="evaluations per point", ylim=(0, 1))
        axes[0].set_ylabel("efficiency")
        axes[0].legend(frameon=False, fontsize=13, title="solid $10^{-3}$, dotted $10^{-2.5}$")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "o02_solver_efficiency.pdf")
        plt.close(fig)


TABLE_SETTINGS = (("fixed", 32), ("fixed", 128), ("fixed", 512), ("heun_euler", 3e-2), ("heun_euler", 1e-2),
                  ("bs3", 1e-2), ("stiffness", 0.5))


def table(results):
    lines = [r"\begin{tabular}{l l r r r r r r}", r"\toprule",
             r"& & & \multicolumn{3}{c}{width $10^{-3}$} & \multicolumn{2}{c}{all widths} \\",
             r"\cmidrule(lr){4-6}\cmidrule(l){7-8}",
             r"SDE & solver & NFE & integration & SW & ESS & SW & scatter \\", r"\midrule"]
    for name in MODELS:
        for kind, setting in TABLE_SETTINGS:
            r = results[name].get((kind, setting))
            if r is None:
                continue
            label = f"{LABELS[kind]}, " + (f"$N={setting}$" if kind == "fixed" else
                                           f"$c={setting:g}$" if kind == "stiffness" else f"tol ${setting:g}$")
            lines.append(f"{s20.NAMES[name]} & {label} & {r['nfe']:.0f} & {by_width(r['integration']):.3f} & "
                         f"{by_width(r['sliced']):.2f} & {by_width(r['ess']):.2f} & "
                         f"{float(np.median(r['sliced'])):.3f} & {float(np.median(r['scatter'])):.2f} \\\\")
        lines.append(r"\midrule" if name != MODELS[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (support.TABLES / "adaptive_solvers.tex").write_text("\n".join(lines) + "\n")


def numbers(results):
    num = {"soReference": str(REFERENCE), "soSamples": str(N_SAMPLES),
           "soTolerances": ", ".join(f"{t:g}" for t in TOLERANCES)}
    for name, key in (("ve", "Ve"), ("straight", "Straight"), ("cosine", "Cosine")):
        r = results[name]
        f32, f512 = r["fixed", 32], r["fixed", FIXED[-1]]
        num[f"so{key}IntegrationThirtyTwo"] = f"{by_width(f32['integration']):.3f}"
        num[f"so{key}SlicedThirtyTwo"] = f"{by_width(f32['sliced']):.2f}"
        num[f"so{key}SlicedFinest"] = f"{by_width(f512['sliced']):.2f}"
        num[f"so{key}EssThirtyTwo"] = f"{by_width(f32['ess']):.2f}"
        num[f"so{key}EssFinest"] = f"{by_width(f512['ess']):.2f}"
        best = max((v for (k, _), v in r.items() if k in ("heun_euler", "bs3", "stiffness")),
                   key=lambda v: by_width(v["ess"]))
        num[f"so{key}EssAdaptiveBest"] = f"{by_width(best['ess']):.2f}"
        num[f"so{key}NfeAdaptiveBest"] = f"{best['nfe_density']:.0f}"
        he = r.get(("heun_euler", 1e-2))
        if he is not None:
            num[f"so{key}NfeHeunEuler"] = f"{he['nfe']:.0f}"
            num[f"so{key}IntegrationHeunEuler"] = f"{by_width(he['integration']):.3f}"
            num[f"so{key}EssHeunEuler"] = f"{by_width(he['ess']):.2f}"
        for c, ckey in ((0.5, ""), (0.25, "Fine")):
            st = r.get(("stiffness", c))
            if st is not None:
                num[f"so{key}NfeStiffness{ckey}"] = f"{st['nfe']:.0f}"
                num[f"so{key}IntegrationStiffness{ckey}"] = f"{by_width(st['integration']):.3f}"
        num[f"so{key}SlicedSde"] = f"{by_width(r['sde', SDE_STEPS[0]]['sliced']):.2f}"
        f64 = r["fixed", 64]
        num[f"so{key}IntegrationSixtyFour"] = f"{by_width(f64['integration']):.3f}"
        he = r.get(("heun_euler", 3e-2))
        if he is not None:
            num[f"so{key}NfeHeunEulerLoose"] = f"{he['nfe']:.0f}"
            num[f"so{key}IntegrationHeunEulerLoose"] = f"{by_width(he['integration']):.3f}"
    support.replace_numbers("so", num)
    return num


def main():
    support.apply_style()
    results = run()
    if QUICK:
        print("quick run: no figures, table or numbers")
        return
    figure_errors(results)
    figure_efficiency(results)
    table(results)
    for k, v in numbers(results).items():
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main()
