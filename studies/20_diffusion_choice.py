"""
Study 20: which diffusion makes the score head's probability-flow ODE accurate in few steps (M10.4; lab notebook A21).

Stage A of the SDE comparison, on the laptop, with targets whose densities are exact. One conditional head learns a
family p(φ | z) in three dimensions shaped like our posteriors (z says which member):

  gauss    N(m, diag s²), with widths s = w (10, 1, 3), capped at 0.5: broad in amplitude, narrow in frequency
  alias    two such modes separated along the frequency axis (δ from 0.05 to 0.3), weights a and 1 − a
  edge     the amplitude cut at the prior edge φ₀ = −1, the centre within a couple of widths of it
  banana   φ₂ bent by the amplitude, φ₂ = m₂ + s₂ (ξ₂ + β (ξ₀² − 1)): the A–Q banana

with log₁₀ w uniform on [−3, −0.5] (the narrowest, 10⁻³, is a frequency posterior at high signal-to-noise).

  models     for each SDE (VE, VP, cosine, straight, TSVE) × how training draws t (uniform in t, in log-SNR): a head
             (width 128, 4 blocks) trained by denoising score matching, conditioned on t (Fourier features of t/T);
             and for each SDE (t drawn uniformly) a head conditioned on λ instead (``HeadConfig.conditioning``), the
             comparison of what the head is told. Every SDE's smallest noise level is set to
             the same σ₀ = 10⁻⁴, a tenth of the narrowest width, so they are compared on equal terms.
  evaluate   on 24 fixed conditions (4 kinds × 6 widths), against exact samples and densities:
               samples, probability-flow ODE, steps uniform in log-SNR, N = 8, 16, 32, 64, and uniform in t at N = 32;
               the reverse SDE at N = 256: mean and spread errors and a sliced Wasserstein distance, all in units
               of the true widths; the alias weights; the mass leaking past the edge;
               densities: log q − log p at exact points (median and spread), and the effective sample size of the
               importance weights p/q at the model's own samples, per N;
               the straightness of the ODE paths (chord / length).

Cache: data/diffusion_choice.pkl, one entry per model, so an interrupted run resumes (--rerun starts over; --quick:
a few hundred training steps and no cache, to check that it runs). Figures k04 (sample error and efficiency against width, told t or λ) and k01 (each SDE's samples on each kind),
k02 (errors against N), k03 (errors against width at N = 32); the tables ``notes/tables/diffusion_choice.tex`` and
``diffusion_sdes.tex`` (the five SDEs as compared) and ``diffusion_conditioning.tex`` (told t or λ) and ``diffusion_training.tex`` with figure k05 (t or λ drawn in training, by
width), and ``diffusion_lognormal.tex`` with figure k06 (the measured efficiency against the density error, with the
log-normal prediction e^{−s²}); the numbers ``df…``, with an estimate of how narrow the real
posteriors get (``real_case_numbers``).

Usage: ``python studies/20_diffusion_choice.py`` (about an hour on a laptop: 10 models, a few minutes each).
"""
from __future__ import annotations

import pickle
import sys
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import study_support as support

from gaia_asteroseismology.amortized.benchmarks import (
    KINDS,
    LOG_WIDTH,
    PLANES,
    SIGMA_ZERO,
    WIDTHS,
    Z_DIM,
    D,
    condition_vector,
    density_metrics,
    draw_conditions,
    ess_fraction,
    exact_samples,
    log_target,
    matched,
    sample_metrics,
    sample_targets,
    test_conditions,
)
from gaia_asteroseismology.amortized.score import (
    EnergyHead,
    HeadConfig,
    score_matching_loss,
)
from gaia_asteroseismology.amortized.sde import SDES
from gaia_asteroseismology.amortized.solvers import (
    log_prob,
    probability_flow,
    sample_ode,
    sample_sde,
    time_grid,
)

F32 = jnp.float32
CACHE = support.DATA / "diffusion_choice.pkl"
QUICK = "--quick" in sys.argv

# the targets

# the models
CONDITIONINGS = ("time", "log_snr")     # what the head is told: t (the SDE comparison) or λ
TIME_SAMPLING = ("time", "log_snr")
SEEDS = (0,)
WIDTH, BLOCKS = 128, 4
STEPS = 300 if QUICK else 8000
BATCH, LR, WARMUP, CLIP, EMA = 256, 1e-3, 200, 1.0, 0.999

# the evaluation
GALLERY_WIDTH = -1.5
N_STEPS = (8, 16, 32) if QUICK else (8, 16, 32, 64)
N_REFERENCE = 32
SDE_STEPS = 64 if QUICK else 256
N_SAMPLES, N_DENSITY, N_PROJECTIONS = 1000, 200, 64

NAMES = {"ve": "VE", "vp": "VP", "cosine": "cosine", "straight": "straight", "tsve": "TSVE"}
SDE_COLORS = dict(zip(SDES, support.COLORS))


# ---------------------------------------------------------------------------------------------------- targets

# ---------------------------------------------------------------------------------------------------- training

def _adam(params, grads, state, i, lr):
    m, v = state
    m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, grads)
    v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, v, grads)
    update = jax.tree.map(lambda m, v: -lr * (m / (1 - 0.9**i)) / (jnp.sqrt(v / (1 - 0.999**i)) + 1e-8), m, v)
    return eqx.apply_updates(params, update), (m, v)


def learning_rate(i):
    warm = jnp.minimum(i / WARMUP, 1.0)
    progress = jnp.clip((i - WARMUP) / max(STEPS - WARMUP, 1), 0.0, 1.0)
    return LR * warm * (0.01 + 0.99 * 0.5 * (1 + jnp.cos(jnp.pi * progress)))


def train(name: str, time_sampling: str, seed: int, conditioning: str = "time"):
    """A head for the SDE ``name``, trained STEPS steps; the EMA of its weights, and the seconds it took."""
    config = HeadConfig(parameters=("amplitude", "frequency", "linewidth"), sde=matched(name), width=WIDTH,
                        blocks=BLOCKS, time_sampling=time_sampling, conditioning=conditioning)
    head = EnergyHead(config, Z_DIM, jax.random.PRNGKey(seed))
    params, static = eqx.partition(head, eqx.is_inexact_array)
    state = (jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params))
    ema = params

    @jax.jit
    def step(params, state, ema, key, i):
        k1, k2, k3 = jax.random.split(key, 3)
        cond = draw_conditions(k1, BATCH)
        phi = sample_targets(k2, *cond)
        loss, grads = jax.value_and_grad(lambda p: score_matching_loss(eqx.combine(p, static), phi,
                                                                       condition_vector(*cond), k3))(params)
        norm_ = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree.leaves(grads)))
        grads = jax.tree.map(lambda g: g * jnp.minimum(1.0, CLIP / (norm_ + 1e-12)), grads)
        params, state = _adam(params, grads, state, i, learning_rate(i))
        ema = jax.tree.map(lambda a, b: EMA * a + (1 - EMA) * b, ema, params)
        return params, state, ema, loss

    key = jax.random.PRNGKey(1000 + seed)
    start, losses = time.time(), []
    for i in range(1, STEPS + 1):
        key, k = jax.random.split(key)
        params, state, ema, loss = step(params, state, ema, k, jnp.asarray(i, F32))
        if i % 100 == 0:
            losses.append(float(loss))
    jax.block_until_ready(ema)
    return eqx.combine(ema, static), time.time() - start, np.array(losses)


# ---------------------------------------------------------------------------------------------------- evaluation

@eqx.filter_jit
def _samples_ode(head, Z, key, n, steps, grid):
    keys = jax.random.split(key, Z.shape[0])
    return jax.vmap(lambda z, k: sample_ode(head, z, k, n, steps, None, grid))(Z, keys)


@eqx.filter_jit
def _samples_sde(head, Z, key, n, steps):
    keys = jax.random.split(key, Z.shape[0])
    return jax.vmap(lambda z, k: sample_sde(head, z, k, n, steps, None, "log_snr"))(Z, keys)


@eqx.filter_jit
def _log_q(head, Z, X, steps, grid):
    return jax.vmap(lambda z, x: log_prob(head, x, z, steps, grid))(Z, X)


@eqx.filter_jit
def _straightness(head, Z, key, n, steps):
    """chord / path length of the probability-flow paths from noise to data, per condition (median over paths)."""
    sde = head.sde
    ts = time_grid(sde, steps, "log_snr")

    def one(z, k):
        v = jax.vmap(lambda x, t: probability_flow(head, x, t, z), in_axes=(0, None))

        def step(carry, pair):
            x, length = carry
            t0, t1 = pair
            dt = t1 - t0
            k1 = v(x, t0)
            new = x + dt * (k1 + v(x + dt * k1, t1)) / 2
            return (new, length + jnp.linalg.norm(new - x, axis=-1)), None

        x0 = sde.prior_sample(k, (n, D))
        (x1, length), _ = jax.lax.scan(step, (x0, jnp.zeros(n, F32)), (ts[:-1], ts[1:]))
        return jnp.median(jnp.linalg.norm(x1 - x0, axis=-1) / length)

    return jax.vmap(one)(Z, jax.random.split(key, Z.shape[0]))


def evaluate(head, conditions, exact):
    Z = condition_vector(*conditions)
    rng = np.random.default_rng(7)
    projections = rng.normal(size=(N_PROJECTIONS, D))
    projections /= np.linalg.norm(projections, axis=1, keepdims=True)
    lp_exact_points = exact[:, :N_DENSITY]
    lp_exact = np.asarray(jax.vmap(log_target)(jnp.asarray(lp_exact_points), *conditions))
    out = {"ode": {}, "density": {}, "ess": {}}
    for grid, steps_list in (("log_snr", N_STEPS), ("time", (N_REFERENCE,))):
        for n_steps in steps_list:
            x = np.asarray(_samples_ode(head, Z, jax.random.PRNGKey(n_steps), N_SAMPLES, n_steps, grid))
            out["ode"][grid, n_steps] = sample_metrics(x, exact, conditions, projections)
            if grid == "log_snr" and n_steps == N_REFERENCE:
                gallery = WIDTHS.index(GALLERY_WIDTH)
                out["gallery"] = x[gallery::len(WIDTHS)]
            lq = np.asarray(_log_q(head, Z, jnp.asarray(lp_exact_points), n_steps, grid))
            out["density"][grid, n_steps] = density_metrics(lq, lp_exact)
            own = jnp.asarray(x[:, :N_DENSITY])
            lq_own = np.asarray(_log_q(head, Z, own, n_steps, grid))
            lp_own = np.asarray(jax.vmap(log_target)(own, *conditions))
            out["ess"][grid, n_steps] = ess_fraction(lq_own, lp_own)
    x = np.asarray(_samples_sde(head, Z, jax.random.PRNGKey(99), N_SAMPLES, SDE_STEPS))
    out["sde"] = sample_metrics(x, exact, conditions, projections)
    out["straightness"] = np.asarray(_straightness(head, Z, jax.random.PRNGKey(5), N_DENSITY, 64))
    return out


def model_keys():
    """Every SDE × training draw of t, conditioned on t (the comparison of the SDEs); and every SDE with t drawn
    uniformly, conditioned on λ (the comparison of the conditionings)."""
    keys = [(n, sampling, seed, "time") for n in SDES for sampling in TIME_SAMPLING for seed in SEEDS]
    return keys + [(n, "time", seed, "log_snr") for n in SDES for seed in SEEDS]


def cache_key(name, sampling, seed, conditioning):
    return f"{name}/{sampling}/{seed}" + ("" if conditioning == "time" else "/lambda")


def run():
    results = pickle.loads(CACHE.read_bytes()) if CACHE.exists() and "--rerun" not in sys.argv and not QUICK else {}
    conditions = test_conditions()
    exact = exact_samples(conditions)
    for name, sampling, seed, conditioning in model_keys():
        key = cache_key(name, sampling, seed, conditioning)
        if key in results:
            continue
        head, seconds, losses = train(name, sampling, seed, conditioning)
        result = evaluate(head, conditions, exact)
        result.update({"seconds": seconds, "losses": losses, "epsilon": float(head.sde.epsilon)})
        results[key] = result
        print(f"{key:24s} trained in {seconds:6.0f} s; at N = {N_REFERENCE}: sliced "
              f"{np.median(result['ode']['log_snr', N_REFERENCE]['sliced']):.3f}, density scatter "
              f"{np.median(result['density']['log_snr', N_REFERENCE]['scatter']):.3f}, ESS "
              f"{np.median(result['ess']['log_snr', N_REFERENCE]):.2f}", flush=True)
        if not QUICK:
            CACHE.write_bytes(pickle.dumps(results))
    return results, conditions, exact


# ---------------------------------------------------------------------------------------------------- reports

def median_over_seeds(results, name, sampling, get, conditioning="time"):
    keys = [cache_key(name, sampling, s, conditioning) for s in SEEDS]
    vals = [get(results[k]) for k in keys if k in results]
    return np.median(np.stack(vals), 0)


BIG = {"font.size": 16, "axes.labelsize": 17, "axes.titlesize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14,
       "legend.fontsize": 14}
SHOWN = "time"          # the figures show heads trained uniform in t (the default); the table has both


def figure_gallery(results, conditions, exact):
    gallery = WIDTHS.index(GALLERY_WIDTH)
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(len(SDES), len(KINDS), figsize=(13, 2.9 * len(SDES)), sharex="col", sharey="col")
        for i, name in enumerate(SDES):
            x = results[f"{name}/{SHOWN}/{SEEDS[0]}"]["gallery"]
            for j, kind in enumerate(KINDS):
                a, b = PLANES[kind]
                ax = axes[i, j]
                ex = exact[j * len(WIDTHS) + gallery]
                ax.scatter(ex[:1000, a], ex[:1000, b], s=2, color="0.6", alpha=0.5, rasterized=True)
                ax.scatter(x[j, :1000, a], x[j, :1000, b], s=2, color=SDE_COLORS[name], alpha=0.6, rasterized=True)
                if kind == "edge":
                    ax.axvline(-1, color="k", lw=0.8)
                ax.tick_params(labelbottom=False, labelleft=False)
                if i == 0:
                    ax.set_title(kind)
                if j == 0:
                    ax.set_ylabel(NAMES[name])
        fig.tight_layout()
        fig.savefig(support.FIGURES / "k01_diffusion_gallery.pdf")
        plt.close(fig)


PANELS = [("sample error [widths]", lambda r, g, n: r["ode"][g, n]["sliced"], "log"),
          (r"density error [nat]", lambda r, g, n: r["density"][g, n]["scatter"], "log"),
          ("importance-sampling efficiency", lambda r, g, n: r["ess"][g, n], "linear")]


def figure_against_steps(results):
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, len(PANELS), figsize=(17, 5.2))
        for ax, (label, get, scale) in zip(axes, PANELS):
            for name in SDES:
                y = [np.median(median_over_seeds(results, name, SHOWN, lambda r, n=n, get=get: get(r, "log_snr", n)))
                     for n in N_STEPS]
                ax.plot(N_STEPS, y, "o-", color=SDE_COLORS[name], lw=2, label=NAMES[name])
            ax.set_xscale("log", base=2)
            ax.set_xticks(N_STEPS, [str(n) for n in N_STEPS])
            ax.set_yscale(scale)
            ax.set(xlabel="steps", title=label)
        axes[2].set_ylim(0, 1)
        axes[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "k02_diffusion_steps.pdf")
        plt.close(fig)


def figure_against_width(results):
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, len(PANELS), figsize=(17, 5.2))
        for ax, (label, get, scale) in zip(axes, PANELS):
            for name in SDES:
                per = median_over_seeds(results, name, SHOWN, lambda r, get=get: get(r, "log_snr", N_REFERENCE))
                y = np.median(per.reshape(len(KINDS), len(WIDTHS)), 0)
                ax.plot(10.0 ** np.array(WIDTHS), y, "o-", color=SDE_COLORS[name], lw=2, label=NAMES[name])
            ax.set_xscale("log")
            ax.set_yscale(scale)
            ax.set(xlabel="posterior width", title=label)
        axes[2].set_ylim(0, 1)
        axes[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "k03_diffusion_widths.pdf")
        plt.close(fig)


def summary_rows(results):
    rows = []
    for name in SDES:
        for sampling in TIME_SAMPLING:
            def med(get, name=name, sampling=sampling):
                return float(np.nanmedian(median_over_seeds(results, name, sampling, get)))
            rows.append({
                "name": name, "sampling": sampling,
                "seconds": med(lambda r: np.array(r["seconds"])),
                "sliced": med(lambda r: r["ode"]["log_snr", N_REFERENCE]["sliced"]),
                "sliced_time": med(lambda r: r["ode"]["time", N_REFERENCE]["sliced"]),
                "sliced_sde": med(lambda r: r["sde"]["sliced"]),
                "scatter": med(lambda r: r["density"]["log_snr", N_REFERENCE]["scatter"]),
                "bias": med(lambda r: r["density"]["log_snr", N_REFERENCE]["median"]),
                "ess": med(lambda r: r["ess"]["log_snr", N_REFERENCE]),
                "alias": med(lambda r: r["ode"]["log_snr", N_REFERENCE]["alias"]),
                "leak": med(lambda r: r["ode"]["log_snr", N_REFERENCE]["leak"]),
                "straight": med(lambda r: r["straightness"]),
                "scatter_by_n": [med(lambda r, n=n: r["density"]["log_snr", n]["scatter"]) for n in N_STEPS],
            })
    return rows


def table(rows):
    lines = [r"\begin{tabular}{l l r r r r r r r r r r}", r"\toprule",
             r"SDE & $t$ drawn & train [s] & SW & SW, $t$ grid & SW, SDE & scatter & bias & ESS & alias & leak "
             r"& straight \\", r"\midrule"]
    for r in rows:
        lines.append(f"{NAMES[r['name']]} & {'log-SNR' if r['sampling'] == 'log_snr' else '$t$'} & "
                     f"{r['seconds']:.0f} & {r['sliced']:.3f} & {r['sliced_time']:.3f} & {r['sliced_sde']:.3f} & "
                     f"{r['scatter']:.3f} & {r['bias']:+.3f} & {r['ess']:.2f} & {r['alias']:.3f} & "
                     f"{r['leak']:.3f} & {r['straight']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (support.TABLES / "diffusion_choice.tex").write_text("\n".join(lines) + "\n")


def conditioning_rows(results):
    """Each SDE conditioned on t and on λ (t drawn uniformly): overall at N = 32, and at the narrowest width."""
    rows = []
    for name in SDES:
        for conditioning in CONDITIONINGS:
            if cache_key(name, "time", SEEDS[0], conditioning) not in results:
                continue

            def get(f, conditioning=conditioning, name=name):
                return median_over_seeds(results, name, "time", f, conditioning)

            def narrow(f):
                return float(np.median(get(f).reshape(len(KINDS), len(WIDTHS)), 0)[0])

            rows.append({"name": name, "conditioning": conditioning,
                         "sliced": float(np.median(get(lambda r: r["ode"]["log_snr", N_REFERENCE]["sliced"]))),
                         "scatter": float(np.median(get(lambda r: r["density"]["log_snr", N_REFERENCE]["scatter"]))),
                         "ess": float(np.median(get(lambda r: r["ess"]["log_snr", N_REFERENCE]))),
                         "sliced_narrow": narrow(lambda r: r["ode"]["log_snr", N_REFERENCE]["sliced"]),
                         "scatter_narrow": narrow(lambda r: r["density"]["log_snr", N_REFERENCE]["scatter"]),
                         "ess_narrow": narrow(lambda r: r["ess"]["log_snr", N_REFERENCE])})
    return rows


def conditioning_table(rows):
    lines = [r"\begin{tabular}{l l r r r r r r}", r"\toprule",
             r"& & \multicolumn{3}{c}{all widths} & \multicolumn{3}{c}{width $10^{-3}$} \\",
             r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
             r"SDE & told & SW & scatter & ESS & SW & scatter & ESS \\", r"\midrule"]
    for r in rows:
        told = "$\\lambda$" if r["conditioning"] == "log_snr" else "$t$"
        lines.append(f"{NAMES[r['name']]} & {told} & {r['sliced']:.3f} & {r['scatter']:.3f} & {r['ess']:.2f} & "
                     f"{r['sliced_narrow']:.2f} & {r['scatter_narrow']:.2f} & {r['ess_narrow']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (support.TABLES / "diffusion_conditioning.tex").write_text("\n".join(lines) + "\n")


def figure_conditioning(results):
    """Sample error and importance-sampling efficiency against width, each SDE told t (dashed) or λ (solid)."""
    panels = [PANELS[0], PANELS[2]]
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
        for ax, (label, get, scale) in zip(axes, panels):
            for name in SDES:
                for conditioning, style in (("time", "--"), ("log_snr", "-")):
                    if cache_key(name, "time", SEEDS[0], conditioning) not in results:
                        continue
                    per = median_over_seeds(results, name, "time",
                                            lambda r, get=get: get(r, "log_snr", N_REFERENCE), conditioning)
                    y = np.median(per.reshape(len(KINDS), len(WIDTHS)), 0)
                    ax.plot(10.0 ** np.array(WIDTHS), y, style, marker="o", color=SDE_COLORS[name], lw=2,
                            label=NAMES[name] if conditioning == "log_snr" else None)
            ax.set_xscale("log")
            ax.set_yscale(scale)
            ax.set(xlabel="posterior width", title=label)
        axes[1].set_ylim(0, 1)
        axes[0].legend(frameon=False, title="solid: told $\\lambda$")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "k04_diffusion_conditioning.pdf")
        plt.close(fig)


def training_rows(results):
    """Each SDE trained with t drawn uniformly or λ drawn uniformly (conditioned on t), at N = 32: overall and at the
    two narrowest widths."""
    rows = []
    for name in SDES:
        for sampling in TIME_SAMPLING:
            def get(f, name=name, sampling=sampling):
                return median_over_seeds(results, name, sampling, f)

            def at(f, i):
                return float(np.median(get(f).reshape(len(KINDS), len(WIDTHS)), 0)[i])

            sliced = lambda r: r["ode"]["log_snr", N_REFERENCE]["sliced"]     # noqa: E731
            ess = lambda r: r["ess"]["log_snr", N_REFERENCE]                  # noqa: E731
            rows.append({"name": name, "sampling": sampling,
                         "sliced": float(np.median(get(sliced))), "ess": float(np.median(get(ess))),
                         "sliced_narrow": at(sliced, 0), "ess_narrow": at(ess, 0),
                         "sliced_next": at(sliced, 1), "ess_next": at(ess, 1)})
    return rows


def training_table(rows):
    lines = [r"\begin{tabular}{l l r r r r r r}", r"\toprule",
             r"& & \multicolumn{2}{c}{all widths} & \multicolumn{2}{c}{width $10^{-2.5}$} & "
             r"\multicolumn{2}{c}{width $10^{-3}$} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
             r"SDE & drawn & SW & ESS & SW & ESS & SW & ESS \\", r"\midrule"]
    for r in rows:
        drawn = "$\\lambda$" if r["sampling"] == "log_snr" else "$t$"
        lines.append(f"{NAMES[r['name']]} & {drawn} & {r['sliced']:.3f} & {r['ess']:.2f} & {r['sliced_next']:.2f} & "
                     f"{r['ess_next']:.2f} & {r['sliced_narrow']:.2f} & {r['ess_narrow']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (support.TABLES / "diffusion_training.tex").write_text("\n".join(lines) + "\n")


def figure_training(results):
    """Sample error and efficiency against width, each SDE trained with λ drawn uniformly (solid) or t (dashed)."""
    panels = [PANELS[0], PANELS[2]]
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
        for ax, (label, get, scale) in zip(axes, panels):
            for name in SDES:
                for sampling, style in (("time", "--"), ("log_snr", "-")):
                    per = median_over_seeds(results, name, sampling, lambda r, get=get: get(r, "log_snr", N_REFERENCE))
                    y = np.median(per.reshape(len(KINDS), len(WIDTHS)), 0)
                    ax.plot(10.0 ** np.array(WIDTHS), y, style, marker="o", color=SDE_COLORS[name], lw=2,
                            label=NAMES[name] if sampling == "log_snr" else None)
            ax.set_xscale("log")
            ax.set_yscale(scale)
            ax.set(xlabel="posterior width", title=label)
        axes[1].set_ylim(0, 1)
        axes[0].legend(frameon=False, title="solid: $\\lambda$ drawn")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "k05_diffusion_training.pdf")
        plt.close(fig)


LOGNORMAL_BINS = ((0.0, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 1.2), (1.2, 2.0))


def lognormal_points(results):
    """Every model × condition × N (log-SNR grid): the density error s (scatter of log q − log p at exact points) and
    the measured importance-sampling efficiency at the model's own samples."""
    s, e = [], []
    for r in results.values():
        for n in N_STEPS:
            s.append(np.asarray(r["density"]["log_snr", n]["scatter"]))
            e.append(np.asarray(r["ess"]["log_snr", n]))
    s, e = np.concatenate(s), np.concatenate(e)
    ok = np.isfinite(s) & np.isfinite(e)
    return s[ok], e[ok]


def lognormal_table(s, e):
    lines = [r"\begin{tabular}{l r r r r}", r"\toprule",
             r"density error $s$ [nat] & cases & $e^{-s^2}$ & measured & 16--84\% \\", r"\midrule"]
    for lo, hi in LOGNORMAL_BINS:
        m = (s >= lo) & (s < hi)
        lines.append(f"{lo:g}--{hi:g} & {m.sum()} & {np.median(np.exp(-s[m] ** 2)):.2f} & {np.median(e[m]):.2f} & "
                     f"{np.percentile(e[m], 16):.2f}--{np.percentile(e[m], 84):.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (support.TABLES / "diffusion_lognormal.tex").write_text("\n".join(lines) + "\n")


def figure_lognormal(s, e):
    """Measured efficiency against density error, with the log-normal prediction e^{−s²}."""
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        ax.scatter(s, e, s=8, color=support.COLORS[0], alpha=0.35, label="head × condition")
        grid = np.linspace(0, 2.2, 200)
        ax.plot(grid, np.exp(-grid**2), color="k", lw=2.5, label="log-normal, $e^{-s^2}$")
        ax.set(xlim=(0, 2.2), ylim=(0, 1), xlabel="density error $s$ [nat]", ylabel="efficiency")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "k06_diffusion_lognormal.pdf")
        plt.close(fig)


def numbers(rows, results):
    best = min(rows, key=lambda r: r["scatter"])
    good = [n for n, s in zip(N_STEPS, best["scatter_by_n"]) if s < 0.1]
    num = {
        "dfModels": str(len(results)),
        "dfSteps": f"{STEPS:,}".replace(",", "\\,"),
        "dfBatch": str(BATCH),
        "dfWidth": str(WIDTH),
        "dfConditions": str(len(KINDS) * len(WIDTHS)),
        "dfSigmaZero": support.sci(SIGMA_ZERO, 0),
        "dfWidthMin": f"{10 ** LOG_WIDTH[0]:g}",
        "dfReferenceSteps": str(N_REFERENCE),
        "dfSdeSteps": str(SDE_STEPS),
        "dfTrainSeconds": f"{np.median([r['seconds'] for r in rows]):.0f}",
        "dfBest": f"{NAMES[best['name']]}, trained uniform in {'log-SNR' if best['sampling'] == 'log_snr' else '$t$'}",
        "dfBestSliced": f"{best['sliced']:.3f}",
        "dfBestScatter": f"{best['scatter']:.3f}",
        "dfBestEss": f"{100 * best['ess']:.0f}",
        "dfBestStepsTenth": str(good[0]) if good else f"more than {N_STEPS[-1]}",
    }
    def per_width(name, get):
        per = median_over_seeds(results, name, SHOWN, get)
        return np.median(per.reshape(len(KINDS), len(WIDTHS)), 0)

    ess_narrow = [per_width(n, lambda r: r["ess"]["log_snr", N_REFERENCE])[0] for n in SDES]
    num["dfNarrowEssLow"] = f"{min(ess_narrow):.2f}"
    num["dfNarrowEssHigh"] = f"{max(ess_narrow):.2f}"
    num["dfTimeGridVp"] = f"{np.median(median_over_seeds(results, 'vp', SHOWN, lambda r: r['ode']['time', N_REFERENCE]['sliced'])):.0f}"
    num["dfTimeGridCosine"] = f"{np.median(median_over_seeds(results, 'cosine', SHOWN, lambda r: r['ode']['time', N_REFERENCE]['sliced'])):.0f}"
    straight = next(r for r in rows if r["name"] == "straight" and r["sampling"] == SHOWN)
    num["dfStraightScatterSixteen"] = f"{straight['scatter_by_n'][N_STEPS.index(16)]:.2f}"
    num["dfStraightScatter"] = f"{straight['scatter']:.2f}"
    num["dfStraightEss"] = f"{100 * straight['ess']:.0f}"
    num["dfStraightSliced"] = f"{straight['sliced']:.3f}"
    num.update(real_case_numbers())
    train = {(r["name"], r["sampling"]): r for r in training_rows(results)}
    for name, key in (("vp", "Vp"), ("straight", "Straight"), ("cosine", "Cosine"), ("ve", "Ve")):
        for sampling, skey in (("time", "TimeDrawn"), ("log_snr", "LambdaDrawn")):
            r = train[name, sampling]
            num[f"df{key}{skey}NarrowSliced"] = f"{r['sliced_narrow']:.2f}"
            num[f"df{key}{skey}NarrowEss"] = f"{r['ess_narrow']:.2f}"
    lam_drawn = [train[n, "log_snr"]["ess_narrow"] for n in ("vp", "cosine", "straight")]
    num["dfLambdaDrawnNarrowEssLow"] = f"{min(lam_drawn):.2f}"
    num["dfLambdaDrawnNarrowEssHigh"] = f"{max(lam_drawn):.2f}"
    by = {(r["name"], r["conditioning"]): r for r in conditioning_rows(results)}
    if ("straight", "log_snr") in by:
        lam, t = by["straight", "log_snr"], by["straight", "time"]
        num["dfLambdaStraightSliced"] = f"{lam['sliced']:.3f}"
        num["dfLambdaStraightScatter"] = f"{lam['scatter']:.2f}"
        num["dfLambdaStraightEss"] = f"{100 * lam['ess']:.0f}"
        num["dfLambdaStraightNarrowSliced"] = f"{lam['sliced_narrow']:.2f}"
        num["dfTimeStraightNarrowSliced"] = f"{t['sliced_narrow']:.2f}"
        num["dfLambdaStraightNarrowEss"] = f"{lam['ess_narrow']:.2f}"
        num["dfTimeStraightNarrowEss"] = f"{t['ess_narrow']:.2f}"
        lam_narrow = [by[n, "log_snr"]["ess_narrow"] for n in SDES if (n, "log_snr") in by]
        num["dfLambdaNarrowEssLow"] = f"{min(lam_narrow):.2f}"
        num["dfLambdaNarrowEssHigh"] = f"{max(lam_narrow):.2f}"
    ls, le = lognormal_points(results)
    num["dfLognormalCases"] = f"{len(ls):,}".replace(",", "\\,")
    num["dfLognormalCorrelation"] = f"{np.corrcoef(np.exp(-ls**2), le)[0, 1]:.2f}"
    for (lo, hi), key in zip(LOGNORMAL_BINS, ("A", "B", "C", "D", "E")):
        m = (ls >= lo) & (ls < hi)
        num[f"dfLognormal{key}Predicted"] = f"{np.median(np.exp(-ls[m] ** 2)):.2f}"
        num[f"dfLognormal{key}Measured"] = f"{np.median(le[m]):.2f}"
    support.replace_numbers("df", num)
    return num


def training_shares(sde, n=200_000):
    """Share of training with noise σ̃ = σ/μ below the data scale √v and below 10⁻³, t uniform; below √v, λ uniform."""
    t = jnp.linspace(sde.epsilon, sde.T, n + 2, dtype=F32)[1:-1]
    noise = np.exp(-np.asarray(sde.log_snr(t)))
    lo, hi = float(sde.log_snr(F32(sde.T))), float(sde.log_snr(F32(sde.epsilon)))
    return (float(np.mean(noise < sde.data_scale)), float(np.mean(noise < 1e-3)),
            (hi + np.log(sde.data_scale)) / (hi - lo))


def sde_table():
    """The five diffusions as compared (σ₀ matched): their schedules, endpoints and log-SNR range."""
    formulas = {
        "ve": (r"$1$", r"$\sigma_{\min}(\sigma_{\max}/\sigma_{\min})^{t}$",
               r"$\sigma_{\min}$, $\sigma_{\max}=5$"),
        "vp": (r"$e^{-B_t/2}$", r"$\sqrt{1-e^{-B_t}}$", r"$\beta_t$ linear, $0.1\to20$"),
        "cosine": (r"$\cos a(t+s)/\cos as$", r"$\sqrt{1-\mu_t^2}$", r"$s=0.008$, $a=\frac{\pi/2}{1+s}$"),
        "straight": (r"$1-t$", r"$t$", r"none"),
        "tsve": (r"$e^{-\beta(t-t_*)_+}$", r"$\mu_t\,\sigma_{\min}(\sigma_{\max}/\sigma_{\min})^{t}$",
                 r"$\sigma_{\max}=50$, $t_*=0.4$, $\beta=5$"),
    }
    lines = [r"\begin{tabular}{l c c l r r r r r r r}", r"\toprule",
             r"& & & & & & & & \multicolumn{3}{c}{training below $\tilde\sigma$} \\",
             r"\cmidrule(l){9-11}",
             r"SDE & $\mu_t$ & $\sigma_t$ & parameters & $\epsilon$ & $T$ & $\lambda_{\min}$ & $\mu_T$ "
             r"& $\sqrt v$, $t$ & $10^{-3}$, $t$ & $\sqrt v$, $\lambda$ \\",
             r"\midrule"]
    for name in SDES:
        sde = matched(name)
        mu, sigma, params = formulas[name]
        lam_min, mu_t = float(sde.log_snr(F32(sde.T))), float(sde.mu(F32(sde.T)))
        eps = "0" if sde.epsilon == 0 else support.sci(sde.epsilon, 1)
        share_v, share_narrow, share_v_lambda = training_shares(sde)
        lines.append(f"{NAMES[name]} & {mu} & {sigma} & {params} & {eps} & {sde.T:g} & {lam_min:.1f} & "
                     f"{mu_t:.3g} & {share_v:.2f} & {share_narrow:.4f} & {share_v_lambda:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (support.TABLES / "diffusion_sdes.tex").write_text("\n".join(lines) + "\n")


def real_case_numbers():
    """How narrow the real posteriors get, and what σ₀ and N that asks for (A21, choosing the hyperparameters).

    A coherent mode's frequency error, σ_ν = √6 / (π T √(2 Δχ²)) (the periodogram's, study 21), in the head's
    coordinate φ = (log₁₀ ν − m_ν) / h_ν, for DR4's ~2000 d baseline, Δχ² = 10³ and a 10 d period; σ₀ a tenth of it;
    and the steps that keep the straight path's log-SNR spacing of this study at that σ₀.
    """
    from gaia_asteroseismology.amortized.parameters import ParameterSpace
    baseline, chi2, period = 2000.0, 1e3, 10.0
    space = ParameterSpace.from_prior()
    h_nu = space.scales[space.names.index("frequency")]
    sigma_nu = np.sqrt(6) / (np.pi * baseline * np.sqrt(2 * chi2))
    width = sigma_nu * period / np.log(10) / h_nu
    sde = matched("straight")
    spacing = (float(sde.log_snr(F32(sde.epsilon))) - float(sde.log_snr(F32(sde.T)))) / N_REFERENCE
    real = matched("straight", width / 10)
    span = float(real.log_snr(F32(real.epsilon))) - float(real.log_snr(F32(real.T)))
    return {"dfRealWidth": support.sci(width, 0), "dfRealSigmaZero": support.sci(width / 10, 0),
            "dfLogSnrSpacing": f"{spacing:.2f}", "dfRealSteps": f"{int(np.ceil(span / spacing))}",
            "dfLambdaMax": f"{float(sde.log_snr(F32(sde.epsilon))):.1f}"}


def main():
    support.apply_style()
    sde_table()
    results, conditions, exact = run()
    if QUICK:
        print("quick run: no figures, table or numbers")
        return
    figure_gallery(results, conditions, exact)
    figure_against_steps(results)
    figure_against_width(results)
    rows = summary_rows(results)
    table(rows)
    figure_conditioning(results)
    figure_training(results)
    lognormal_table(*lognormal_points(results))
    figure_lognormal(*lognormal_points(results))
    training_table(training_rows(results))
    conditioning_table(conditioning_rows(results))
    for k, v in numbers(rows, results).items():
        print(f"{k:20s} {v}")


if __name__ == "__main__":
    main()
