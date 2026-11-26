"""
Study 68: the guided sampler on toys with exact answers (T1.15 (c′.1); lab notebook A53, "The toys").

A stand-in network whose posterior is a Gaussian mixture in the network's coordinates of ν_c and of the large separation,
(φ_ν, φ_n), its noised score exact at every noise level (``guided_flow.MixtureScore``), tilted by a narrow population
Gaussian in (log₁₀ ν_c, log₁₀ Δν) divided by the training prior (``population_guidance.log_ratio``, exact). The target,
p(φ | D) r(φ), and its normalizing constant Z are computed on a fine grid. Each guidance (``guided_flow.GUIDANCES``) draws
K = 4096 points by the probability-flow ODE (Heun, 32 steps), each with its exact density from the steps' Jacobians;
the importance weights target/q give the population-weighted effective sample size, log Ẑ and its standard error, k̂.

  toy A   one broad Gaussian posterior (0.4 in each coordinate), its centre off the population's by (0.25, −0.15), the
          population a tenth of its width: a faint star;
  toy B   two modes, 0.7 and 0.3 of the mass, widths (0.05, 0.08), the population on the second (an alias whose
          population lies on the lighter mode).

Checks of the density itself: on an affine flow (one Gaussian, no guidance) against the analytic Gaussian; under each
guidance, a normalized Gaussian narrower than the draws integrated against q (one if q is exact). And the lesson of the
build: Tweedie moment projection with its covariance held fixed in the steps' Jacobians (a stop-gradient), whose
densities belong to another map. Numbers ``tmt…``, figures ca01–ca03. On the laptop, minutes:

    python studies/68_tilt_toys.py

**A wrong network** (``wrong``; A53, S1–S4): toy B is the truth and the likelihood oracle (L π its density), the network
another mixture, wrong in one way at a time: every mode moved toward the prior's middle by 1, 3 or 10 of its own widths;
widths halved or doubled; the mode weights reversed; the population's mode missing. Each sampler sees only the
network's score (and, for S3′ and S4, its density), the oracle and the tilt: S1, Tweedie-guided ODE draws with their
exact density and one IS step; S2, twisted SMC with the path-space remainder; S3′, S2 with the network's error at the
denoised point in the twist at checkpoints; S4, S3′ with Metropolis–Hastings moves there. Per network and sampler,
WRONG_RUNS runs: Ẑ/Z, the bias and spread of log Ẑ, var(log Ẑ) × likelihood calls, the share on the population's mode,
the final ESS, k̂. Numbers ``tmw…``, figure ca04:

    python studies/68_tilt_toys.py wrong

**Cheaper correctors** (``correct``; A53): S4 with the network's density replaced by a mixture fitted to its own
unguided draws (exact: any explicit density keeps it so), with 128 or 64 steps, with the convolved guidance (no score
Jacobian) above σ = 0.3; and T, tempering from a wide Gaussian fitted to S1's weighted draws (and with a 30 % share of
the training prior in it). Against the wrong networks and ``blind``: the network missing the truth's lighter mode with
no tilt, where no draw goes near it and k̂ cannot see it. Numbers ``tmc…``, figure ca05:

    python studies/68_tilt_toys.py correct

**Seven dimensions** (``seven``; A53): the truth an alias pair in the network's seven coordinates (and its marginals in
two and four), the networks wrong as above plus ν_c alone off by 10 widths; S1, S4 with the fitted density, and T with
its reference fitted to S1's weights tempered to keep 10 % effective, random-walk and independence moves, with a
defensive share from the prior, along φ_n (the alias direction), or both; T with both against the dimension. Numbers
``tms…``, figures ca06–ca07:

    python studies/68_tilt_toys.py seven
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

K = 4096
STEPS = 32
SDE_STEPS = 256                          # the stochastic route: Euler–Maruyama, and with 2 Langevin steps a level
CORRECTOR = 2
SDE_FORMS = ("none", "noised", "tmpd")
SMC_PARTICLES, SMC_STEPS, SMC_RUNS = 1024, 256, 10
FORMS = ("none", "noised", "matched", "tmpd", "dps")
LABEL = {"none": "unguided", "noised": "convolved ratio", "matched": "matched (control)", "tmpd": "Tweedie",
         "dps": "DPS"}
POP_SHIFT = (0.25, -0.15)
POP_WIDTHS = (0.05, 0.02)                # dex in log ν_c and log Δν
X0, N_ORDERS = -1.3, 5.0                 # the population's log₁₀ ν_c [d⁻¹] and orders n = ν_c/Δν at its centre


def setup():
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import population_guidance as pg
    from gaia_asteroseismology.amortized.guided_flow import mixture_score
    from gaia_asteroseismology.amortized.parameters import ParameterSpace
    from gaia_asteroseismology.amortized.score import STRAIGHT_EPSILON
    from gaia_asteroseismology.amortized.sde import straight_matched
    space = ParameterSpace.from_prior(("frequency", "dnu_factor"))
    sde = straight_matched(STRAIGHT_EPSILON)
    coords = pg._coordinates(space)[2]
    pop_mean = np.array([X0, X0 - np.log10(N_ORDERS)])
    pop_cov = np.diag(np.square(POP_WIDTHS))
    m_phi, _ = pg.phi_gaussian(coords, pop_mean, pop_cov)
    toys = {"A": mixture_score([1.0], [m_phi + np.array(POP_SHIFT)], [0.4**2 * np.eye(2)], sde, space.names),
            "B": mixture_score([0.7, 0.3], [m_phi + np.array([-0.6, 0.4]), m_phi + np.array([0.02, -0.02])],
                               [np.diag([0.05**2, 0.08**2])] * 2, sde, space.names)}
    return space, sde, coords, pop_mean, pop_cov, toys, jnp


def target(head, coords, pop_mean, pop_cov, sde):
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import population_guidance as pg

    def log_target(p):
        p = jnp.asarray(p)
        lp = jax.vmap(lambda y: head.log_pt(y, sde.epsilon))(p)
        lr = jax.vmap(lambda y: pg.log_ratio(y[0], y[1], coords, pop_mean, pop_cov))(p)
        return np.asarray(lp + lr)
    g = np.linspace(-3.0, 3.0, 1201)
    grid = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    lt = log_target(grid)
    w = np.exp(lt - lt.max())
    log_z = lt.max() + np.log(w.sum() * (g[1] - g[0]) ** 2)
    w /= w.sum()
    mean = w @ grid
    sd = np.sqrt(w @ (grid - mean) ** 2)
    return log_target, log_z, mean, sd, (g, lt.reshape(len(g), len(g)))


def held_covariance(guide):
    """Tweedie guidance whose covariance is held fixed in the steps' Jacobians (a stop-gradient): the build's bug."""
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import guided_flow as gf

    class Held(gf.TweedieGuidance):
        def __call__(self, x, t, s, jac):
            mu, sig = self.sde.mu(t), self.sde.sigma(t)
            idx = jnp.array([self.i_nu, self.i_n])
            phi0 = (x + sig**2 * s) / mu
            p = phi0[idx]
            sym = 0.5 * (jac + jac.T)
            c_raw = (sig**2 / mu**2) * (jnp.eye(2, dtype=x.dtype) + sig**2 * sym[jnp.ix_(idx, idx)])
            ok = (jnp.trace(c_raw) > 0) & (jnp.linalg.det(c_raw) > 0)
            c_ss = jax.lax.stop_gradient(jnp.where(ok, c_raw, jnp.zeros_like(c_raw)))
            g = (-jnp.linalg.solve(self.big_s + c_ss, p - self.m)
                 + jnp.linalg.solve(gf.PRIOR_VARIANCE * jnp.eye(2, dtype=x.dtype) + c_ss, p))
            return (((jnp.eye(x.shape[0], dtype=x.dtype) + sig**2 * jac) / mu)[idx].T @ g).astype(x.dtype)
    return Held(guide.m, guide.big_s, guide.sde, guide.i_nu, guide.i_n, guide.covariance)


def run_toy(name, head, space, sde, coords, pop_mean, pop_cov):
    import jax

    from gaia_asteroseismology.amortized import guided_flow as gf
    from gaia_asteroseismology.amortized import population_guidance as pg
    from gaia_asteroseismology.amortized.importance import psis
    log_target, log_z, t_mean, t_sd, grid = target(head, coords, pop_mean, pop_cov, sde)
    unguided, _ = gf.sample_with_density(head, None, gf.NoGuidance(), jax.random.PRNGKey(1), 512, STEPS)
    out = {"log_z": float(log_z), "target_mean": t_mean, "target_sd": t_sd, "grid": grid, "forms": {}}
    guides = {f: gf.guidance(f, space, sde, pop_mean, pop_cov, post_pairs=np.asarray(unguided)) for f in FORMS}
    guides["held"] = held_covariance(guides["tmpd"])
    guides["noisy"] = gf.ExtraGuidance(pg.extra_score(space, sde, pop_mean, pop_cov, "noisy"))
    runs = [(f, g, "ode", 0) for f, g in guides.items()]
    runs += [(f"{route}_{f}", guides[f], "sde", corr) for route, corr in (("em", 0), ("pc", CORRECTOR))
             for f in SDE_FORMS]
    for f, g, route, corr in runs:
        if route == "ode":
            phi, lq = gf.sample_with_density(head, None, g, jax.random.PRNGKey(5), K, STEPS)
        else:
            phi, lq = gf.sample_sde_with_weights(head, None, g, jax.random.PRNGKey(5), K, SDE_STEPS, corr)
        phi, lq = np.asarray(phi, float), np.asarray(lq, float)
        ok = np.all(np.isfinite(phi), axis=1) & np.isfinite(lq)
        row = {"finite": float(ok.mean()), "phi": phi, "route": route}
        if ok.mean() > 0.99:
            lw = log_target(phi) - lq
            w = np.exp(lw - lw.max())
            est = lw.max() + np.log(w.mean())
            se = w.std(ddof=1) / np.sqrt(K) / w.mean()
            m, c = np.median(phi, 0), np.cov(phi, rowvar=False) * 0.25
            d = phi - m
            lf = -0.5 * np.einsum("ij,jk,ik->i", d, np.linalg.inv(c), d) - 0.5 * np.linalg.slogdet(2 * np.pi * c)[1]
            r = np.exp(lf - lq)
            row.update(ess=float(w.sum() ** 2 / np.sum(w**2) / K), log_z=float(est), se=float(se),
                       pull=float((est - log_z) / se), k_hat=float(psis(lw)[1]), mean=phi.mean(0), sd=phi.std(0),
                       norm=float(r.mean()), norm_se=float(r.std(ddof=1) / np.sqrt(K)))
            if name == "B":
                row["on_mode"] = float(np.mean(np.linalg.norm(phi - np.asarray(head.m[1]), axis=1) < 0.3))
        out["forms"][f] = row
        if "sd" in row:
            row["width"] = row["sd"] / t_sd                                     # the draws' spread over the target's
        print(f"toy {name} {f:9s}: " + ", ".join(f"{k} {v:.3g}" for k, v in row.items()
                                                    if isinstance(v, float)), flush=True)
    out["smc"] = run_smc(name, head, space, sde, coords, pop_mean, pop_cov, log_z, t_sd)
    return out


def run_smc(name, head, space, sde, coords, pop_mean, pop_cov, log_z, t_sd):
    """Twisted SMC (TDS) on the toy's chain, without the likelihood (A53, B1): SMC_RUNS independent runs of
    SMC_PARTICLES particles per twist; the bias and spread of log Ẑ, the variance per particle (spread² × particles),
    the weighted particles' width over the target's, the resamplings, the seconds a run."""
    import time

    import jax

    from gaia_asteroseismology.amortized import guided_flow as gf
    from gaia_asteroseismology.amortized import population_guidance as pg

    def log_tilt(x):
        return pg.log_ratio(x[0], x[1], coords, pop_mean, pop_cov)
    out = {}
    for f in SDE_FORMS:
        g = gf.guidance(f, space, sde, pop_mean, pop_cov)
        gf.smc(head, None, g, log_tilt, jax.random.PRNGKey(0), SMC_PARTICLES, SMC_STEPS)          # compile
        zs, widths, n_res = [], [], []
        t0 = time.time()
        for r in range(SMC_RUNS):
            x, lw, lz, nr, _ = gf.smc(head, None, g, log_tilt, jax.random.PRNGKey(100 + r), SMC_PARTICLES, SMC_STEPS)
            x, w = np.asarray(x, float), np.exp(np.asarray(lw, float))
            m = w @ x
            widths.append(np.sqrt(w @ (x - m) ** 2) / t_sd)
            zs.append(float(lz))
            n_res.append(int(nr))
        zs = np.array(zs)
        out[f] = {"bias": float(zs.mean() - log_z), "bias_se": float(zs.std(ddof=1) / np.sqrt(SMC_RUNS)),
                  "spread": float(zs.std(ddof=1)), "eff": float(zs.var(ddof=1) * SMC_PARTICLES),
                  "width": np.mean(widths, axis=0), "resample": float(np.mean(n_res)),
                  "seconds": (time.time() - t0) / SMC_RUNS}
        print(f"toy {name} smc {f:7s}: " + ", ".join(f"{k} {v:.3g}" for k, v in out[f].items()
                                                   if isinstance(v, float)), flush=True)
    return out


def affine_check(sde, space):
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import guided_flow as gf
    head = gf.mixture_score([1.0], [[0.3, -0.2]], [[[0.16, 0.05], [0.05, 0.09]]], sde, space.names)
    phi, lq = gf.sample_with_density(head, None, gf.NoGuidance(), jax.random.PRNGKey(0), 256, STEPS)
    ts = gf.time_grid(sde, STEPS)

    def total(x):
        def step(y, pair):
            t0, t1 = pair
            h = t1 - t0
            k1 = gf._velocity(head, None, gf.NoGuidance(), y, t0)
            k2 = gf._velocity(head, None, gf.NoGuidance(), y + h * k1, t1)
            return y + 0.5 * h * (k1 + k2), None
        return jax.lax.scan(step, x, (ts[:-1], ts[1:]))[0]
    b, a = total(jnp.zeros(2)), jax.jacfwd(total)(jnp.zeros(2))
    cov = np.asarray(sde.scale(sde.T) ** 2 * a @ a.T)
    d = np.asarray(phi) - np.asarray(b)
    exact = -0.5 * np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d) - 0.5 * np.linalg.slogdet(2 * np.pi * cov)[1]
    return float(np.max(np.abs(np.asarray(lq) - exact)))


def numbers_of(res, affine) -> dict:
    word = {"none": "None", "noised": "Conv", "matched": "Match", "tmpd": "Tweedie", "dps": "Dps", "held": "Held",
            "em_none": "EmNone", "em_noised": "EmConv", "em_tmpd": "EmTweedie", "pc_none": "PcNone",
            "pc_noised": "PcConv", "pc_tmpd": "PcTweedie"}
    out = {"tmtDraws": str(K), "tmtSteps": str(STEPS), "tmtAffine": support.sci(affine, 0),
           "tmtSmcParticles": str(SMC_PARTICLES), "tmtSmcSteps": str(SMC_STEPS), "tmtSmcRuns": str(SMC_RUNS),
           "tmtSdeSteps": str(SDE_STEPS), "tmtCorrector": str(CORRECTOR)}
    for toy, r in res.items():
        for f, row in r["forms"].items():
            if f not in word:
                continue
            w = f"tmt{toy}{word[f]}"
            if "ess" in row:
                out[f"{w}Ess"] = f"{100 * row['ess']:.1f}" if row["ess"] < 0.1 else f"{100 * row['ess']:.0f}"
                out[f"{w}Pull"] = f"{row['pull']:+.1f}"
                out[f"{w}Khat"] = f"{row['k_hat']:.2f}"
                out[f"{w}Norm"] = f"{row['norm']:.3f}"
                out[f"{w}NormSe"] = f"{row['norm_se']:.3f}"
                out[f"{w}SdNu"] = f"{row['sd'][0]:.3f}"
                out[f"{w}SdN"] = f"{row['sd'][1]:.3f}"
                out[f"{w}MeanNu"] = f"{row['mean'][0]:.3f}"
                out[f"{w}MeanN"] = f"{row['mean'][1]:.3f}"
                out[f"{w}WidthNu"] = f"{row['width'][0]:.2f}"
                out[f"{w}WidthN"] = f"{row['width'][1]:.2f}"
                n_draws = K
                out[f"{w}Eff"] = f"{row['se'] ** 2 * n_draws:.2g}"
                if "on_mode" in row:
                    out[f"{w}OnMode"] = f"{100 * row['on_mode']:.0f}"
        out[f"tmt{toy}SdNu"] = f"{r['target_sd'][0]:.3f}"
        out[f"tmt{toy}SdN"] = f"{r['target_sd'][1]:.3f}"
        out[f"tmt{toy}MeanNu"] = f"{r['target_mean'][0]:.3f}"
        out[f"tmt{toy}MeanN"] = f"{r['target_mean'][1]:.3f}"
        out[f"tmt{toy}NoisyFinite"] = f"{100 * r['forms']['noisy']['finite']:.0f}"
        out[f"tmt{toy}DpsFinite"] = f"{100 * r['forms']['dps']['finite']:.0f}"
        out[f"tmt{toy}LogZ"] = f"{r['log_z']:.2f}"
        smc_word = {"none": "None", "noised": "Conv", "tmpd": "Tweedie"}
        for f, row in r["smc"].items():
            w = f"tmt{toy}Smc{smc_word[f]}"
            out[f"{w}Bias"] = f"{row['bias']:+.3f}"
            out[f"{w}BiasSe"] = f"{row['bias_se']:.3f}"
            out[f"{w}Spread"] = f"{row['spread']:.3f}"
            out[f"{w}Eff"] = f"{row['eff']:.2g}"
            out[f"{w}WidthNu"] = f"{row['width'][0]:.2f}"
            out[f"{w}WidthN"] = f"{row['width'][1]:.2f}"
            out[f"{w}Resample"] = f"{row['resample']:.0f}"
            out[f"{w}Seconds"] = f"{row['seconds']:.2f}"
    return out


def figures(res, write_numbers: bool = False, affine: float = np.nan):
    """ca01: the target (contours) and each guidance's draws, toy A above, toy B below."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    with style(), plt.rc_context({"axes.titlesize": 14, "axes.labelsize": 14}):
        fig, axes = plt.subplots(2, len(FORMS), figsize=(16.0, 6.6))
        for row_i, toy in enumerate(("A", "B")):
            r = res[toy]
            g, lt = r["grid"]
            for col, f in enumerate(FORMS):
                a = axes[row_i, col]
                lvl = lt.max() - np.array([4.5, 2.0, 0.5])
                a.contour(g, g, lt.T, levels=lvl, colors="k", linewidths=1.0)
                phi = r["forms"][f]["phi"][:400]
                a.plot(phi[:, 0], phi[:, 1], ".", ms=2.5, color="tab:orange", alpha=0.6)
                m, s = r["target_mean"], r["target_sd"]
                span = 8 * max(s) if toy == "A" else 1.2
                a.set(xlim=(m[0] - span, m[0] + span), ylim=(m[1] - span, m[1] + span), xticks=[], yticks=[])
                ess = r["forms"][f].get("ess", np.nan)
                a.set_title(f"{LABEL[f]}\n" + (f"{100 * ess:.1f}\\% effective" if np.isfinite(ess) else "diverged"),
                            fontsize=13)
            axes[row_i, 0].set_ylabel(f"toy {toy}\n" + r"$\phi_n$", fontsize=14)
        for col in range(len(FORMS)):
            axes[1, col].set_xlabel(r"$\phi_\nu$", fontsize=14)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ca01_tilt_toys.pdf", bbox_inches="tight")
        plt.close(fig)
        # ca02: every route's width (the draws' spread over the target's, both coordinates averaged) and effective draws
        rows = [("ODE", f, f) for f in FORMS] + [("Euler–Maruyama", f, f"em_{f}") for f in SDE_FORMS] + \
               [("predictor–corrector", f, f"pc_{f}") for f in SDE_FORMS]
        labels = [f"{LABEL[f]}\n{route}" for route, f, _ in rows]
        x = np.arange(len(rows))
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(15.0, 7.6), sharex=True)
        for off, toy, colour in ((-0.18, "A", "tab:blue"), (0.18, "B", "tab:red")):
            width = [np.mean(res[toy]["forms"][k]["width"]) if "width" in res[toy]["forms"][k] else np.nan
                     for _, _, k in rows]
            ess = [100 * res[toy]["forms"][k].get("ess", np.nan) for _, _, k in rows]
            a1.bar(x + off, width, 0.34, color=colour, label=f"toy {toy}")
            a2.bar(x + off, ess, 0.34, color=colour)
        a1.axhline(1.0, color="k", lw=1.2)
        a1.set(yscale="log", ylim=(0.2, 20), ylabel="Draws' width / target's")
        a1.legend(frameon=False, fontsize=13)
        a2.set(yscale="log", ylim=(0.01, 100), ylabel="Effective draws [\\%]")
        a2.set_xticks(x, labels, rotation=50, ha="right", fontsize=11)
        for ax in (a1.yaxis, a2.yaxis):
            ax.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ca02_tilt_routes.pdf", bbox_inches="tight")
        plt.close(fig)
        # ca03: the variance of log Ẑ per draw or particle (variance × draws), every route that estimates Z
        rows3 = [("IS", "ODE", f, lambda r, k=f: r["forms"][k].get("se", np.nan) ** 2 * K) for f in ("none", "noised", "tmpd")]
        rows3 += [("IS", "Euler–Maruyama", f, lambda r, k=f"em_{f}": r["forms"][k].get("se", np.nan) ** 2 * K)
                  for f in SDE_FORMS]
        rows3 += [("SMC", "Euler–Maruyama", f, lambda r, k=f: r["smc"][k]["eff"]) for f in SDE_FORMS]
        x3 = np.arange(len(rows3))
        fig, a = plt.subplots(figsize=(13.0, 4.8))
        for off, toy, colour in ((-0.18, "A", "tab:blue"), (0.18, "B", "tab:red")):
            a.bar(x3 + off, [fn(res[toy]) for *_, fn in rows3], 0.34, color=colour, label=f"toy {toy}")
        a.set_xticks(x3, [f"{LABEL[f]}\n{kind}, {route}" for kind, route, f, _ in rows3], rotation=40, ha="right",
                     fontsize=11)
        a.set(yscale="log", ylabel=r"Var($\log\hat Z$) $\times$ draws")
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.legend(frameon=False, fontsize=13)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ca03_tilt_variance.pdf", bbox_inches="tight")
        plt.close(fig)
    numbers = numbers_of(res, affine)
    if write_numbers:
        support.replace_numbers("tmt", numbers)
    return numbers


# ---- the wrong network (A53, "Next"): toy B is the truth, the network another mixture -------------------------------
WRONG_PARTICLES, WRONG_STEPS, WRONG_RUNS = 1024, 256, 60
WRONG_CHECKPOINTS, WRONG_SIGMA, WRONG_MH = 8, 0.3, 2
SAMPLERS = ("S1", "S2", "S3", "S4")
SAMPLER_LABEL = {"S1": "S1: guided ODE + IS", "S2": "S2: SMC", "S3": "S3$'$: SMC, error in twist",
                 "S4": "S4: S3$'$ + MH"}
NETWORKS = ("exact", "shift1", "shift3", "shift10", "narrow", "wide", "reversed", "missing")
NETWORK_LABEL = {"exact": "exact", "shift1": "shifted\n1$\\sigma$", "shift3": "shifted\n3$\\sigma$", "shift10": "shifted\n10$\\sigma$",
                 "narrow": "too\nnarrow", "wide": "too\nwide", "reversed": "weights\nreversed",
                 "missing": "mode\nmissing"}


def wrong_networks(truth, sde, names) -> dict:
    """The network's errors, one at a time (A53): every mode moved toward the prior's middle (φ = 0) by k of its own
    widths, per coordinate; widths halved or doubled; the mode weights reversed; the population's mode (the second)
    absent."""
    from gaia_asteroseismology.amortized.guided_flow import mixture_score
    w, m, s = np.asarray(truth.w, float), np.asarray(truth.m, float), np.asarray(truth.s, float)
    sd = np.sqrt(np.diagonal(s, axis1=1, axis2=2))
    nets = {"exact": (w, m, s)}
    for k in (1, 3, 10):
        nets[f"shift{k}"] = (w, m - k * sd * np.sign(m), s)
    nets["narrow"], nets["wide"] = (w, m, s * 0.25), (w, m, s * 4.0)
    nets["reversed"] = (w[::-1], m, s)
    nets["missing"] = (w[:1], m[:1], s[:1])
    return {k: mixture_score(*v, sde, names) for k, v in nets.items()}


def run_wrong(space, sde, coords, pop_mean, pop_cov, truth):
    """S1–S4 against each wrong network: WRONG_RUNS independent runs each, the exact Z of the truth's tilted posterior.
    Per (network, sampler): Ẑ/Z's mean and its standard error, the bias and spread of log Ẑ, the likelihood calls a
    run, var(log Ẑ) × calls, the weighted particles' share on the population's mode, the final ESS, k̂."""
    import time

    import jax

    from gaia_asteroseismology.amortized import guided_flow as gf
    from gaia_asteroseismology.amortized import population_guidance as pg
    from gaia_asteroseismology.amortized.importance import psis
    log_target, log_z, *_ = target(truth, coords, pop_mean, pop_cov, sde)

    def log_tilt(x):
        return pg.log_ratio(x[0], x[1], coords, pop_mean, pop_cov)

    def log_lpi(x):                                     # L π: the truth's posterior density (the oracle)
        return truth.log_pt(x, sde.epsilon)
    guide = gf.guidance("tmpd", space, sde, pop_mean, pop_cov)
    levels, betas = gf.checkpoints(WRONG_STEPS, WRONG_CHECKPOINTS, WRONG_SIGMA, sde)
    mode = np.asarray(truth.m[1])
    n = WRONG_PARTICLES
    calls = {"S1": n, "S2": n, "S3": n * (len(levels) + 1), "S4": n * (len(levels) * (1 + WRONG_MH) + 1)}
    out = {"log_z": float(log_z), "levels": levels, "calls": calls}
    for net_name, net in wrong_networks(truth, sde, space.names).items():
        out[net_name] = {}
        for sampler in SAMPLERS:
            kw = {"log_lpi": log_lpi}
            if sampler in ("S3", "S4"):
                kw.update(log_net=net.log_pt, levels=levels, betas=betas)
            if sampler == "S4":
                kw["mh_moves"] = WRONG_MH

            def one(key, sampler=sampler, kw=kw, net=net):
                if sampler == "S1":
                    phi, lq = gf.sample_with_density(net, None, guide, key, n, STEPS)
                    phi = np.asarray(phi, float)
                    lw = log_target(phi) - np.asarray(lq, float)
                    est = lw.max() + np.log(np.mean(np.exp(lw - lw.max())))
                    return phi, lw - (lw.max() + np.log(np.sum(np.exp(lw - lw.max())))), est, 0.0
                x, lw, lz, _, acc = gf.smc(net, None, guide, log_tilt, key, n, WRONG_STEPS, **kw)
                return np.asarray(x, float), np.asarray(lw, float), float(lz), float(acc)
            one(jax.random.PRNGKey(0))                                                   # compile
            t0 = time.time()
            zs, share, ess, khat, acc = [], [], [], [], []
            for r in range(WRONG_RUNS):
                x, lw, lz, a = one(jax.random.PRNGKey(1000 + r))
                ok = np.isfinite(lw)
                w = np.exp(lw[ok] - lw[ok].max())
                w /= w.sum()
                zs.append(lz)
                share.append(float(w @ (np.linalg.norm(x[ok] - mode, axis=1) < 0.3)))
                ess.append(float(1 / np.sum(w**2) / n))
                khat.append(float(psis(lw[ok])[1]))
                acc.append(a)
            d = np.array(zs) - log_z
            ratio = np.exp(d)
            row = {"ratio": float(ratio.mean()), "ratio_se": float(ratio.std(ddof=1) / np.sqrt(WRONG_RUNS)),
                   "bias": float(d.mean()), "spread": float(d.std(ddof=1)),
                   "eff": float(d.var(ddof=1) * calls[sampler]), "share": float(np.mean(share)),
                   "ess": float(np.mean(ess)), "khat": float(np.median(khat)), "acc": float(np.mean(acc)),
                   "seconds": (time.time() - t0) / WRONG_RUNS}
            out[net_name][sampler] = row
            print(f"{net_name:8s} {sampler}: " + ", ".join(f"{k} {v:.3g}" for k, v in row.items()), flush=True)
    return out


def wrong_numbers(res) -> dict:
    word = {"exact": "Exact", "shift1": "ShiftOne", "shift3": "ShiftThree", "shift10": "ShiftTen", "narrow": "Narrow",
            "wide": "Wide", "reversed": "Reversed", "missing": "Missing"}
    sword = {"S1": "One", "S2": "Two", "S3": "Three", "S4": "Four"}
    out = {"tmwParticles": str(WRONG_PARTICLES), "tmwSteps": str(WRONG_STEPS), "tmwRuns": str(WRONG_RUNS),
           "tmwCheckpoints": str(len(res["levels"])), "tmwSigma": f"{WRONG_SIGMA:g}", "tmwMoves": str(WRONG_MH)}
    for s, c in res["calls"].items():
        out[f"tmwCalls{sword[s]}"] = f"{c:,}".replace(",", "\\,")
    for net in NETWORKS:
        for s in SAMPLERS:
            r, w = res[net][s], f"tmw{word[net]}{sword[s]}"
            out[f"{w}Ratio"] = f"{r['ratio']:.2f}"
            out[f"{w}RatioSe"] = f"{r['ratio_se']:.2f}"
            out[f"{w}Bias"] = f"{r['bias']:+.2f}"
            out[f"{w}Spread"] = f"{r['spread']:.2f}"
            out[f"{w}Ess"] = f"{100 * r['ess']:.1f}" if r["ess"] < 0.1 else f"{100 * r['ess']:.0f}"
            out[f"{w}Khat"] = f"{r['khat']:.2f}"
            if s == "S4":
                out[f"{w}Acc"] = f"{100 * r['acc']:.0f}"
    return out


def wrong_figure(res):
    """ca04: against each wrong network, each sampler's Ẑ/Z (mean over runs, its standard error; one is exact) above,
    the spread of log Ẑ (the run-to-run error), and the median k̂ of the final weights (what one run reports)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    colours = {"S1": "tab:gray", "S2": "tab:blue", "S3": "tab:orange", "S4": "tab:green"}
    x = np.arange(len(NETWORKS))
    with style(), plt.rc_context({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13}):
        fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(13.0, 11.0), sharex=True)
        for i, s in enumerate(SAMPLERS):
            off = (i - 1.5) * 0.18
            r = [res[n][s] for n in NETWORKS]
            a1.errorbar(x + off, [v["ratio"] for v in r], [v["ratio_se"] for v in r], fmt="o", ms=8, capsize=3,
                        color=colours[s], label=SAMPLER_LABEL[s])
            a2.plot(x + off, [v["spread"] for v in r], "o", ms=9, color=colours[s])
            a3.plot(x + off, [v["khat"] for v in r], "o", ms=9, color=colours[s])
        a1.axhline(1.0, color="k", lw=1.2)
        a1.set(ylabel=r"$\hat Z/Z$", ylim=(0, 2))
        a1.legend(frameon=False, fontsize=13, ncol=2, loc="upper left")
        a2.set(yscale="log", ylabel=r"spread of $\log\hat Z$")
        a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a3.axhline(0.7, color="k", lw=1.2, ls="--")
        a3.set(ylabel=r"$\hat k$ (one run)")
        a3.set_xticks(x, [NETWORK_LABEL[n] for n in NETWORKS])
        a3.set_xlabel("network")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ca04_wrong_network.pdf", bbox_inches="tight")
        plt.close(fig)


# ---- correcting a wrong network cheaply (A53, "Cheaper correctors") --------------------------------------------------
CORRECT_RUNS, CORRECT_D = 60, 7               # runs per (case, variant); the stars' dimension, for the network's cost
CASES = ("exact", "shift3", "shift10", "narrow", "missing", "blind")
CASE_LABEL = {"exact": "exact", "shift3": "shifted\n3$\\sigma$", "shift10": "shifted\n10$\\sigma$",
              "narrow": "too\nnarrow", "missing": "mode\nmissing", "blind": "mode missing,\nno tilt"}
VARIANTS = ("S1", "S4", "S4f", "S4f128", "S4f64", "S4fs", "T", "Td")
VARIANT_LABEL = {"S1": "S1: guided ODE + IS", "S4": "S4, network's density", "S4f": "S4, fitted density",
                 "S4f128": "S4 fitted, 128 steps", "S4f64": "S4 fitted, 64 steps",
                 "S4fs": "S4 fitted, no Jacobian above $\\sigma$ 0.3", "T": "T: tempered from S1",
                 "Td": "T, 30\\% prior in $\\rho$"}
DENSITY_STEPS, FIT_DRAWS, DEFENSIVE = 32, 2048, 0.3


def network_cost(variant, steps, n_levels, n_high, d=CORRECT_D):
    """The network's work per particle, in score evaluations (a score Jacobian ≈ d scores by forward mode): S1's 32
    Heun steps of score + Jacobian with each step's Jacobian (≈ (1 + d) times the step); S4's steps (score + Jacobian,
    score only above the switch), its MH proposals, and either the ODE's density at every checkpoint and proposal
    (``DENSITY_STEPS`` Heun steps of score + trace) or the fitted mixture's draws (``FIT_DRAWS`` unguided draws, no
    density, shared by the particles); tempering, none (it uses S1's draws, already paid)."""
    j = 1 + d
    if variant == "S1":
        return STEPS * 2 * j * j
    if variant in ("T", "Td"):
        return 0
    path = (steps - n_high) * j + n_high
    mh = n_levels * WRONG_MH * j
    if variant == "S4":
        return path + mh + n_levels * (1 + WRONG_MH) * DENSITY_STEPS * 2 * j
    return path + mh + FIT_DRAWS * STEPS * 2 / WRONG_PARTICLES


def run_correct(space, sde, coords, pop_mean, pop_cov, truth):
    """Every variant against each case (``CASES``): the wrong networks of ``run_wrong`` with the tilt, and ``blind``,
    the network missing the truth's lighter mode with no tilt (the target the whole truth, Z = 1), where no draw goes
    near the missing mode. Per (case, variant): Ẑ/Z, spread of log Ẑ, median k̂, the weight on the truth's second mode,
    likelihood calls and network work per particle."""
    import time

    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import guided_flow as gf
    from gaia_asteroseismology.amortized import population_guidance as pg
    from gaia_asteroseismology.amortized.importance import psis
    n = WRONG_PARTICLES
    nets = wrong_networks(truth, sde, space.names)
    mode = np.asarray(truth.m[1])

    def log_lpi(x):
        return truth.log_pt(x, sde.epsilon)
    tilted = target(truth, coords, pop_mean, pop_cov, sde)
    out = {}
    for case in CASES:
        blind = case == "blind"
        net = nets["missing" if blind else case]
        if blind:
            guide = guide_high = gf.NoGuidance()

            def log_tilt(x):
                return jnp.zeros((), x.dtype)
            log_z = 0.0
        else:
            guide = gf.guidance("tmpd", space, sde, pop_mean, pop_cov)
            guide_high = gf.guidance("noised", space, sde, pop_mean, pop_cov)

            def log_tilt(x):
                return pg.log_ratio(x[0], x[1], coords, pop_mean, pop_cov)
            log_z = tilted[1]

        def log_t(x, log_tilt=log_tilt):
            return log_lpi(x) + log_tilt(x)
        un, _ = gf.sample_with_density(net, None, gf.NoGuidance(), jax.random.PRNGKey(3), FIT_DRAWS, STEPS)
        fit = gf.fit_mixture(un, sde, space.names, n_components=3, inflate=1.2)
        out[case] = {"log_z": float(log_z)}
        for variant in VARIANTS:
            if blind and variant == "S4fs":
                continue
            steps = {"S4f128": 128, "S4f64": 64}.get(variant, WRONG_STEPS)
            levels, betas = gf.checkpoints(steps, WRONG_CHECKPOINTS, WRONG_SIGMA, sde)
            with jax.ensure_compile_time_eval():
                sig = np.asarray(sde.sigma(gf.time_grid(sde, steps)))
            n_high = int(np.sum(sig[:-1] > 0.3)) if variant == "S4fs" else 0
            zs, ks, on, calls, t0 = [], [], [], [], time.time()
            for r in range(CORRECT_RUNS):
                key = jax.random.PRNGKey(2000 + r)
                if variant in ("S1", "T", "Td"):
                    phi, lq = gf.sample_with_density(net, None, guide, key, n, STEPS)
                    phi, lq = np.asarray(phi, float), np.asarray(lq, float)
                    lw = np.asarray(jax.vmap(log_t)(jnp.asarray(phi))) - lq
                    if variant == "S1":
                        x, lwn = phi, lw - (lw.max() + np.log(np.sum(np.exp(lw - lw.max()))))
                        lz, c = lw.max() + np.log(np.mean(np.exp(lw - lw.max()))), 1
                    else:
                        ref = gf.fit_mixture(phi, sde, space.names, log_w=lw, n_components=1, inflate=2.0)
                        if variant == "Td":
                            ref = gf.mixture_score(np.r_[1 - DEFENSIVE, DEFENSIVE], np.r_[np.asarray(ref.m), [[0.0, 0.0]]],
                                                   np.r_[np.asarray(ref.s), [gf.PRIOR_VARIANCE * np.eye(2)]], sde,
                                                   space.names)
                        x0, lq0 = gf.mixture_sample(ref, jax.random.PRNGKey(5000 + r), n)
                        x, lwn, lz, stages, _ = gf.tempered_smc(x0, lq0, log_t, lambda y, ref=ref: ref.log_pt(y, sde.epsilon),
                                                                jax.random.PRNGKey(7000 + r))
                        c = 1 + 1 + stages * 5                   # S1's IS, ρ's draws, the MH moves
                else:
                    kw = {"log_lpi": log_lpi, "levels": levels, "betas": betas, "mh_moves": WRONG_MH,
                          "log_net": net.log_pt if variant == "S4" else fit.log_pt}
                    if variant == "S4fs":
                        kw.update(guide_high=guide_high, sigma_switch=0.3)
                    x, lwn, lz, _, _ = gf.smc(net, None, guide, log_tilt, key, n, steps, **kw)
                    c = 1 + len(levels) * (1 + WRONG_MH)
                x, lwn = np.asarray(x, float), np.asarray(lwn, float)
                ok = np.isfinite(lwn)
                w = np.exp(lwn[ok] - lwn[ok].max())
                w /= w.sum()
                zs.append(float(lz))
                ks.append(float(psis(lwn[ok])[1]))
                on.append(float(w @ (np.linalg.norm(x[ok] - mode, axis=1) < 0.3)))
                calls.append(c)
            d = np.array(zs) - log_z
            ratio = np.exp(d)
            row = {"ratio": float(ratio.mean()), "ratio_se": float(ratio.std(ddof=1) / np.sqrt(CORRECT_RUNS)),
                   "spread": float(d.std(ddof=1)), "khat": float(np.median(ks)), "on_mode": float(np.mean(on)),
                   "calls": float(np.mean(calls)), "network": float(network_cost(variant, steps, len(levels), n_high)),
                   "seconds": (time.time() - t0) / CORRECT_RUNS}
            out[case][variant] = row
            print(f"{case:8s} {variant:6s}: " + ", ".join(f"{k} {v:.3g}" for k, v in row.items()), flush=True)
    return out


def correct_numbers(res) -> dict:
    cword = {"exact": "Exact", "shift3": "ShiftThree", "shift10": "ShiftTen", "narrow": "Narrow", "missing": "Missing",
             "blind": "Blind"}
    vword = {"S1": "One", "S4": "Four", "S4f": "Fit", "S4f128": "FitHalf", "S4f64": "FitQuarter", "S4fs": "FitSwitch",
             "T": "Temper", "Td": "TemperDef"}
    out = {"tmcRuns": str(CORRECT_RUNS), "tmcD": str(CORRECT_D), "tmcDefensive": f"{100 * DEFENSIVE:.0f}",
           "tmcFitDraws": str(FIT_DRAWS)}
    for case in CASES:
        for v in VARIANTS:
            if v not in res[case]:
                continue
            r, w = res[case][v], f"tmc{cword[case]}{vword[v]}"
            out[f"{w}Ratio"] = f"{r['ratio']:.2f}"
            out[f"{w}RatioSe"] = f"{r['ratio_se']:.2f}"
            out[f"{w}Spread"] = f"{r['spread']:.2f}"
            out[f"{w}Khat"] = f"{r['khat']:.2f}"
            out[f"{w}OnMode"] = f"{r['on_mode']:.2f}"
            out[f"{w}Calls"] = f"{r['calls']:.0f}"
            out[f"{w}Network"] = f"{r['network']:,.0f}".replace(",", "\\,")
    return out


def correct_figure(res):
    """ca05: each corrector against each case, Ẑ/Z (mean over runs ± its standard error) above, the spread of log Ẑ
    below; the legend gives each one's likelihood calls and network work per particle (stars' dimension). The step and
    switch variants are in the notebook's table, not here."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    colours = dict(zip(VARIANTS, ("tab:gray", "tab:green", "tab:olive", "yellowgreen", "darkkhaki", "tab:cyan",
                                  "tab:purple", "tab:red"), strict=True))
    x = np.arange(len(CASES))
    shown = ("S1", "S4", "S4f", "T", "Td")
    with style(), plt.rc_context({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13}):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(14.0, 9.0), sharex=True)
        for i, v in enumerate(shown):
            off = (i - (len(shown) - 1) / 2) * 0.14
            rows = [(j, res[c][v]) for j, c in enumerate(CASES) if v in res[c]]
            ex = res["exact"][v]
            lab = f"{VARIANT_LABEL[v]} ({ex['calls']:.0f} calls, {ex['network']:,.0f} scores)"
            a1.errorbar([x[j] + off for j, _ in rows], [r["ratio"] for _, r in rows], [r["ratio_se"] for _, r in rows],
                        fmt="o", ms=7, capsize=2, color=colours[v], label=lab)
            a2.plot([x[j] + off for j, _ in rows], [r["spread"] for _, r in rows], "o", ms=8, color=colours[v])
        a1.axhline(1.0, color="k", lw=1.2)
        a1.set(ylabel=r"$\hat Z/Z$", ylim=(0.4, 1.6))
        a1.legend(frameon=False, fontsize=12, ncol=2, loc="upper left")
        a2.set(yscale="log", ylabel=r"spread of $\log\hat Z$")
        a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a2.set_xticks(x, [CASE_LABEL[c] for c in CASES])
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ca05_correctors.pdf", bbox_inches="tight")
        plt.close(fig)


# ---- seven dimensions, an alias pair (A53, "Seven dimensions") -------------------------------------------------------
SEVEN_NAMES = ("amplitude", "frequency", "linewidth", "shape", "dnu_factor", "ratio_bp", "ratio_rp")
SEVEN_SUBSETS = {2: ("frequency", "dnu_factor"), 4: ("frequency", "linewidth", "shape", "dnu_factor"), 7: SEVEN_NAMES}
SEVEN_RUNS, SEVEN_RW, SEVEN_INDEP, SEVEN_MIN_ESS, SEVEN_SHARE = 40, 20, 10, 0.1, 0.15
SEVEN_CASES = ("exact", "nu10", "shift10", "missing", "blind")
SEVEN_CASE_LABEL = {"exact": "exact", "nu10": "$\\nu_c$ off\n10$\\sigma$", "shift10": "all off\n10$\\sigma$",
                    "missing": "mode\nmissing", "blind": "mode missing,\nno tilt"}
SEVEN_VARIANTS = ("S1", "S4f", "T0", "T", "Td", "Ta", "Tb")
SEVEN_LABEL = {"S1": "S1: guided ODE + IS", "S4f": "S4, fitted density", "T0": "T, $\\rho$ on raw weights",
               "T": "T", "Td": "T + prior share", "Ta": "T + alias share", "Tb": "T + both shares"}


def seven_toy(d, sde, pop_mean, pop_cov):
    """The truth in the network's seven coordinates (or the marginal on ``SEVEN_SUBSETS[d]``): two Gaussians, an alias
    pair, the population's on the lighter one (0.3) as in toy B, the heavier (0.7) at other orders (φ_n higher by 0.5)
    with the other coordinates a little off; widths 0.05–0.2, moderate correlations (fixed seed). Its tilted Z is exact:
    the tilt depends on (φ_ν, φ_n) only, so each component's 2-D marginal is integrated against it on a grid."""
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import guided_flow as gf
    from gaia_asteroseismology.amortized import population_guidance as pg
    from gaia_asteroseismology.amortized.parameters import ParameterSpace
    space7 = ParameterSpace.from_prior(SEVEN_NAMES)
    i_nu7, i_n7, coords7 = pg._coordinates(space7)
    m_phi, _ = pg.phi_gaussian(coords7, pop_mean, pop_cov)
    base = np.array([0.2, 0.0, -0.3, 0.1, 0.0, 0.1, -0.1])
    m2 = base.copy()
    m2[[i_nu7, i_n7]] = m_phi + np.array([0.02, -0.02])
    m1 = base.copy()
    m1[[i_nu7, i_n7]] = m_phi + np.array([-0.05, 0.5])
    m1 += np.array([0.15, 0.0, 0.2, -0.1, 0.0, 0.05, 0.05])
    sd = np.array([0.15, 0.05, 0.12, 0.2, 0.08, 0.1, 0.1])
    a = np.random.default_rng(7).normal(size=(7, 7))
    c = a @ a.T
    c = 0.5 * c / np.sqrt(np.outer(np.diag(c), np.diag(c))) + 0.5 * np.eye(7)
    cov = c * np.outer(sd, sd)
    space = ParameterSpace.from_prior(SEVEN_SUBSETS[d])
    idx = [SEVEN_NAMES.index(nm) for nm in space.names]
    w, m, s = np.array([0.7, 0.3]), np.array([m1, m2])[:, idx], np.array([cov, cov])[:, idx][:, :, idx]
    truth = gf.mixture_score(w, m, s, sde, space.names)
    i_nu, i_n, coords = pg._coordinates(space)
    g = np.linspace(-3, 3, 1201)
    grid = jnp.asarray(np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2))
    lr = np.asarray(jax.vmap(lambda y: pg.log_ratio(y[0], y[1], coords, pop_mean, pop_cov))(grid))
    ii = [i_nu, i_n]
    marg = gf.mixture_score(w, m[:, ii], s[:, ii][:, :, ii], sde, ("x", "y"))
    lt = np.asarray(jax.vmap(lambda y: marg.log_pt(y, sde.epsilon))(grid)) + lr
    log_z = lt.max() + np.log(np.sum(np.exp(lt - lt.max())) * (g[1] - g[0]) ** 2)
    nets = wrong_networks(truth, sde, space.names)
    m_nu = m.copy()
    m_nu[:, i_nu] -= 10 * np.sqrt(s[:, i_nu, i_nu]) * np.sign(m_nu[:, i_nu])
    nets["nu10"] = gf.mixture_score(w, m_nu, s, sde, space.names)
    return space, truth, coords, i_nu, i_n, float(log_z), nets


def defensive_reference(ref, kind, i_n, sde, names, share=SEVEN_SHARE):
    """ρ with a defensive share: ``prior``, the training prior's Gaussian N(0, v_π I); ``alias``, ρ's main component
    made broad along φ_n alone (mean 0, variance v_π, uncorrelated), the direction in which aliases differ; ``both``,
    ``share`` of each."""
    from gaia_asteroseismology.amortized import guided_flow as gf
    m, s, w = np.asarray(ref.m), np.asarray(ref.s), np.asarray(ref.w)
    d = m.shape[1]
    k = int(np.argmax(w))
    am, asd = m[k:k + 1].copy(), s[k:k + 1].copy()
    am[0, i_n] = 0.0
    asd[0, i_n, :] = asd[0, :, i_n] = 0.0
    asd[0, i_n, i_n] = gf.PRIOR_VARIANCE
    extra = {"prior": [(np.zeros((1, d)), gf.PRIOR_VARIANCE * np.eye(d)[None])], "alias": [(am, asd)],
             "both": [(am, asd), (np.zeros((1, d)), gf.PRIOR_VARIANCE * np.eye(d)[None])]}[kind]
    total = share * len(extra)
    return gf.mixture_score(np.r_[w * (1 - total), [share] * len(extra)], np.concatenate([m] + [e[0] for e in extra]),
                            np.concatenate([s] + [e[1] for e in extra]), sde, names)


def run_seven(sde, pop_mean, pop_cov, d=7, cases=SEVEN_CASES, variants=SEVEN_VARIANTS, runs=SEVEN_RUNS):
    """Each variant against each case at dimension ``d``: Ẑ/Z, spread of log Ẑ, S1's median k̂, the weight on the
    population's mode (within 0.3 of it in (φ_ν, φ_n)), likelihood calls per particle."""
    import time

    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized import guided_flow as gf
    from gaia_asteroseismology.amortized import population_guidance as pg
    from gaia_asteroseismology.amortized.importance import psis
    space, truth, coords, i_nu, i_n, log_z_tilted, nets = seven_toy(d, sde, pop_mean, pop_cov)
    n = WRONG_PARTICLES
    mode = np.asarray(truth.m[1])[[i_nu, i_n]]

    def log_lpi(x):
        return truth.log_pt(x, sde.epsilon)
    out = {}
    for case in cases:
        blind = case == "blind"
        net = nets["missing" if blind else case]
        if blind:
            guide, log_z = gf.NoGuidance(), 0.0

            def log_tilt(x):
                return jnp.zeros((), x.dtype)
        else:
            guide, log_z = gf.guidance("tmpd", space, sde, pop_mean, pop_cov), log_z_tilted

            def log_tilt(x):
                return pg.log_ratio(x[i_nu], x[i_n], coords, pop_mean, pop_cov)

        def log_t(x, log_tilt=log_tilt):
            return log_lpi(x) + log_tilt(x)
        un, _ = gf.sample_with_density(net, None, gf.NoGuidance(), jax.random.PRNGKey(3), FIT_DRAWS, STEPS)
        fit = gf.fit_mixture(un, sde, space.names, n_components=3, inflate=1.2)
        levels, betas = gf.checkpoints(WRONG_STEPS, WRONG_CHECKPOINTS, WRONG_SIGMA, sde)
        out[case] = {}
        for v in variants:
            zs, on, calls, ks, t0 = [], [], [], [], time.time()
            for r in range(runs):
                key = jax.random.PRNGKey(3000 + r)
                if v == "S4f":
                    x, lw, lz, _, _ = gf.smc(net, None, guide, log_tilt, key, n, WRONG_STEPS, log_lpi=log_lpi,
                                             log_net=fit.log_pt, levels=levels, betas=betas, mh_moves=WRONG_MH)
                    c = 1 + len(levels) * (1 + WRONG_MH)
                else:
                    phi, lq = gf.sample_with_density(net, None, guide, key, n, STEPS)
                    phi, lq = np.asarray(phi, float), np.asarray(lq, float)
                    lw = np.asarray(jax.vmap(log_t)(jnp.asarray(phi))) - lq
                    if v == "S1":
                        x, lz, c = phi, lw.max() + np.log(np.mean(np.exp(lw - lw.max()))), 1
                        ks.append(float(psis(lw)[1]))
                    else:
                        ref = gf.fit_mixture(phi, sde, space.names, log_w=lw, n_components=2, inflate=2.0,
                                             min_ess=0.0 if v == "T0" else SEVEN_MIN_ESS)
                        kind = {"Td": "prior", "Ta": "alias", "Tb": "both"}.get(v)
                        if kind:
                            ref = defensive_reference(ref, kind, i_n, sde, space.names)
                        x0, lq0 = gf.mixture_sample(ref, jax.random.PRNGKey(5000 + r), n)
                        x, lw, lz, stages, _ = gf.tempered_smc(
                            x0, lq0, log_t, lambda y, ref=ref: ref.log_pt(y, sde.epsilon), jax.random.PRNGKey(7000 + r),
                            mh_moves=SEVEN_RW, sample_ref=lambda k, m, ref=ref: gf.mixture_sample(ref, k, m)[0],
                            independent_moves=SEVEN_INDEP)
                        c = 2 + stages * (SEVEN_RW + SEVEN_INDEP)
                x, lw = np.asarray(x, float), np.asarray(lw, float)
                ok = np.isfinite(lw)
                w = np.exp(lw[ok] - lw[ok].max())
                w /= w.sum()
                zs.append(float(lz))
                on.append(float(w @ (np.linalg.norm(x[ok][:, [i_nu, i_n]] - mode, axis=1) < 0.3)))
                calls.append(c)
            dd = np.array(zs) - log_z
            ratio = np.exp(dd)
            row = {"ratio": float(ratio.mean()), "ratio_se": float(ratio.std(ddof=1) / np.sqrt(runs)),
                   "spread": float(dd.std(ddof=1)), "on_mode": float(np.mean(on)), "calls": float(np.mean(calls)),
                   "khat": float(np.median(ks)) if ks else float("nan"), "seconds": (time.time() - t0) / runs}
            out[case][v] = row
            print(f"d{d} {case:8s} {v:4s}: " + ", ".join(f"{k} {val:.3g}" for k, val in row.items()), flush=True)
    return out


def seven_numbers(res, scaling) -> dict:
    cword = {"exact": "Exact", "nu10": "Nu", "shift10": "All", "missing": "Missing", "blind": "Blind"}
    vword = {"S1": "One", "S4f": "Fit", "T0": "TemperRaw", "T": "Temper", "Td": "TemperPrior", "Ta": "TemperAlias",
             "Tb": "TemperBoth"}
    out = {"tmsRuns": str(SEVEN_RUNS), "tmsRw": str(SEVEN_RW), "tmsIndep": str(SEVEN_INDEP),
           "tmsMinEss": f"{100 * SEVEN_MIN_ESS:.0f}", "tmsShare": f"{100 * SEVEN_SHARE:.0f}"}
    for case, row in res.items():
        for v, r in row.items():
            w = f"tms{cword[case]}{vword[v]}"
            out[f"{w}Ratio"] = f"{r['ratio']:.2f}"
            out[f"{w}RatioSe"] = f"{r['ratio_se']:.2f}"
            out[f"{w}Spread"] = f"{r['spread']:.2f}"
            out[f"{w}OnMode"] = f"{r['on_mode']:.2f}"
            out[f"{w}Calls"] = f"{r['calls']:.0f}"
            if v == "S1":
                out[f"{w}Khat"] = f"{r['khat']:.2f}"
    dword = {2: "Two", 4: "Four", 7: "Seven"}
    for d, rd in scaling.items():
        for case, row in rd.items():
            for v, r in row.items():
                w = f"tms{dword[d]}{cword[case]}{vword[v]}"
                out[f"{w}Ratio"] = f"{r['ratio']:.2f}"
                out[f"{w}RatioSe"] = f"{r['ratio_se']:.2f}"
                out[f"{w}Spread"] = f"{r['spread']:.2f}"
                out[f"{w}Calls"] = f"{r['calls']:.0f}"
    return out


def seven_figures(res, scaling):
    """ca06: at d = 7, each method against each case, Ẑ/Z (± its standard error) above, spread of log Ẑ below, calls
    per particle in the legend (the exact network's). ca07: T with both shares against the dimension, its likelihood
    calls per particle (left) and its spread of log Ẑ (right), one line per case."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    shown = ("S1", "S4f", "Td", "Ta", "Tb")
    colours = dict(zip(shown, ("tab:gray", "tab:olive", "tab:red", "tab:blue", "tab:purple"), strict=True))
    x = np.arange(len(SEVEN_CASES))
    with style(), plt.rc_context({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13}):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(13.0, 9.0), sharex=True)
        for i, v in enumerate(shown):
            off = (i - (len(shown) - 1) / 2) * 0.14
            r = [res[c][v] for c in SEVEN_CASES]
            a1.errorbar(x + off, [min(q["ratio"], 1.95) for q in r], [q["ratio_se"] for q in r], fmt="o", ms=7,
                        capsize=2, color=colours[v], label=f"{SEVEN_LABEL[v]} ({res['exact'][v]['calls']:.0f} calls)")
            a2.plot(x + off, [q["spread"] for q in r], "o", ms=8, color=colours[v])
        a1.axhline(1.0, color="k", lw=1.2)
        a1.set(ylabel=r"$\hat Z/Z$", ylim=(0, 2))
        a1.legend(frameon=False, fontsize=12, ncol=2, loc="upper left")
        a2.set(yscale="log", ylabel=r"spread of $\log\hat Z$")
        a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a2.set_xticks(x, [SEVEN_CASE_LABEL[c] for c in SEVEN_CASES])
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ca06_seven_dimensions.pdf", bbox_inches="tight")
        plt.close(fig)
        ds = sorted(scaling)
        cases = [c for c in SEVEN_CASES if all(c in scaling[d] for d in ds)]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
        for c in cases:
            a1.plot(ds, [scaling[d][c]["Tb"]["calls"] for d in ds], "o-", ms=8, lw=2,
                    label=SEVEN_CASE_LABEL[c].replace("\n", " "))
            a2.plot(ds, [scaling[d][c]["Tb"]["spread"] for d in ds], "o-", ms=8, lw=2)
        a1.set(xlabel="dimension", ylabel="likelihood calls per particle", xticks=ds, ylim=(0, None))
        a2.set(xlabel="dimension", ylabel=r"spread of $\log\hat Z$", xticks=ds, ylim=(0, None))
        a1.legend(frameon=False, fontsize=12)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ca07_seven_scaling.pdf", bbox_inches="tight")
        plt.close(fig)


def main():
    space, sde, coords, pop_mean, pop_cov, toys, _ = setup()
    if "seven" in sys.argv[1:]:
        res = run_seven(sde, pop_mean, pop_cov)
        scaling = {d: run_seven(sde, pop_mean, pop_cov, d, ("exact", "nu10", "missing", "blind"), ("S1", "Tb"))
                   for d in (2, 4)}
        scaling[7] = {c: {v: res[c][v] for v in ("S1", "Tb")} for c in ("exact", "nu10", "missing", "blind")}
        seven_figures(res, scaling)
        support.replace_numbers("tms", seven_numbers(res, scaling))
        return
    if "correct" in sys.argv[1:]:
        res = run_correct(space, sde, coords, pop_mean, pop_cov, toys["B"])
        correct_figure(res)
        support.replace_numbers("tmc", correct_numbers(res))
        return
    if "wrong" in sys.argv[1:]:
        res = run_wrong(space, sde, coords, pop_mean, pop_cov, toys["B"])
        wrong_figure(res)
        support.replace_numbers("tmw", wrong_numbers(res))
        return
    affine = affine_check(sde, space)
    print(f"affine flow: max |log q − exact| = {affine:.2g}", flush=True)
    res = {name: run_toy(name, head, space, sde, coords, pop_mean, pop_cov) for name, head in toys.items()}
    numbers = figures(res, write_numbers=True, affine=affine)
    print(len(numbers), "numbers written")


if __name__ == "__main__":
    main()
