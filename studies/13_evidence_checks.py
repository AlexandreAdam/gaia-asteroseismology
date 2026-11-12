"""
Step 13: are the evidences the integrals they claim to be? (M5.4f, DP13)

Every approximation of the per-star evidences (star_inference/class_evidence.py) is compared with a
more brute-force computation, on stars where the model is right:

  set        a self-challenge set drawn from the inference's own model (matching_inference: Gaussian
             noise, FoV offsets; classes constant, one mode, solar-like from their default priors)
  targeted   rows of set stars with a chosen signal: a strong coherent mode (its peak narrower than
             the 1/2T frequency step), red noise near the nu = 0 edge, a weak mode, a solar-like star
             at high nu_max, and a mode with outliers (an outlier mixture in the likelihood)

Checks, per star and class (mode, solar-like; constant is a single exact evaluation):
  1 amplitude   Laplace in ln sigma against a dense quadrature in ln sigma (301 points), on the 32
                most probable and 32 random cells; for the outlier star the quadrature re-runs the EM
                at every amplitude, so it also checks holding gamma fixed per cell
  2 resolution  log Z on the default grids and on grids refined in every direction
                (one mode: linewidth step 0.3 -> 0.15, frequency step /2; solar-like: ln nu_max steps
                /2 in the core and the tail, linewidth ratios 6 -> 12, Delta-nu factors 5 -> 9)
  3 coverage    solar-like nu_max tail +-4 -> +-6 sd of the outlier component
  4 the whole   nested sampling (dynesty, static, nlive 500, dlogz 0.05) over the continuous
                parameters with the same priors and the same JAX likelihood (EM at every call); the
                solar-like prior conditioned on every mode at a positive frequency, as the grid is

The nu_max tail (figure e02, data/evidence_tail.pkl, --rerun-tail): on the strong coherent star, the
solar-like likelihood as a function of nu_max, averaged over the other cell parameters with their prior
masses,

    l(nu_max) = log sum_{c, Gamma} w(c, Gamma) L(nu_max, c, Gamma) - log sum_{c, Gamma} w(c, Gamma),

on the whole prior range and, in a narrow window around its peak, at a step of 0.0005 in ln nu_max; and the
solar-like log Z for the tail truncated (the first version of the grid) and for tail steps 0.005-0.05,
against nested sampling on the same star (NS_COHERENT_SOLAR, from the first nested run, 2026-11-11).

Cached results: data/evidence_checks.pkl (--rerun). Figures e01, e02; numbers \\ev... in notes/numbers.tex;
write-up in notes/archive/evidence.tex (section "Checks: are the evidences right?").
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import multiprocessing as mp
import pickle
import sys
import time
import zlib

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from study_support import COLORS, DATA, FIGURES, apply_style, replace_numbers

CACHE = DATA / "evidence_checks.pkl"
SET_DIR = DATA / "evidence_checks" / "set"
N_SET = 12
SEED = 1300
N_LAPLACE_CELLS = 32
TARGETED = ["coherent, strong", "red noise", "mode, weak", "solar-like, high numax", "outliers"]
DEFAULT_GRID = dict(mode=dict(), solar=dict())
FINE_GRID = dict(mode=dict(ln_step=0.15, oversample=2.0),
                 solar=dict(ln_step=0.0025, tail_step=0.005, n_linewidth=12, n_dnu_factor=9))
WIDE_GRID = dict(mode=dict(), solar=dict(tail_width=6.0))
TAIL_CACHE = DATA / "evidence_tail.pkl"
TAIL_STEPS = (0.005, 0.01, 0.02, 0.05)
NS_COHERENT_SOLAR = (883.50, 0.16)   # solar-like log Z by nested sampling, "coherent, strong" (2026-11-11)


# ---------------------------------------------------------------- the stars
def make_set():
    from gaia_asteroseismology.validation.self_challenge import ChallengeConfig, make_self_challenge
    if not (SET_DIR / "lightcurves.h5").exists():
        make_self_challenge(SET_DIR, ChallengeConfig.matching_inference(n_stars=N_SET), seed=SEED)


def set_rows():
    """Rows, columns and priors of the set's stars (plain types: they go to worker processes)."""
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves, read_truth
    from gaia_asteroseismology.observations.unit_conversions import reference_flux
    truth = read_truth(SET_DIR / "truth.h5")["truth"]
    row = {int(s): i for i, s in enumerate(truth["source_id"])}
    lcf = read_lightcurves(SET_DIR / "lightcurves.h5", unit="relative_flux")
    out = []
    for j, src in enumerate(lcf.sources):
        lc = lcf.lightcurves[j]
        y = lc.value.copy()
        for b in (0, 1, 2):
            sel = lc.band == b
            if sel.any():
                y[sel] -= reference_flux(y[sel], lc.error[sel])
        i = row[src.source_id]
        out.append(dict(label=f"set {j}", cls=str(truth["variability_class"][i]), t=lc.t,
                        band=lc.band.astype(int), y=y, sigma=lc.error, fov=lc.epochs.fov.astype(int),
                        L=float(src.L), Teff=float(src.Teff), outliers=False))
    return out


def targeted_rows(base):
    """Targeted stars on the rows of the first set star (module docstring)."""
    from gaia_asteroseismology.population_inference.evidence_priors import class_priors
    from gaia_asteroseismology.population_inference.population_model import default_population
    from gaia_asteroseismology.simulation.waveforms import ModeSignal, SolarLikeSignal
    from gaia_asteroseismology.stars.solar_like import SolarLikeStar
    rng = np.random.default_rng(SEED + 1)
    t, band, sigma = base["t"], base["band"], base["sigma"]
    s_g = float(np.median(sigma[band == 0]))
    solar, _ = class_priors(default_population(), base["L"], base["Teff"])
    mu, sd = solar.log10_numax
    numax = 10 ** (mu + 1.0 * sd)
    signals = {"coherent, strong": ModeSignal(5 * s_g, 0.0437, 0.0),
               "red noise": ModeSignal(2 * s_g, 0.0, 0.004),
               "mode, weak": ModeSignal(0.4 * s_g, 0.021, 2e-4),
               "solar-like, high numax": SolarLikeSignal(SolarLikeStar(numax=numax, amp=2 * s_g, Q=20.0)),
               "outliers": ModeSignal(2 * s_g, 0.013, 1e-3)}
    out = []
    for label in TARGETED:
        y = sigma * rng.standard_normal(t.size) + signals[label].draw(t, band, rng)
        if label == "outliers":
            hit = rng.choice(t.size, 4, replace=False)
            y[hit] += rng.choice([-1, 1], 4) * rng.uniform(10, 30, 4) * sigma[hit]
        out.append(dict(base, label=label, cls=signals[label].variability_class, y=y,
                        outliers=label == "outliers"))
    return out


# ---------------------------------------------------------------- per star (worker)
def star_data(row):
    from gaia_asteroseismology.star_inference.class_evidence import StarData
    from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
    from gaia_asteroseismology.star_inference.object_nuisance import band_offsets, fov_offsets
    cols = band_offsets(row["band"]) + fov_offsets(row["band"], row["fov"])
    inst = (InstrumentModel(outlier_rate=0.02, outlier_scale=10.0, outlier_floor=0.3)
            if row["outliers"] else InstrumentModel())
    return StarData(row["t"], row["band"], row["y"], row["sigma"], cols.X, cols.prior_var,
                    instrument=inst)


def grids(star, solar, one, spec):
    from gaia_asteroseismology.star_inference.class_evidence import evidences
    from gaia_asteroseismology.star_inference.class_priors import one_mode_cells, solar_like_cells
    return evidences(star, solar, solar_like_cells(solar, **spec["solar"]), one,
                     one_mode_cells(star.T, **spec["mode"]))


def laplace_check(star, grid, prior, model_name, rng):
    """Laplace against a dense quadrature in ln sigma on the most probable and random cells."""
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.star_inference.class_evidence import _laplace
    from gaia_asteroseismology.star_inference.class_priors import LN10
    from gaia_asteroseismology.star_inference.signal_models import MODELS
    model = MODELS[model_name]
    mean_at = (lambda th: th[0]) if model_name == "solar_like" else (lambda th: None)
    post = grid.log_mass + grid.log_likelihood
    top = np.argsort(post)[::-1][:N_LAPLACE_CELLS]
    rest = rng.choice(np.flatnonzero(np.isfinite(post)), N_LAPLACE_CELLS, replace=False)
    out = []
    for c in np.concatenate([top, rest]):
        theta = tuple(float(v) for v in grid.values[c])
        mu = float(prior.amplitude.mean_log10(theta[0] if model_name == "solar_like" else None)) * LN10
        s = prior.amplitude.scatter * LN10
        u = np.linspace(mu - 7 * s, mu + 7 * s, 301)
        ll = np.asarray(jax.jit(jax.vmap(lambda v, th=theta: star.loglike(model, th, jnp.exp(v))))(u))
        quad = float(logsumexp(ll - 0.5 * ((u - mu) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi)))
                     + np.log(u[1] - u[0]))
        lap = float(_laplace(star, model, theta, prior.amplitude, mean_at, 6)[0])
        out.append((bool(c in top), lap - quad))
    return out


def nested(star, solar, one, model_name, rng):
    """log Z by nested sampling over the continuous parameters (module docstring)."""
    import dynesty
    import jax
    import jax.numpy as jnp

    from gaia_asteroseismology.star_inference.class_priors import LN10
    from gaia_asteroseismology.star_inference.signal_models import MODELS
    from gaia_asteroseismology.stars.solar_like import large_separation
    model = MODELS[model_name]
    loglike_j = jax.jit(lambda th, s: star.loglike(
        model, tuple(th[i] for i in range(th.shape[0])), s))

    if model_name == "mode":
        p_lo, p_hi = one.period_range
        q_lo, q_hi = one.q_range
        f_coh, f_rn, _ = one.fractions
        mu_u, s_u = one.amplitude.mean_log10() * LN10, one.amplitude.scatter * LN10

        def transform(x):
            period = np.exp(np.log(p_lo) + x[1] * np.log(p_hi / p_lo))
            if x[0] < f_coh:
                nu, gamma = 1.0 / period, 0.0
            elif x[0] < f_coh + f_rn:
                nu, gamma = 0.0, 1.0 / (np.pi * period)
            else:
                q = np.exp(np.log(q_lo) + x[2] * np.log(q_hi / q_lo))
                nu = 1.0 / period
                gamma = nu / np.sqrt(q**2 - 0.25)
            return np.array([nu, gamma, x[2], mu_u + s_u * norm.ppf(x[3])])

        ndim, valid = 4, (lambda th: True)
    else:
        mu, sd = solar.log10_numax
        wide = np.hypot(sd, solar.outlier_sd)
        mc, sc = solar.log10_dnu_factor
        r_lo, r_hi = solar.linewidth_ratio

        def transform(x):
            log_nu = mu + (sd if x[0] >= solar.outlier_fraction else wide) * norm.ppf(x[1])
            numax = 10**log_nu
            c = 10 ** (mc + sc * norm.ppf(x[2]))
            gamma = numax * np.exp(np.log(r_lo) + x[3] * np.log(r_hi / r_lo))
            u = float(solar.amplitude.mean_log10(numax)) * LN10 + solar.amplitude.scatter * LN10 \
                * norm.ppf(x[4])
            return np.array([numax, c, gamma, x[0], u])

        ndim = 5

        def valid(th):
            return th[0] - th[1] * large_separation(th[0]) > 0

    p = len(model.parameters)               # the transform pads to ndim; θ first, ln σ last

    def loglike(th):
        if not valid(th):
            return -1e300
        return float(loglike_j(jnp.asarray(th[:p]), jnp.exp(th[-1])))

    # the grid's prior is conditioned on valid cells: P(valid) by Monte Carlo on the prior
    draws = np.array([transform(x) for x in rng.random((20000, ndim))])
    p_valid = float(np.mean([valid(d) for d in draws]))
    sampler = dynesty.NestedSampler(loglike, transform, ndim, nlive=500,
                                    rstate=np.random.default_rng(int(rng.integers(1 << 31))))
    sampler.run_nested(dlogz=0.05, print_progress=False)
    res = sampler.results
    return dict(logz=float(res.logz[-1] - np.log(p_valid)), logzerr=float(res.logzerr[-1]),
                calls=int(np.sum(res.ncall)), p_valid=p_valid)


def check_star(row):
    """All checks for one star (runs in a worker process)."""
    from gaia_asteroseismology.population_inference.evidence_priors import class_priors
    from gaia_asteroseismology.population_inference.population_model import default_population
    t0 = time.time()
    rng = np.random.default_rng(zlib.crc32(row["label"].encode()))   # not hash(): randomised per process
    star = star_data(row)
    solar, one = class_priors(default_population(), row["L"], row["Teff"])
    out = dict(label=row["label"], cls=row["cls"], T=star.T, n_rows=int(star.t.size))
    base = grids(star, solar, one, DEFAULT_GRID)
    fine = grids(star, solar, one, FINE_GRID)
    wide = grids(star, solar, one, WIDE_GRID)
    out["log_z_constant"] = base["constant"].log_evidence
    for name, prior in (("mode", one), ("solar_like", solar)):
        out[f"{name}_default"] = base[name].log_evidence
        out[f"{name}_fine"] = fine[name].log_evidence
        out[f"{name}_wide"] = wide[name].log_evidence
        out[f"{name}_cells"] = (base[name].values.shape[0], fine[name].values.shape[0])
        out[f"{name}_laplace"] = laplace_check(star, base[name], prior, name, rng)
        out[f"{name}_nested"] = nested(star, solar, one, name, rng)
    out["seconds"] = time.time() - t0
    print(f"{row['label']:24s} {out['seconds']:5.0f} s", flush=True)
    return out


def run_all(rows):
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(len(rows), max(1, os.cpu_count() // 2))) as pool:
        return pool.map(check_star, rows, chunksize=1)


# ---------------------------------------------------------------- the nu_max tail
def conditional_on_numax(g):
    """l(nu_max): the cell likelihood averaged over (c, Gamma) with their prior masses (docstring)."""
    numax = g.values[:, 0]
    keys, inv = np.unique(numax, return_inverse=True)
    num = np.full(keys.size, -np.inf)
    den = np.full(keys.size, -np.inf)
    np.logaddexp.at(num, inv, g.log_mass + g.log_likelihood)
    np.logaddexp.at(den, inv, g.log_mass)
    return keys, num - den


def tail_diagnostic():
    """The solar-like class on the strong coherent star across the nu_max prior (module docstring)."""
    import dataclasses

    from gaia_asteroseismology.population_inference.evidence_priors import class_priors
    from gaia_asteroseismology.population_inference.population_model import default_population
    from gaia_asteroseismology.star_inference.class_evidence import class_grid
    from gaia_asteroseismology.star_inference.class_priors import solar_like_cells
    make_set()
    row = [r for r in targeted_rows(set_rows()[0]) if r["label"] == "coherent, strong"][0]
    star = star_data(row)
    solar, _ = class_priors(default_population(), row["L"], row["Teff"])
    out = dict(log10_numax=solar.log10_numax, outlier_fraction=solar.outlier_fraction,
               outlier_sd=solar.outlier_sd, constant=star.constant_loglike(), log_z={}, profiles={})
    for label, kw in [("truncated", dict(tail_width=0.0))] + [(f"{h:g}", dict(tail_step=h))
                                                             for h in TAIL_STEPS]:
        g = class_grid(star, "solar_like", solar_like_cells(solar, **kw), solar.amplitude)
        out["log_z"][label] = (g.log_evidence, int(g.values.shape[0]))
        out["profiles"][label] = conditional_on_numax(g)
        print(f"tail {label:10s} log Z {g.log_evidence:9.3f}", flush=True)
    x, ll = out["profiles"][f"{TAIL_STEPS[0]:g}"]
    peak = x[np.argmax(ll)]
    # a narrow window at a step of 0.0005: a prior centred on the peak, no outlier component
    zoom = dataclasses.replace(solar, log10_numax=(np.log10(peak), 0.01), outlier_fraction=0.0)
    g = class_grid(star, "solar_like", solar_like_cells(zoom, width=4.0, ln_step=0.0005, tail_width=0.0),
                   solar.amplitude)
    out["zoom"] = conditional_on_numax(g)
    out["signal_frequency"] = 0.0437                       # targeted_rows: ModeSignal(5 s_G, 0.0437, 0)
    return out


def tail_figure(d):
    """Figure e02: (a) prior, likelihood and their product across nu_max; (b) the peak; (c) log Z."""
    from gaia_asteroseismology.conventions import per_day_to_microhertz
    from gaia_asteroseismology.star_inference.class_priors import SolarLikePrior
    apply_style()
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16,
                         "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13})
    mu, s = d["log10_numax"]
    x, ll = d["profiles"][f"{TAIL_STEPS[0]:g}"]
    f = per_day_to_microhertz(x)
    prior = SolarLikePrior((mu, s), None, d["outlier_fraction"], d["outlier_sd"])
    log_prior = np.log(prior.log10_numax_density(np.log10(x)))
    integrand = ll + log_prior
    fig = plt.figure(figsize=(13, 10.5))
    top = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.38, wspace=0.28)
    # (a) the three curves on one axis, each relative to its own maximum [nats]
    ax = fig.add_subplot(top[0, :])
    lo, hi = per_day_to_microhertz(10 ** (mu - 4 * s)), per_day_to_microhertz(10 ** (mu + 4 * s))
    ax.axvspan(lo, hi, color="0.9", zorder=0)
    ax.text(np.sqrt(lo * hi), 2.5, "old grid", ha="center", fontsize=15, color="0.35")
    ax.plot(f, log_prior - log_prior.max(), color=COLORS[2], lw=2.2, label="prior")
    ax.plot(f, ll - ll.max(), color=COLORS[0], lw=1.6, label="likelihood")
    ax.plot(f, integrand - integrand.max(), color="k", lw=2.2, label="prior × likelihood")
    f_mode = per_day_to_microhertz(d["signal_frequency"])
    ax.annotate("the star's\nmode", (f_mode, 0.5), (f_mode * 2.2, 3), fontsize=14, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.set_xscale("log")
    ax.set_ylim(-48, 6)
    ax.set_xlabel(r"$\nu_{\max}$ [$\mu$Hz]")
    ax.set_ylabel("log, relative to its peak")
    ax.legend(loc="lower left", frameon=True)
    ax.set_title(r"(a) what the evidence integrates over $\nu_{\max}$")
    # (b) the peak, and the points each grid step evaluates
    ax = fig.add_subplot(top[1, 0])
    xz, lz = d["zoom"]
    ref = lz.max()
    ax.plot(per_day_to_microhertz(xz), lz - ref, color="0.3", lw=1.5, label="exact")
    for k, h in enumerate(TAIL_STEPS[1:]):
        xs, ls = d["profiles"][f"{h:g}"]
        sel = (xs >= xz.min()) & (xs <= xz.max())
        ax.plot(per_day_to_microhertz(xs[sel]), ls[sel] - ref - 0 * k, "o", ms=7 + 3 * k, mfc="none",
                mew=1.8, color=COLORS[(k + 1) % len(COLORS)], label=f"step {h:g}")
    ax.set_ylim(-20, 2)
    ax.set_xlabel(r"$\nu_{\max}$ [$\mu$Hz]")
    ax.set_ylabel("log likelihood, relative")
    ax.legend(loc="upper left", frameon=True, fontsize=12)
    ax.set_title("(b) the peak, and where grids sample it")
    # (c) the evidence
    ax = fig.add_subplot(top[1, 1])
    labels = ["truncated"] + [f"{h:g}" for h in TAIL_STEPS]
    z = np.array([d["log_z"][k][0] for k in labels])
    ns, ns_err = NS_COHERENT_SOLAR
    ax.axhspan(ns - ns_err, ns + ns_err, color=COLORS[1], alpha=0.35, lw=0)
    ax.text(0.2, 0.8, "nested sampling", ha="left", fontsize=13, color="0.25")
    ax.plot(range(len(labels)), z - ns, "o", ms=9, color=COLORS[0])
    ax.axhline(0, color=COLORS[1], lw=1)
    ax.set_ylim(-22, 3)
    ax.set_xticks(range(len(labels)), ["old", "0.005", "0.01", "0.02", "0.05"])
    ax.set_xlabel("tail step")
    ax.set_ylabel(r"grid $-$ nested sampling [nats]")
    ax.set_title(r"(c) the evidence, $\log Z$")
    fig.savefig(FIGURES / "e02_numax_tail.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- summary
def main():
    if TAIL_CACHE.exists() and "--rerun-tail" not in sys.argv:
        tail = pickle.loads(TAIL_CACHE.read_bytes())
    else:
        tail = tail_diagnostic()
        TAIL_CACHE.write_bytes(pickle.dumps(tail))
    tail_figure(tail)
    if "--tail" in sys.argv:
        return
    t0 = time.time()
    if CACHE.exists() and "--rerun" not in sys.argv:
        results = pickle.loads(CACHE.read_bytes())
    else:
        make_set()
        rows = set_rows()
        rows = rows + targeted_rows(rows[0])
        if "--quick" in sys.argv:
            rows = rows[:1] + rows[-1:]
        results = run_all(rows)
        if "--quick" not in sys.argv:
            CACHE.write_bytes(pickle.dumps(results))
    summarise(results)
    print(f"done in {time.time() - t0:.0f} s")


def summarise(results):
    print(f"{'star':24s} {'class':6s} " + " ".join(f"{h:>9s}" for h in
          ("B_default", "fine-def", "wide-def", "NS-def", "NS err", "max|lap|")))
    num, d_ns, d_fine, d_wide, lap_top, lap_rest = {}, [], [], [], [], []
    for r in results:
        for name, short in (("mode", "mode"), ("solar_like", "solar")):
            ns = r[f"{name}_nested"]
            lap = np.array([v for _, v in r[f"{name}_laplace"]])
            top = np.array([v for k, v in r[f"{name}_laplace"] if k])
            d = (r[f"{name}_default"], r[f"{name}_fine"] - r[f"{name}_default"],
                 r[f"{name}_wide"] - r[f"{name}_default"], ns["logz"] - r[f"{name}_default"])
            print(f"{r['label']:24s} {short:6s} {d[0] - r['log_z_constant']:9.2f} {d[1]:9.3f} "
                  f"{d[2]:9.3f} {d[3]:9.3f} {ns['logzerr']:9.3f} {np.max(np.abs(lap)):9.3f}")
            d_fine.append(d[1])
            d_wide.append(d[2])
            d_ns.append((r["label"], name, d[3], ns["logzerr"]))
            lap_top.extend(top.tolist())
            lap_rest.extend(lap[len(top):].tolist())
    figure(results, d_ns, lap_top, lap_rest)
    ns = np.array([v for *_, v, _ in d_ns])
    num.update(evNStars=len(results), evMaxNested=f"{np.max(np.abs(ns)):.2f}",
               evMedianNested=f"{np.median(np.abs(ns)):.2f}",
               evMaxFine=f"{np.max(np.abs(d_fine)):.2f}", evMaxWide=f"{np.max(np.abs(d_wide)):.3f}",
               evMaxLaplaceTop=f"{np.max(np.abs(lap_top)):.3f}",
               evMaxLaplaceAll=f"{np.max(np.abs(lap_top + lap_rest)):.3f}")
    replace_numbers("ev", num)


def figure(results, d_ns, lap_top, lap_rest):
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    ax = axes[0]
    labels = [r["label"] for r in results]
    x = np.arange(len(labels))
    for k, (name, lab) in enumerate((("mode", "one mode"), ("solar_like", "solar-like"))):
        vals = [(d, e) for lbl, nm, d, e in d_ns if nm == name]
        ax.errorbar(x + (k - 0.5) * 0.25, [v for v, _ in vals], [e for _, e in vals], fmt="o",
                    color=COLORS[k], capsize=2, label=lab)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel(r"$\log Z_{\rm nested} - \log Z_{\rm grid}$")
    ax.set_title("the whole integral: nested sampling")
    ax.legend(fontsize=9)
    ax = axes[1]
    for k, (name, lab) in enumerate((("mode", "one mode"), ("solar_like", "solar-like"))):
        fine = [r[f"{name}_fine"] - r[f"{name}_default"] for r in results]
        ax.plot(x + (k - 0.5) * 0.25, fine, "o", color=COLORS[k], label=lab)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel(r"$\log Z_{\rm fine} - \log Z_{\rm default}$")
    ax.set_title("grid resolution")
    ax = axes[2]
    bins = np.linspace(-0.2, 0.2, 41)
    ax.hist(np.clip(lap_top, -0.2, 0.2), bins, histtype="step", color=COLORS[0],
            label="most probable cells")
    ax.hist(np.clip(lap_rest, -0.2, 0.2), bins, histtype="step", color=COLORS[2], label="random cells")
    ax.set_xlabel(r"Laplace $-$ quadrature [nats] (clipped at $\pm0.2$)")
    ax.set_ylabel("cells")
    ax.set_title(r"the amplitude: Laplace in $\ln\sigma$")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "e01_evidence_checks.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
