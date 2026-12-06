"""
Study 39 v2: E4's head trained to 2 × 10⁶ steps, measured as it trains on the stars that matter; the averaging width swept
(T1.3f; lab notebook A32).

v1 (``39_training_curve.py``) trained to 5 × 10⁵ steps and found every per-star measure still improving at the end
(density error 148 → 14 nats from 25k steps, efficiency 0.016 → 0.14), the loss blind where it happens (its low-noise
levels sit at their floor, the dimension), the wide encoder no detectable gain, RK4 at 128 steps equal to the 512-step
reference, and 16 stars too few for anything but the trend. v2:

* **probe stars** (``tasks.head_probe``): 200 stars drawn as the head is trained, inside T1's domain, with a signal
  A/σ̃ ≥ 3, spread log-uniformly over A/σ̃ (faint stars, whose posterior is the prior, say nothing about efficiency);
  the first 50 spread the same way get the exact posterior once, on CPU nodes (the chains serve every run);
* **the probe during training**: at every checkpoint (every 5 × 10⁴ steps) the 50 chained stars measured with Heun at
  32 steps (v1: within about a nat of the reference): efficiency, PSIS's k̂, the coverage of the main mode, density
  error, width ratio, PQMass, and the three outcomes per star (good; covered but costly, which importance sampling
  corrects at a price; not covered, which it cannot: the exact tier). The run reports the progress the loss cannot
  show;
* **the 200 stars** at 0.25, 0.5, 1 and 2 × 10⁶ steps under the reference (RK4 at 512 steps) and Heun at 32, the same noise:
  the efficiency and the share of stars below 5 % (the exact tier's share: ±3 % from 200 stars at the ~25 % of v1);
* **the averaging width** (post-hoc EMA, Karras et al. 2024): the average of each relative width σ_rel ∈ {0.01, 0.02,
  0.03, 0.05, 0.07, 0.10, 0.15, 0.20} synthesized after training from the snapshots of the two tracked widths (0.05,
  0.10) and evaluated on the 200 stars, at 2 × 10⁶ steps for v2 and, at once, at 5 × 10⁵ steps for v1 (its snapshots are on
  ceph). Each synthesis's profile error is kept: a width the snapshots cannot represent is flagged, not trusted.

On the cluster:

  chains     50 CPU tasks (``exact-chains``): one probe star's exact chain each, 32 walkers × 1000 steps
             (1–2 min on a laptop core). 1 CPU, 4 GB, 30 min. Writes chain_<k>.npz (~30 kB).
  train      one task, after chains (``train-posterior --probe-run``): E4's configuration, 2 × 10⁶ steps (0.065 s a
             step in v1: ~36 h, the probe ~3 min at each of 40 checkpoints: ~2 h), library and validation from
             m10-heldout-v2. 1 A100, 13 CPUs, 24 GB, 48 h (stops itself at 47 h; ``resubmit`` continues, also if the
             partition allows less). Writes model_00/ (40 checkpoints and 80 snapshots of ~23 MB: ~2.8 GB).
  ema-v1     8 GPU tasks, after chains (``probe-head``): v1's head at 5 × 10⁵ steps, one averaging width each, on
             the 200 stars with Heun at 32 steps. 1 A100, 1 CPU, 16 GB, 1 h.
  reference  4 GPU tasks, after train: the checkpoint at 0.25, 0.5, 1, 2 × 10⁶ steps on the 200 stars, RK4 512 and Heun 32.
             1 A100, 1 CPU, 16 GB, 3 h.
  ema        8 GPU tasks, after train: v2's head at 2 × 10⁶ steps, one averaging width each, as ema-v1.
  summary    the probes into probes.npz with the training's validation.json (``probe-summary``): what is fetched.

Figures ai01 (the probe along the training), ai02 (the averaging width), ai03 (the reference against Heun 32 on 200
stars), ai04 (efficiency and density error against the training step and against the averaging width at the last
step: the median and the middle half of the stars), ai05 (four stars, the head's draws against the exact posterior);
numbers ``tcl…``.

Usage (Alexandre submits; needs m10-heldout-v2 and training-curve-v1 on ceph):

    gaia-seismo-jobs plan studies/39_training_curve_v2.py --machine <profile>
    gaia-seismo-jobs submit training-curve-v2 --context --resources
    gaia-seismo-jobs fetch training-curve-v2
    gaia-seismo-jobs figures studies/39_training_curve_v2.py

``run(local=True)``: tiny sizes on the laptop (tests).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage
from gaia_asteroseismology.tasks.head_probe import outcomes

NAME = "training-curve-v2"
STEPS, CHECKPOINT_EVERY = 2_000_000, 50_000
REFERENCE_STEPS = "250000,500000,1000000,2000000"
SIGMAS = "0.01,0.02,0.03,0.05,0.07,0.1,0.15,0.2"
N_SIGMAS = len(SIGMAS.split(","))
PROBE = {"prior": "t1-v1", "n_probe": 200, "n_chain": 50, "snr_min": 3.0, "n_candidates": 3000, "n_positions": 2000, "seed": 39}
TINY_PROBE = {"prior": "t1-v1", "n_probe": 4, "n_chain": 2, "snr_min": 1.0, "n_candidates": 300, "n_positions": 200, "seed": 39}
TRAIN = {"prior": "t1-v1", "source_run": "m10-heldout-v2", "steps": STEPS, "checkpoint_every": CHECKPOINT_EVERY, "domain": "t1-box",
         "max_minutes": 2820.0, "probe_run": NAME}
TINY_TRAIN = {"prior": "t1-v1", "source_run": "", "library_stage": "", "validation_stage": "", "steps": 8, "checkpoint_every": 4,
              "batch": 4, "n_workers": 0, "head_width": 16, "head_blocks": 1, "encoder_width": 16, "encoder_depth": 1,
              "encoder_heads": 2, "summary": 8, "warmup": 2, "domain": "t1-box", "probe_run": NAME}
# A chain: 61–97 s on a laptop core at full settings (2026-11-19, three probe stars; τ 40–53 steps, ~600 draws kept)
CHAINS_CPU = {"cpus_per_task": 1, "mem": "4G", "time": "00:30:00"}
TRAIN_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 13, "mem": "24G",
             "time": "48:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
# 200 stars × 256 draws and densities: Heun 32 ~1.6 s a star and the exact likelihood ~1.9 s on a laptop core; RK4 512
# four times RK4 128's 8.4 s. GPU caps with room.
EMA_GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
           "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
REFERENCE_GPU = {**EMA_GPU, "time": "03:00:00"}
SUMMARY = {"cpus_per_task": 1, "mem": "4G", "time": "00:10:00"}
TAIL = 0.05                     # efficiency below which a star counts in the tail (the exact tier)
BIG_STYLE = {"font.size": 19, "axes.labelsize": 22, "xtick.labelsize": 18, "ytick.labelsize": 18,
             "legend.fontsize": 18}


def run(local: bool = False) -> Run:
    probe = TINY_PROBE if local else PROBE
    train = {**(TINY_TRAIN if local else TRAIN)}
    steps = "4,8" if local else REFERENCE_STEPS
    final = "8" if local else str(STEPS)
    sigmas = "0.05,0.1" if local else SIGMAS
    solvers = "rk4:8,heun:4" if local else "rk4:512,heun:32"
    cheap = "heun:4" if local else "heun:32"
    n_ref, n_sig = len(steps.split(",")), len(sigmas.split(","))
    res = (lambda r: {}) if local else (lambda r: r)
    stages = [
        Stage("chains", "exact-chains", {**probe, **({"n_walkers": 8, "n_steps": 40, "n_burn": 10} if local else {})},
              count=probe["n_chain"], resources=res(CHAINS_CPU)),
        Stage("train", "train-posterior", train, resources=res(TRAIN_GPU), depends_on=("chains",)),
        Stage("reference", "probe-head", {**probe, "at_steps": steps, "sigma_rels": "0", "solvers": solvers,
                                          **({"n_head": 32} if local else {})},
              count=n_ref, resources=res(REFERENCE_GPU), depends_on=("train",)),
        Stage("ema", "probe-head", {**probe, "at_steps": final, "sigma_rels": sigmas, "solvers": cheap,
                                    **({"n_head": 32} if local else {})},
              count=n_sig, resources=res(EMA_GPU), depends_on=("train",)),
    ]
    summary_stages, counts = ["reference", "ema"], [n_ref, n_sig]
    if not local:
        stages.append(Stage("ema-v1", "probe-head", {**probe, "source_run": "training-curve-v1", "at_steps": "500000",
                                                     "sigma_rels": sigmas, "solvers": cheap},
                            count=n_sig, resources=EMA_GPU, depends_on=("chains",)))
        summary_stages.append("ema-v1")
        counts.append(n_sig)
    stages.append(Stage("summary", "probe-summary", {"stages": ",".join(summary_stages),
                                                     "counts": ",".join(map(str, counts)),
                                                     "copy": "train/model_00/validation.json",
                                                     "chains_stage": "chains", "n_chain": probe["n_chain"]},
                        resources=res(SUMMARY), depends_on=tuple(summary_stages)))
    return Run(NAME, tuple(stages), description="Study 39 v2: E4's head to 1e6 steps with a probe of 50 high-S/N "
               "stars at every checkpoint, 200 at three, and the averaging width swept (v2 and v1)")


def load(summary_dir) -> tuple[dict, list]:
    """The probes as {stage: [dict per index]} and the training's history."""
    import json
    with np.load(Path(summary_dir) / "probes.npz") as f:
        flat = {k: f[k] for k in f.files}
    probes: dict = {}
    for key, value in flat.items():
        stage, i, name = key.split("/", 2)
        probes.setdefault(stage, {}).setdefault(int(i), {})[name] = value
    probes = {s: [d[i] for i in sorted(d)] for s, d in probes.items()}
    record = Path(summary_dir) / "validation.json"
    return probes, (json.loads(record.read_text()) if record.exists() else [])


def study_support():
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        import study_support as support
    except ImportError as err:
        print(f"(no figures or numbers: {err}; install the studies extra)")
        return None
    finally:
        sys.path.remove(str(Path(__file__).parent))
    return support


def tail(eff) -> float:
    eff = np.asarray(eff, float)
    return float(np.mean(eff[np.isfinite(eff)] < TAIL))


def sweep(rows) -> dict:
    """The averaging width's sweep: per width the median efficiency, the tail's share, the median density error and
    the synthesis's profile error (solver 0)."""
    order = np.argsort([float(r["sigma_rel"]) for r in rows])
    rows = [rows[i] for i in order]
    return {"sigma": np.array([float(r["sigma_rel"]) for r in rows]),
            "efficiency": np.array([np.nanmedian(r["0/efficiency"]) for r in rows]),
            "tail": np.array([tail(r["0/efficiency"]) for r in rows]),
            "density": np.array([np.nanmedian(r["0/density_error"]) for r in rows]),
            "profile_error": np.array([float(r["profile_error"]) for r in rows])}


def numbers(probes, history) -> dict:
    out = {}
    rec = [h["probe"] for h in history if h.get("probe")]
    if rec:
        out.update({"tclProbeUncoveredLast": f"{100 * rec[-1]['share_uncovered']:.0f}",
                    "tclProbeCostlyLast": f"{100 * rec[-1]['share_costly']:.0f}",
                    "tclProbeGoodLast": f"{100 * rec[-1]['share_good']:.0f}",
                    "tclProbeKhatLast": f"{rec[-1]['khat_median']:.2f}",
                    "tclProbeEffLast": f"{rec[-1]['efficiency_median']:.3f}",
                    "tclProbeTailLast": f"{100 * rec[-1]['tail_below_005']:.0f}",
                    "tclProbeDensityLast": f"{rec[-1]['density_error_median']:.0f}",
                    "tclProbeChiLast": f"{rec[-1]['pqm_chi2_median']:.0f}",
                    "tclProbeRatioLast": f"{rec[-1]['width_ratio_median']:.2f}",
                    "tclProbeEffFirst": f"{rec[0]['efficiency_median']:.3f}",
                    "tclProbeDensityFirst": f"{rec[0]['density_error_median']:.0f}",
                    "tclProbeTailFirst": f"{100 * rec[0]['tail_below_005']:.0f}",
                    "tclProbeUncoveredFirst": f"{100 * rec[0]['share_uncovered']:.0f}",
                    "tclProbeGoodFirst": f"{100 * rec[0]['share_good']:.0f}",
                    "tclProbeRatioFirst": f"{rec[0]['width_ratio_median']:.2f}",
                    "tclProbeChiFirst": f"{rec[0]['pqm_chi2_median']:.0f}",
                    "tclProbeDensityMid": next((f"{r['probe']['density_error_median']:.0f}" for r in history
                                                 if r.get('probe') and r['step'] >= 1_000_000), "--"),   # a short run has none
                    "tclProbeStars": str(int(rec[-1].get('n_stars', 50)))})
    for r in probes.get("reference", []):
        tag = {250_000: "Quarter", 500_000: "Half", 1_000_000: "One", 2_000_000: "Two"}.get(int(r["step"]), "Other")
        out[f"tclRef{tag}Eff"] = f"{np.nanmedian(r['0/efficiency']):.3f}"
        out[f"tclRef{tag}Tail"] = f"{100 * tail(r['0/efficiency']):.0f}"
        out[f"tclRef{tag}EffCheap"] = f"{np.nanmedian(r['1/efficiency']):.3f}"
        o = outcomes(r["0/efficiency"], r["0/khat"], r["0/coverage"])
        out[f"tclRef{tag}Uncovered"] = f"{100 * o['uncovered']:.0f}"
        out[f"tclRef{tag}Costly"] = f"{100 * o['costly']:.0f}"
    for stage, tag in (("ema", "Ema"), ("ema-v1", "EmaOne")):
        if stage in probes:
            s = sweep(probes[stage])
            ok = s["profile_error"] < 0.05
            best = int(np.argmax(np.where(ok, s["efficiency"], -np.inf)))
            out.update({f"tcl{tag}Best": f"{s['sigma'][best]:g}", f"tcl{tag}BestEff": f"{s['efficiency'][best]:.3f}",
                        f"tcl{tag}DefaultEff": f"{s['efficiency'][np.argmin(abs(s['sigma'] - 0.05))]:.3f}"})
    return out


def step_axis(ax, steps):
    """Training steps on a log axis, labelled "25k" … "2M", crowded labels left out (as v1's figures)."""
    from matplotlib.ticker import NullFormatter, NullLocator
    ax.set_xscale("log")
    shown = [s for s in (2.5e4, 5e4, 1e5, 2e5, 5e5, 1e6, 2e6) if min(steps) <= s <= max(steps)]
    ax.set_xticks(shown)
    ax.set_xticklabels([f"{s / 1e3:g}k" if s < 1e6 else f"{s / 1e6:g}M" for s in shown])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("training steps")


def figure_probe(history, support):
    import matplotlib.pyplot as plt
    rec = [h for h in history if h.get("probe")]
    if not rec:
        return
    steps = np.array([h["step"] for h in rec], float)
    p = [h["probe"] for h in rec]
    panels = (("efficiency_median", "median efficiency", True), ("tail_below_005", r"share with efficiency $<5\,\%$", False),
              ("density_error_median", "density error [nats]", True), ("width_ratio_median", "head width / exact",
                                                                        False), ("pqm_chi2_median", r"PQMass $\chi^2$",
                                                                                 False))
    with plt.rc_context(BIG_STYLE):
        fig, grid = plt.subplots(2, 3, figsize=(17, 10.5))
        axes = grid.ravel()
        for ax, (key, label, log) in zip(axes, panels):
            ax.plot(steps, [q[key] for q in p], marker="o", lw=3, color=support.COLORS[0])
            ax.set_ylabel(label)
            if log:
                ax.set_yscale("log")
            step_axis(ax, steps)
        axes[3].axhline(1.0, color="k", lw=1.5, ls=":")
        axes[4].axhline(31.0, color="k", lw=1.5, ls=":")
        for c, (key, name) in enumerate((("share_good", "good"), ("share_costly", "covered, costly"),
                                         ("share_uncovered", "not covered"))):
            axes[5].plot(steps, [q[key] for q in p], marker="o", lw=3, color=support.COLORS[c], label=name)
        axes[5].set(ylabel="share of stars", ylim=(0, 1))
        axes[5].legend(frameon=False)
        step_axis(axes[5], steps)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ai01_probe_training.pdf")
        plt.close(fig)


def figure_sweep(probes, support):
    import matplotlib.pyplot as plt
    arms = [(s, n) for s, n in (("ema", "v2, 2M steps"), ("ema-v1", "v1, 500k steps")) if s in probes]
    if not arms:
        return
    with plt.rc_context(BIG_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
        for c, (stage, name) in enumerate(arms):
            s = sweep(probes[stage])
            ok = s["profile_error"] < 0.05
            for ax, key in zip(axes, ("efficiency", "tail", "density")):
                ax.plot(s["sigma"], s[key], lw=3, color=support.COLORS[c], label=name)
                ax.plot(s["sigma"][ok], s[key][ok], "o", ms=9, color=support.COLORS[c])
                ax.plot(s["sigma"][~ok], s[key][~ok], "x", ms=11, mew=3, color=support.COLORS[c])
        for ax, label in zip(axes, ("median efficiency", "share below 5 %", "density error [nats]")):
            ax.axvline(0.05, color="k", lw=1.5, ls=":")
            ax.set(xlabel=r"averaging width $\sigma_{\rm rel}$", ylabel=label, xscale="log")
        axes[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ai02_ema_sweep.pdf")
        plt.close(fig)


def figure_reference(probes, support):
    import matplotlib.pyplot as plt
    rows = probes.get("reference", [])
    if not rows:
        return
    with plt.rc_context(BIG_STYLE):
        fig, axes = plt.subplots(1, len(rows), figsize=(6 * len(rows), 5.8), squeeze=False)
        for ax, r in zip(axes[0], rows):
            e0, e1 = np.asarray(r["0/efficiency"]), np.asarray(r["1/efficiency"])
            ax.loglog(e0, e1, "o", ms=6, color=support.COLORS[0], alpha=0.7)
            ax.plot([1e-3, 1], [1e-3, 1], color="k", lw=1.5, ls=":")
            step = int(r["step"])
            ax.set(xlabel="efficiency, RK4 512", ylabel="efficiency, Heun 32")
            ax.set_title(f"{step / 1e3:g}k steps" if step < 1_000_000 else f"{step / 1e6:g}M steps", fontsize=20)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ai03_reference_solver.pdf")
        plt.close(fig)


def spread(values) -> tuple[float, float, float]:
    """Median and the middle half (25th, 75th percentiles) over stars, NaNs left out."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return tuple(np.percentile(v, [50, 25, 75])) if v.size else (np.nan, np.nan, np.nan)


def figure_summary(probes, history, support):
    """Efficiency and density error against the training step (the probe's 50 stars, every checkpoint) and against
    the averaging width at the last step (the 200 stars): the median and the middle half of the stars."""
    import matplotlib.pyplot as plt
    rec = [h for h in history if h.get("probe")]
    arms = [(st, name) for st, name in (("ema", "v2, 2M steps"), ("ema-v1", "v1, 500k steps")) if st in probes]
    if not rec and not arms:
        return
    keys = (("efficiency", "importance efficiency"), ("density_error", "density error [nats]"))
    with plt.rc_context(BIG_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))
        if rec:
            steps = np.array([h["step"] for h in rec], float)
            for ax, (key, label) in zip(axes[0], keys):
                m = np.array([spread(h["probe"][key]) for h in rec])
                ax.fill_between(steps, m[:, 1], m[:, 2], color=support.COLORS[0], alpha=0.25, lw=0)
                ax.plot(steps, m[:, 0], marker="o", lw=3, color=support.COLORS[0])
                ax.set(ylabel=label, yscale="log")
                step_axis(ax, steps)
        for c, (stage, name) in enumerate(arms):
            rows = sorted(probes[stage], key=lambda r: float(r["sigma_rel"]))
            sig = np.array([float(r["sigma_rel"]) for r in rows])
            bad = np.array([float(r["profile_error"]) >= 0.05 for r in rows])
            for ax, (key, label) in zip(axes[1], keys):
                m = np.array([spread(r[f"0/{key}"]) for r in rows])
                ax.fill_between(sig, m[:, 1], m[:, 2], color=support.COLORS[c], alpha=0.2, lw=0)
                ax.plot(sig, m[:, 0], lw=3, color=support.COLORS[c], label=name)
                ax.plot(sig[~bad], m[~bad, 0], "o", ms=9, color=support.COLORS[c])
                ax.plot(sig[bad], m[bad, 0], "x", ms=12, mew=3, color=support.COLORS[c])
        for ax, (key, label) in zip(axes[1], keys):
            ax.axvline(0.05, color="k", lw=1.5, ls=":")
            ax.set(xlabel=r"averaging width $\sigma_{\rm rel}$ (last step)", ylabel=label, xscale="log",
                   yscale="log")
        if arms:
            axes[1][0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "ai04_efficiency_density.pdf")
        plt.close(fig)


def pick_by_snr(snr, k: int = 4) -> list[int]:
    """``k`` stars at evenly spaced ranks of signal-to-noise (the 10th to the 95th percentile)."""
    order = np.argsort(snr)
    return [int(order[int(q * (len(order) - 1))]) for q in np.linspace(0.1, 0.95, k)]


def to_physical(phi) -> np.ndarray:
    """The head's coordinates (…, 5) to (A [ppt], ν_c [µHz], Γ [µHz]) (…, 3) (every frequency shown in µHz): the prior's coordinates (the soft prior
    of v1 and v2); these three need no T_eff (only the band ratios do)."""
    import jax.numpy as jnp

    from gaia_asteroseismology.amortized.parameters import ONE_MODE, ParameterSpace
    from gaia_asteroseismology.conventions import per_day_to_microhertz
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    space = ParameterSpace.from_prior(ONE_MODE, TemplatePrior(shape_range=(0.0, 0.0)))
    phi = np.atleast_2d(np.asarray(phi, float))
    out = space.inverse(jnp.asarray(phi), jnp.full(phi.shape[:-1], 4000.0))
    return np.stack([1e3 * np.asarray(out["amplitude"]), per_day_to_microhertz(np.asarray(out["frequency"])),
                     per_day_to_microhertz(np.asarray(out["linewidth"]))], axis=-1)


def plain_log(axis, lo: float, hi: float):
    """Plain numbers (0.1, 2, 30) on a log axis instead of 2×10⁰; the minor ticks labelled only within a decade."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    axis.set_major_formatter(fmt)
    axis.set_minor_formatter(fmt if hi / lo < 10 else NullFormatter())


LABELS = (r"amplitude $A$ [ppt]", r"$\nu_c$ [$\mu$Hz]", r"linewidth $\Gamma$ [$\mu$Hz]")


def draw_stars(cases, path, colors):
    """Per star a row: amplitude against ν_c, linewidth against ν_c, and ν_c's marginal, in physical units; the exact
    posterior (grey), the head's draws (colour) and the truth (a star). ``cases``: dicts with ``head`` (N, d),
    ``chain`` (M, d), ``truth`` (d,) in the head's coordinates, and ``title``."""
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG_STYLE):
        fig, axes = plt.subplots(len(cases), 3, figsize=(17, 4.8 * len(cases)), squeeze=False)
        for row, c in zip(axes, cases):
            x = {k: to_physical(c[k]) for k in ("head", "chain", "truth")}

            def limits(j, x=x):       # the central 98 % of both sets of draws and the truth, padded (log axes)
                v = np.concatenate([x["chain"][:, j], x["head"][:, j]])
                lo, hi = np.percentile(v[v > 0], [1, 99])
                lo, hi = min(lo, x["truth"][0, j]), max(hi, x["truth"][0, j])
                return lo / 1.25, hi * 1.25

            for ax, j in zip(row[:2], (0, 2)):
                ax.plot(x["chain"][:, 1], x["chain"][:, j], ".", ms=4, color="0.55", alpha=0.6, label="exact")
                ax.plot(x["head"][:, 1], x["head"][:, j], ".", ms=5, color=colors[0], alpha=0.6, label="head")
                ax.plot(x["truth"][0, 1], x["truth"][0, j], "*", ms=22, color=colors[3], mec="k", label="truth")
                ax.set(xlabel=LABELS[1], ylabel=LABELS[j], xscale="log", yscale="log", xlim=limits(1),
                       ylim=limits(j))
                plain_log(ax.xaxis, *limits(1))
                plain_log(ax.yaxis, *limits(j))
            bins = np.geomspace(*limits(1), 40)
            for data, kw in ((x["chain"][:, 1], {"histtype": "stepfilled", "color": "0.75", "label": "exact"}),
                             (x["head"][:, 1], {"histtype": "step", "lw": 3, "color": colors[0], "label": "head"})):
                row[2].hist(data, bins, weights=np.full(len(data), 1 / len(data)), **kw)
            row[2].axvline(x["truth"][0, 1], color=colors[3], lw=3, label="truth")
            row[2].set(xlabel=LABELS[1], ylabel="share of draws", xscale="log", yticks=[])
            plain_log(row[2].xaxis, *limits(1))
            row[0].set_title(c["title"], loc="left", fontsize=20)
        axes[0][2].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def figure_stars(probes, support, k: int = 4):
    """Figure ai05: k chained probe stars at the last reference checkpoint (RK4 512), head against exact."""
    ref = probes.get("reference", [])
    chains = probes.get("chains", [])
    if not ref or not chains:
        return
    last = ref[-1]
    n = min(len(chains), last["0/head_phi"].shape[0])
    snr = np.asarray(last["snr"])[:n]
    cases = []
    for s in pick_by_snr(snr, k):
        eff = float(last["0/efficiency"][s])
        cases.append({"head": last["0/head_phi"][s], "chain": chains[s]["chain_phi"], "truth": chains[s]["true_phi"],
                      "title": rf"$A/\tilde\sigma={snr[s]:.0f}$, efficiency {eff:.2f}, {int(last['step']) / 1e3:g}k steps"})
    draw_stars(cases, support.FIGURES / "ai05_posterior_stars.pdf", support.COLORS)


def figures(summary_dir, write_numbers: bool = True):
    probes, history = load(summary_dir)
    num = numbers(probes, history)
    for k, v in num.items():
        print(f"{k:22s} {v}")
    support = study_support()
    if support is not None:
        support.apply_style()
        figure_probe(history, support)
        figure_sweep(probes, support)
        figure_reference(probes, support)
        figure_summary(probes, history, support)
        figure_stars(probes, support)
        if write_numbers:
            support.replace_numbers("tcl", num)
    return probes, history, num


if __name__ == "__main__":
    figures(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "runs" / NAME
            / "summary")
