"""
Study 53: what a wrong jitter does to ν_max, Δν and the amplitude on Gaia's sampling (T1.15's noise model; lab notebook
A45). Exact, with the misspecification engine, on the cluster in shards (task ``misspecification-grid --experiment
jitter``, its grid and definitions in ``tasks/misspecification.py``).

The truth: the nested template plus white noise of rms √(σ² + j²), j = 0.5, 1, 2 times the epoch error σ. The fit holds
the jitter at ρ j, ρ = 0.5, 0.8, 1.25, 2 (a jitter model wrong by that factor: a constant where the jitter varies over
the sky by a factor, which study 51 measures on DR3), and fits the template; the pseudo-true ν_max, Δν and amplitude
against the truth, in units of the right analysis's statistical error (the jitter known). ν_max 0.012–0.19 d⁻¹, Q = 20,
s = 1, c = 1, S/N 0.3 and 3.

  grid     24 tasks (``misspecification-grid``), one DR4-like sampling each (seed 53): 1 core, 8 GB, 30 min; rows_<i>.npz.
  summary  one task: results.npz (fetched).

Figures from the fetched summary: ax01 (ν_max's bias against ρ), ax02 (the amplitude's); numbers ``jit…``.

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/53_jitter_misspecification.py --machine <profile>
    gaia-seismo-jobs submit jitter-misspecification-v0 --context --resources
"""
from __future__ import annotations

from gaia_asteroseismology.tasks import Run, Stage

N_SAMPLINGS = 24
# JAX on one core, single-threaded (a process sees the node's cores; threads beyond the allocation compete: study 47)
CPU_ENV = {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}
CPU = {"cpus_per_task": 1, "mem": "8G", "time": "00:30:00", "environment": CPU_ENV}
SUMMARY = {"cpus_per_task": 1, "mem": "4G", "time": "00:10:00"}


def _run(name, experiment, seed, description, local):
    count = 2 if local else N_SAMPLINGS
    opts = {"experiment": experiment, "n_samplings": count if local else N_SAMPLINGS, "seed": seed}
    stages = (Stage("grid", "misspecification-grid", opts, count=count, resources={} if local else CPU),
              Stage("summary", "misspecification-summary", {"from_stage": "grid", "from_count": count},
                    resources={} if local else SUMMARY, depends_on=("grid",)))
    return Run(name, stages, description=description)

NAME = "jitter-misspecification-v0"


def run(local: bool = False) -> Run:
    return _run(NAME, "jitter", 53, "Study 53: a wrong jitter's effect on nu_max, dnu and the amplitude, exactly", local)


def figures(summary_dir, write_numbers: bool = False):
    import sys
    from pathlib import Path

    import numpy as np
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    from misspecification_figures import panels
    z = dict(np.load(Path(summary_dir) / "results.npz"))
    panels(z, "bias_nu", r"$|\nu_{\max}$ bias$|/\sigma$", support.FIGURES / "ax01_jitter_numax.pdf", x="rho",
           x_label=r"held jitter / true jitter $\rho$", lines="jitter_ratio", line_label="$j = {:g}\\,\\sigma$", log=True,
           unit=1.0)
    panels(z, "bias_amp", r"$|$amplitude bias$|/\sigma$", support.FIGURES / "ax02_jitter_amplitude.pdf", x="rho",
           x_label=r"held jitter / true jitter $\rho$", lines="jitter_ratio", line_label="$j = {:g}\\,\\sigma$", log=True,
           unit=1.0)
    med = lambda key, **s: float(np.median(np.abs(z[key][np.all([np.isclose(z[k], v) for k, v in s.items()], axis=0)])))  # noqa: E731
    numbers = {"jitNuTwo": f"{med('bias_nu', rho=2.0, snr=3.0):.2f}", "jitNuHalf": f"{med('bias_nu', rho=0.5, snr=3.0):.2f}",
               "jitAmpTwo": f"{med('bias_amp', rho=2.0, snr=3.0):.1f}", "jitAmpHalf": f"{med('bias_amp', rho=0.5, snr=3.0):.1f}"}
    if write_numbers:
        support.replace_numbers("jit", numbers)
    print(numbers)
    return numbers
