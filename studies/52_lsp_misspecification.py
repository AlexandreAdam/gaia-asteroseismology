"""
Study 52: what a long secondary period does to ν_max and Δν on Gaia's sampling, modelled or not (T1.13; lab notebook
A45). Exact, with the misspecification engine (``validation.misspecification``), on the cluster in shards (task
``misspecification-grid --experiment lsp``, its grid and definitions in ``tasks/misspecification.py``).

* **Unmodelled**: the truth the nested template plus an LSP, the fit the template alone: the pseudo-true ν_max and Δν
  against the truth, in units of the right analysis's statistical error (template and LSP fitted).
* **Modelled**: the right analysis's error on ν_max and Δν against the same star without an LSP: the information the
  LSP costs (Gaia's window can leak its low-frequency power into the oscillation's band).

The grid (the task's defaults): ν_max 0.012–0.19 d⁻¹ (0.14–2.2 µHz, T1's range), Q = 20, s = 1, c = 1; S/N 0.3 and 3;
LSP periods 400, 800, 1500 d (quality 5), rms 0.5, 2, 8 times the oscillation's; G = 11's epoch error.

  grid     24 tasks (``misspecification-grid``), one DR4-like sampling each (the epoch library's positions, seed 52):
           1 core (JAX single-threaded), 8 GB, 30 min (about a minute in practice); rows_<i>.npz (kB).
  summary  one task: results.npz (fetched).

Figures from the fetched summary: av01 (the unmodelled bias), av02 (the modelled loss); numbers ``lsp…``.

Usage (Alexandre submits; plan on the machine that submits):

    gaia-seismo-jobs plan studies/52_lsp_misspecification.py --machine <profile>
    gaia-seismo-jobs submit lsp-misspecification-v0 --context --resources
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

NAME = "lsp-misspecification-v0"
NU_C = (0.012, 0.03, 0.075, 0.19)
SNR = (0.3, 3.0)
PERIODS = (400.0, 800.0, 1500.0)
RATIOS = (0.5, 2.0, 8.0)


def run(local: bool = False) -> Run:
    return _run(NAME, "lsp", 52, "Study 52: an unmodelled or modelled LSP's effect on nu_max and dnu, exactly", local)


def figures(summary_dir, write_numbers: bool = False):
    import sys
    from pathlib import Path

    import numpy as np
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    from misspecification_figures import panels
    z = dict(np.load(Path(summary_dir) / "results.npz"))
    panels(z, "bias_nu", r"$|\nu_{\max}$ bias$|/\sigma$ (LSP not modelled)", support.FIGURES / "av01_lsp_unmodelled.pdf",
           x="ratio", x_label="LSP rms / oscillation rms", lines="period", line_label="{:.0f} d", log=True, unit=1.0)
    panels(z, "loss_nu", r"$\sigma(\nu_{\max})$ with LSP / without", support.FIGURES / "av02_lsp_modelled.pdf",
           x="ratio", x_label="LSP rms / oscillation rms", lines="period", line_label="{:.0f} d", log=False, unit=1.0)
    med = lambda key, **s: float(np.median(np.abs(z[key][np.all([np.isclose(z[k], v) for k, v in s.items()], axis=0)])))  # noqa: E731
    numbers = {f"lspBias{w}": f"{med('bias_nu', ratio=r, snr=3.0):.1f}" for w, r in (("Small", 0.5), ("Mid", 2.0), ("Big", 8.0))}
    numbers.update({f"lspLoss{w}": f"{med('loss_nu', ratio=r, snr=3.0):.2f}" for w, r in (("Small", 0.5), ("Mid", 2.0), ("Big", 8.0))})
    numbers["lspBiasFaintBig"] = f"{med('bias_nu', ratio=8.0, snr=0.3):.1f}"
    if write_numbers:
        support.replace_numbers("lsp", numbers)
    print(numbers)
    return numbers
