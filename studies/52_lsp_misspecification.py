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

Figures from the fetched summary: av01 (the unmodelled bias), av02 (the modelled loss); numbers ``lsp…``. And, for the
background (laptop, ``python studies/52_lsp_misspecification.py --background``): av00, a simulated giant with an LSP
on a fine grid and on Gaia's epochs, the power spectra of the oscillation and of LSPs, and Gaia's spectral window.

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


def sho_psd(nu, sigma, nu0, q):
    """One-sided power spectral density [flux² d] of an SHO term of rms σ, natural frequency ν₀, quality Q, normalised
    so that its integral over ν ≥ 0 is σ² (numerically, on the grid ``nu``)."""
    import numpy as np
    w, w0 = 2 * np.pi * np.asarray(nu, float), 2 * np.pi * nu0
    shape = w0**4 / ((w**2 - w0**2) ** 2 + (w0 * w / q) ** 2)
    return sigma**2 * shape / np.trapezoid(shape, nu)


def background(path=None):
    """av00 (module docstring)."""
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    from misspecification_figures import style

    from gaia_asteroseismology.conventions import per_day_to_microhertz
    from gaia_asteroseismology.stars.solar_like import nested_template_modes
    from gaia_asteroseismology.tasks.misspecification import sampling
    from gaia_asteroseismology.validation import misspecification as ms
    path = path or support.FIGURES / "av00_lsp_background.pdf"
    rng = np.random.default_rng(7)
    nu_c, q_mode, amp = 0.05, 20.0, 0.02          # 0.58 µHz, a period of 20 d
    t_gaia = sampling(0, 4, 52)
    t_fine = np.linspace(t_gaia.min(), t_gaia.max(), 1500)
    t_all = np.concatenate([t_fine, t_gaia])
    x = ms.x_of((nu_c, nu_c / q_mode, 1.0, 1.0, amp))
    K = np.asarray(ms.template_covariance(t_all, x) + ms.sho_covariance(t_all, [(2 * amp, 1 / 800, 5.0)]))
    y = rng.multivariate_normal(np.zeros(t_all.size), K + 1e-12 * np.eye(t_all.size))
    lsp_only = np.asarray(ms.sho_covariance(t_all, [(2 * amp, 1 / 800, 5.0)]))
    y_lsp = lsp_only @ np.linalg.solve(K + 1e-10 * np.eye(t_all.size), y)          # the LSP's share (its mean)
    nu = np.geomspace(1e-4, 2.0, 4000)
    with style():
        fig, axes = plt.subplots(3, 1, figsize=(7.0, 8.0))
        a = axes[0]
        n = t_fine.size
        a.plot(t_fine, 100 * y[:n], color="0.6", lw=0.6, label="the star (template + LSP)")
        a.plot(t_fine, 100 * y_lsp[:n], color="tab:red", lw=1.2, label="its LSP (800 d)")
        a.plot(t_gaia, 100 * y[n:], "o", color="tab:blue", ms=2.5, label="what Gaia sees")
        a.set(xlabel="Time [d, TCB since 2010.0]", ylabel=r"Flux $-$ mean [\%]",
              title=r"A giant with $\nu_{\max}=0.58\,\mu$Hz (20 d) and an LSP of twice its rms")
        a.legend(loc="upper right", fontsize=8, frameon=False, ncol=3)
        a = axes[1]
        for nc, colour in zip((0.012, 0.05, 0.19), ("tab:green", "tab:blue", "tab:purple"), strict=True):
            sig, nu0, qq = nested_template_modes(nc, nc / q_mode, 1.0, 1.0)
            psd = sum(sho_psd(nu, s_, f_, q_) for s_, f_, q_ in zip(sig, nu0, qq, strict=True))
            a.loglog(per_day_to_microhertz(nu), psd, color=colour, lw=1.2,
                     label=rf"oscillation, $\nu_{{\max}}={per_day_to_microhertz(nc):.2g}\,\mu$Hz")
        for period, ls in zip((400.0, 800.0, 1500.0), (":", "-", "--"), strict=True):
            a.loglog(per_day_to_microhertz(nu), sho_psd(nu, 2.0, 1 / period, 5.0), color="tab:red", ls=ls, lw=1.2,
                     label=f"LSP, {period:.0f} d (rms 2, Q 5)")
        a.set(xlabel=r"Frequency [$\mu$Hz]", ylabel="Power density [rms$^2$ d]", ylim=(1e-3, 1e5),
              xlim=(per_day_to_microhertz(1e-4), per_day_to_microhertz(2.0)))
        a.legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
        a = axes[2]
        w = np.abs(np.exp(2j * np.pi * nu[:, None] * t_gaia[None, :]).mean(axis=1)) ** 2
        a.loglog(per_day_to_microhertz(nu), w, color="k", lw=0.8)
        a.axvspan(per_day_to_microhertz(0.012), per_day_to_microhertz(0.19), color="tab:blue", alpha=0.12,
                  label=r"T1's $\nu_{\max}$ range")
        a.axvspan(per_day_to_microhertz(1 / 1500), per_day_to_microhertz(1 / 400), color="tab:red", alpha=0.12,
                  label="LSPs")
        a.set(xlabel=r"Frequency [$\mu$Hz]", ylabel=r"Spectral window $|W(\nu)|^2$", ylim=(1e-4, 1.2),
              xlim=(per_day_to_microhertz(1e-4), per_day_to_microhertz(2.0)),
              title=f"Gaia's window for one DR4-like sampling ({t_gaia.size} epochs)")
        a.legend(fontsize=8, frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    return path


if __name__ == "__main__":
    import sys as _sys
    if "--background" in _sys.argv:
        print(background())
