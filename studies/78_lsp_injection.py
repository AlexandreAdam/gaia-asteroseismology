"""
Study 78: the LSP and ν_max, by injection (lab notebook A61; PLAN T1.13, T1.6L (f)).

A long secondary period will be in a large share of T1's giants (A45: sequence D, up to a third of the luminous
giants), and the first rehearsal showed what it can do (A59): in 10 of its 153 LSP stars the template took the LSP for
the star's oscillation, ν_c at the LSP's frequency with a sharp likelihood, 7 of them among the 43 stars that carry the
law's information; none of the per-star stage's stored diagnostics flagged them (the references kept, the
separability, log K), while ν_c sitting at the LSP's frequency did for 9 of the 10. This study measures, with truths
whose ν_max is known, how often the template is captured, what an LSP does to ν_c when it is not, and which flag
catches the captures, and calibrates that flag.

**The mocks** (``build_input``; the cluster task ``lsp-injection``, module ``tasks.lsp_injection``):

  kepler  study 77's real Kepler light curves at DR4's epochs (six sky positions; the 80-day filter, so no LSP of their
          own) plus an injected LSP, a Gaussian draw of an SHO whose period, rms and quality come from an OGLE donor;
  N       draws of the richer model N fitted to each star's Kepler spectrum, plus the same LSP: every part known;
  ogle    the 300 OGLE-III LMC giants of study 73 (I band, ~8 years at a cadence of days): five segments of each real
          light curve at DR4's LMC epochs (each segment's offset, within its fifth of the room, the one that finds an OGLE
          point within two days for most epochs: OGLE's seasonal gaps), the amplitude scaled from I to G (the simulator's band ratio, RP/G = 0.8, I as
          RP); the truth the fit of the whole dense light curve (study 73's N+L: ν_c and the LSP). Real LSPs, with
          whatever shape they have; the truth a model fit too.

**The LSP population** (the donors): each of the 300 OGLE fits gives an LSP's period P_L, rms σ_L and quality Q_L beside
its oscillation's ν_c and rms. A Kepler star takes as its r-th donor (r < 5) the r-th OGLE star nearest in log ν_c, and
the donor's sequence-D scaling: P_L = (P_L ν_c)_donor / ν_max, σ_L = (σ_L / σ_osc)_donor σ_osc, Q_L the donor's (clipped
to 1–30). So the LSPs' periods follow the oscillation's (some fall below the model's 300-day prior at high ν_max: T1.6L
(f)'s question, measured here) and their amplitudes span OGLE's ratios.

**The fits**: each mock with the adopted template (c = 1, s = 1) without an LSP, and with T1.13's LSP term, by maximum
likelihood from a grid of twelve ν_c starts (times three LSP periods), every start's optimum stored; the epoch errors 1, 4
and 16 × 10⁻³, five realizations.

**The cluster run** (``run()``; CPU, 1 core each):

  fits     ``lsp-injection``: 125 tasks, every 125th mock each (~320 mocks; the template from 12 starts, with the LSP
           from 36; the numpy fit and numpy draws, nothing compiled); 1 CPU, 4 GB, 8 h (24 s a mock on the laptop over a
           spread sample, ~2.1 h a task; the cluster's cores may be twice slower). The first submission was cancelled
           before it ran: its draws compiled JAX, 4–12 minutes a compilation on the cluster's CPU nodes.
  summary  ``lsp-injection-summary``: the shards into results.npz. 1 CPU, 8 GB, 20 min.

The input file (``--build-input``: data/lsp_injection/mocks.npz, a few MB) is copied by hand to
``<results>/gaia-seismo/lsp-injection-v0/input/mocks.npz``. On ceph: 125 shard files and one summary, ~100 MB.

Usage:

    python studies/78_lsp_injection.py --build-input     # needs study 77's mocks.npz and study 73's data
    python studies/78_lsp_injection.py --time
    gaia-seismo-jobs plan studies/78_lsp_injection.py --machine rusty
    gaia-seismo-jobs submit lsp-injection-v1 --context --resources
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

NAME = "lsp-injection-v1"
INPUT = support.DATA / "lsp_injection" / "mocks.npz"
REMOTE_INPUT = "lsp-injection-v0/input/mocks.npz"            # copied there for v0; v1 reads the same file
KEPLER_INPUT = support.DATA / "template_injection" / "mocks.npz"            # study 77's
MICROHERTZ_PER_DAY = 1e6 / 86400.0
DONORS = 5                            # = realizations
I_TO_G = 1.0 / 0.8                    # the simulator's band ratio (waveforms.PULSATION_BAND_RATIO): RP/G = 0.8, I as RP
OGLE_NEAREST = 2.0                    # d
N_TASKS = 125
CPU_ENV = {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}     # one core: numpy's BLAS too (OMP_NUM_THREADS is set
#                                                                 at run time from SLURM_CPUS_PER_TASK, jobs.bundles)
FITS_CPU = {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "08:00:00", "environment": CPU_ENV}
SUMMARY_CPU = {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:20:00", "environment": CPU_ENV}


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ogle_truths() -> list[dict]:
    """Study 73's N+L fits of the dense OGLE light curves: ν_c [d⁻¹], the oscillation's rms, the LSP (P, σ, Q)."""
    s72, s73 = _load("s72", "72_kepler_luminous.py"), _load("s73", "73_ogle_lmc.py")
    out = []
    for r in json.loads((s73.OUT / "compare.json").read_text()):
        f = r["fits"].get("N+L")
        if f is None:
            continue
        p = np.asarray(f["p"])
        modes, _, _ = s73.gp_parts("N+L", p, s72)
        osc = modes[:-1]
        lsp = modes[-1]
        out.append({"id": r["id"], "nu": 10 ** p[0], "osc_rms": float(np.sqrt(sum(m.sigma**2 for m in osc))),
                    "lsp_sigma": lsp.sigma, "lsp_period": lsp.period, "lsp_q": lsp.Q})
    return out


def build_input(path: Path = INPUT, kepler_input: Path = KEPLER_INPUT, stars: int = 0, ogle: int = 0) -> Path:
    """The mocks' file (module docstring); ``stars``, ``ogle`` > 0 keep only that many (tests)."""
    s73 = _load("s73", "73_ogle_lmc.py")
    k = dict(np.load(kepler_input))
    if stars:
        keep = np.arange(min(stars, k["kic"].size))
        for key in ("kic", "numax_yu", "e_numax_yu", "dnu_yu", "has_N", "nu_N", "count_N"):
            k[key] = k[key][keep]
        for s in k["sets"]:
            k[f"k_{s}"] = k[f"k_{s}"][keep]
        rows = [k["terms_N"][a:a + n] for a, n in zip(k["start_N"][keep], k["count_N"], strict=True)]
        k["terms_N"], k["start_N"] = np.concatenate(rows), np.cumsum([0] + [len(x) for x in rows])[:-1]
    out = {key: v for key, v in k.items() if key.split("_")[0] in ("sets", "kic", "numax", "e", "dnu", "t", "tk", "k")
           or key.endswith("_N")}
    out["osc_rms"] = np.array([float(np.sqrt(np.sum(k["terms_N"][a:a + n, 0] ** 2)))
                               for a, n in zip(k["start_N"], k["count_N"], strict=True)])
    og = ogle_truths()
    if ogle:
        og = og[:ogle]
    lnu = np.log10([o["nu"] for o in og])
    nu_k = np.log10(k["numax_yu"] / MICROHERTZ_PER_DAY)
    shape = (nu_k.size, DONORS)
    lsp = {"period": np.zeros(shape), "sigma": np.zeros(shape), "q": np.zeros(shape)}
    for i, x in enumerate(nu_k):
        for r, j in enumerate(np.argsort(np.abs(lnu - x))[:DONORS]):
            d = og[j]
            lsp["period"][i, r] = d["lsp_period"] * d["nu"] / 10**x
            lsp["sigma"][i, r] = d["lsp_sigma"] / d["osc_rms"] * out["osc_rms"][i]
            lsp["q"][i, r] = np.clip(d["lsp_q"], 1.0, 30.0)
    out.update({f"lsp_{key}": v for key, v in lsp.items()})
    t = np.asarray(k["t_lmc"], float)
    flux = np.full((len(og), DONORS, t.size), np.nan)
    for i, o in enumerate(og):
        lc = s73.load(o["id"])
        room = max(lc["t"].max() - lc["t"].min() - (t.max() - t.min()), 0.0)
        for r in range(DONORS):            # segment r: the offset within its fifth of the room covering most epochs
            best = None
            for off in np.linspace(r, r + 1, 25)[:-1] * room / DONORS:
                ts = t - t.min() + lc["t"].min() + off
                j = np.clip(np.searchsorted(lc["t"], ts), 1, lc["t"].size - 1)
                near = np.where(np.abs(lc["t"][j] - ts) < np.abs(lc["t"][j - 1] - ts), j, j - 1)
                ok = (np.abs(lc["t"][near] - ts) <= OGLE_NEAREST) & (ts <= lc["t"].max())
                if best is None or ok.sum() > best[0].sum():
                    best = (ok, near)
            ok, near = best
            flux[i, r, ok] = I_TO_G * lc["y"][near[ok]]
    out.update({"ogle_t": t, "ogle_flux": flux, "ogle_id": np.array([o["id"] for o in og]),
                "ogle_nu": np.array([o["nu"] for o in og]),
                "ogle_osc_rms": I_TO_G * np.array([o["osc_rms"] for o in og]),
                "ogle_lsp_sigma": I_TO_G * np.array([o["lsp_sigma"] for o in og]),
                "ogle_lsp_period": np.array([o["lsp_period"] for o in og]),
                "ogle_lsp_q": np.array([o["lsp_q"] for o in og])})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return path


def run(local: bool = False, root: str = ""):
    """The cluster run (module docstring); ``local``: 2 tasks of 2 mocks each (tests; ``root`` the local results'
    project folder holding ``<run>/input/mocks.npz``)."""
    from gaia_asteroseismology.tasks import Run, Stage
    count = 2 if local else N_TASKS
    fits = {"mocks_file": f"{root}/{REMOTE_INPUT}" if root else REMOTE_INPUT}
    if local:
        fits.update({"limit": 2, "realizations": 1, "n_starts": 2, "sets": "b70"})
    return Run(NAME, (
        Stage("fits", "lsp-injection", fits, count=count, resources={} if local else FITS_CPU),
        Stage("summary", "lsp-injection-summary", {"from_stage": "fits", "from_count": count},
              resources={} if local else SUMMARY_CPU, depends_on=("fits",))),
        description="Study 78: the LSP and nu_max, injected into Kepler, richer and OGLE stars at DR4's epochs")


def time_fits(n: int = 6):
    """Seconds per mock on the laptop (one thread)."""
    import os
    os.environ.setdefault("XLA_FLAGS", CPU_ENV["XLA_FLAGS"])
    from gaia_asteroseismology.tasks.lsp_injection import lsp_injection, mocks
    from gaia_asteroseismology.tasks.registry import TaskContext
    inp = dict(np.load(INPUT))
    total = len(mocks(inp, ["b70", "ecl0", "b45", "b20", "bulge", "lmc"], [0.001, 0.004, 0.016], DONORS))
    ctx = TaskContext(NAME, "fits", 0, N_TASKS, support.DATA / "lsp_injection" / "timing", {})
    t0 = time.time()
    lsp_injection(ctx, mocks_file=str(INPUT), limit=n)
    dt = (time.time() - t0) / n
    print(f"{total} mocks; {dt:.1f} s per mock (compilation included) -> {total * dt / 3600:.0f} CPU-hours, "
          f"{total / N_TASKS * dt / 60:.0f} min per task of {N_TASKS}")
    return dt


if __name__ == "__main__":
    if "--build-input" in sys.argv[1:]:
        print(build_input())
    if "--time" in sys.argv[1:]:
        time_fits()
