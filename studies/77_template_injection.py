"""
Study 77: the template as a measuring stick, tested by injection (lab notebook A60; the paper's section on the template;
PLAN T1.6V's first form).

The question the paper must answer before it measures anything: the per-star likelihood uses a fixed, simple template
(three modes and granulation at the scaling relation's spacing, c = 1, s = 1; A59), not a model of the star. Gaia's
epochs see one band of excess power (A57–A59), so the template is a measuring stick: what matters is how its ν_c relates
to the star's ν_max, with what bias and what scatter, on real stars and on stars richer than the template. And would a
single mode do as well? Previous answers came from expected-value (KL) fits of a template against richer models (A57,
A58, A59's shape test); this study fits light curves.

**The mocks** (``build_input``; the cluster task ``template-injection``, module ``tasks.template_injection``): study 72's
199 Kepler luminous giants (Yu et al. 2020's ν_max; log L ≥ 2.5), at each of DR4's six sky positions
(``data/dr4_sampling.npz``: 50–183 epochs), three epoch errors (1, 4 and 16 × 10⁻³; T1's is 4 × 10⁻³) and five
realizations, four truths:

  kepler  the star's real light curve (KEPSEISMIC, the 80-day filter, so nothing slower than ~0.15 µHz and no LSP) at
          DR4's epochs, the nearest Kepler point, Kepler's 48 months limiting the epochs;
  N       draws of the richer model N fitted to the star's Kepler spectrum (a five-mode comb, two free Harvey terms, a
          low-frequency term; study 72);
  P       draws of the ℓ = 0, 1, 2 comb P (the 60 stars it was fitted to);
  T       the control: draws of the adopted template itself at Yu et al.'s ν_max: the fitting method's own bias at Gaia's
          sampling, against which the others are read.

**The fits**: each mock with one mode (s = 0), the adopted template (c = 1, s = 1) and the template with s and c free,
by maximum likelihood (the mean profiled, the jitter free, 24 starts in ν_c over 0.05–5 µHz for every model and star).

**The cluster run** (``run()``; CPU, 1 core each):

  fits     ``template-injection``: 125 tasks, every 125th mock each (~470 mocks, 3 models × 24 starts, the numpy fit:
           nothing compiled, the draws' covariances numpy too); 1 CPU, 4 GB, 8 h (genx: rusty's shared-node partition; the default `gen` gives each task a whole node; 14 s a mock on the laptop over a
           spread sample, ~1.8 h a task; the cluster's cores may be twice slower). v0 (JAX fits) and v1 (JAX draws) were
           cancelled: a JAX compilation took 4–12 minutes on the cluster's CPU nodes.
  summary  ``template-injection-summary``: the shards into results.npz. 1 CPU, 8 GB, 20 min.

The input file (``--build-input``: data/template_injection/mocks.npz, ~5 MB) is copied by hand to
``<results>/gaia-seismo/template-injection-v0/input/mocks.npz`` before the run (done for v0; later versions read it there). On ceph: 125 shard files and one summary,
~50 MB in all (125 shard files).

Usage:

    python studies/77_template_injection.py --build-input      # data/template_injection/mocks.npz
    python studies/77_template_injection.py --time             # a few mocks on the laptop: seconds per mock
    gaia-seismo-jobs plan studies/77_template_injection.py --machine rusty
    gaia-seismo-jobs submit template-injection-v2 --context --resources
    python studies/77_template_injection.py --analyse          # data/runs/template-injection-v2/summary -> bl0*, tin…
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

NAME = "template-injection-v2"
INPUT = support.DATA / "template_injection" / "mocks.npz"
REMOTE_INPUT = "template-injection-v0/input/mocks.npz"      # copied there for v0; v1 reads the same file
MICROHERTZ_PER_DAY = 1e6 / 86400.0
KEPLER_SPAN = 1500.0                 # d: DR4's epochs kept for the Kepler arm (Kepler's 48 months, with room)
NEAREST = 1.0                        # d: an epoch takes a Kepler point at most this far away, or none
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


def _terms(modes) -> np.ndarray:
    """SHO modes as (σ, ν₀ [d⁻¹], Q) rows."""
    return np.array([(m.sigma, 1.0 / m.period, m.Q) for m in modes], float)


def build_input(path: Path = INPUT, stars: int = 0) -> Path:
    """The mocks' file (module docstring); ``stars`` > 0 keeps only the first ``stars`` (tests)."""
    from gaia_asteroseismology.stars.solar_like import nested_template_modes
    s72 = _load("s72", "72_kepler_luminous.py")
    z = np.load(support.DATA / "dr3_rehearsal" / "kepler_yu20.npz")
    yu = {int(k): (float(n), float(en), float(d)) for k, n, en, d in
          zip(z["KIC"], z["numax"], z["e_numax"], z["Dnu"], strict=True)}
    rows = sorted(json.loads((s72.OUT / "compare.json").read_text()), key=lambda r: r["numax_kepler_uhz"])
    if stars:
        rows = rows[:: max(1, len(rows) // stars)][:stars]
    sampling = np.load(support.DATA / "dr4_sampling.npz")
    sets = [k[2:] for k in sampling.files if k.startswith("t_")]
    out = {"sets": np.array(sets), "kic": np.array([r["kic"] for r in rows]),
           "numax_yu": np.array([yu[r["kic"]][0] for r in rows]), "e_numax_yu": np.array([yu[r["kic"]][1] for r in rows]),
           "dnu_yu": np.array([yu[r["kic"]][2] for r in rows])}
    for s in sets:
        t = np.sort(sampling[f"t_{s}"].astype(float))
        out[f"t_{s}"] = t
        out[f"tk_{s}"] = t[t - t.min() <= KEPLER_SPAN]
    lcs = {r["kic"]: s72.load(r["kic"]) for r in rows}
    for s in sets:
        tk = out[f"tk_{s}"]
        k = np.full((len(rows), tk.size), np.nan)
        for i, r in enumerate(rows):
            lc = lcs[r["kic"]]
            ts = tk - tk.min() + lc["t"].min()
            j = np.clip(np.searchsorted(lc["t"], ts), 1, lc["t"].size - 1)
            near = np.where(np.abs(lc["t"][j] - ts) < np.abs(lc["t"][j - 1] - ts), j, j - 1)
            ok = (np.abs(lc["t"][near] - ts) <= NEAREST) & (ts <= lc["t"].max())
            k[i, ok] = lc["flux"][near[ok]]
        out[f"k_{s}"] = k
    for kind in ("N", "P", "T"):
        has, nu, terms, start, count = [], [], [], [], []
        for r in rows:
            if kind == "T":
                n_fit = r["fits"]["N"]
                rms = float(np.sqrt(np.sum(_terms(s72.model_modes("N", np.asarray(n_fit["p"])))[:, 0] ** 2)))
                nu_c = yu[r["kic"]][0] / MICROHERTZ_PER_DAY
                q = 10 ** r["fits"]["T"]["p"][2]
                sig, nu0, qq = nested_template_modes(nu_c, nu_c / q, rms, 1.0, 1.0)
                tr = np.array([(a, b, c) for a, b, c in zip(sig, nu0, qq, strict=True) if a > 0], float)
            elif kind in r["fits"]:
                p = np.asarray(r["fits"][kind]["p"])
                tr, nu_c = _terms(s72.model_modes(kind, p)), 10 ** p[0]
            else:
                tr, nu_c = np.zeros((0, 3)), np.nan
            has.append(tr.shape[0] > 0)
            nu.append(nu_c)
            start.append(sum(count))
            count.append(tr.shape[0])
            terms.append(tr)
        out.update({f"has_{kind}": np.array(has), f"nu_{kind}": np.array(nu), f"terms_{kind}": np.concatenate(terms),
                    f"start_{kind}": np.array(start), f"count_{kind}": np.array(count)})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return path


def run(local: bool = False, root: str = ""):
    """The cluster run (module docstring); ``local``: 2 tasks of 2 mocks each, for the tests (``root``: the local
    results' project folder holding ``<run>/input/mocks.npz``)."""
    from gaia_asteroseismology.tasks import Run, Stage
    count = 2 if local else N_TASKS
    fits = {"mocks_file": f"{root}/{REMOTE_INPUT}" if root else REMOTE_INPUT}
    if local:
        fits.update({"limit": 2, "realizations": 1, "n_starts": 2})
    return Run(NAME, (
        Stage("fits", "template-injection", fits, count=count, resources={} if local else FITS_CPU),
        Stage("summary", "template-injection-summary", {"from_stage": "fits", "from_count": count},
              resources={} if local else SUMMARY_CPU, depends_on=("fits",))),
        description="Study 77: the template against one mode on injected Kepler light curves and richer models")


def time_fits(n: int = 6):
    """Seconds per mock on the laptop: the first ``n`` mocks of a task's share, on one thread."""
    import os
    os.environ.setdefault("XLA_FLAGS", CPU_ENV["XLA_FLAGS"])
    from gaia_asteroseismology.tasks.registry import TaskContext
    from gaia_asteroseismology.tasks.template_injection import mocks, template_injection
    inp = dict(np.load(INPUT))
    total = len(mocks(inp, [0.001, 0.004, 0.016], 5))
    out = support.DATA / "template_injection" / "timing"
    ctx = TaskContext(NAME, "fits", 0, N_TASKS, out, {})
    t0 = time.time()
    template_injection(ctx, mocks_file=str(INPUT), limit=n)
    dt = (time.time() - t0) / n
    print(f"{total} mocks; {dt:.1f} s per mock (compilation included) -> {total * dt / 3600:.0f} CPU-hours, "
          f"{total / N_TASKS * dt / 60:.0f} min per task of {N_TASKS}")
    return dt


if __name__ == "__main__":
    if "--build-input" in sys.argv[1:]:
        print(build_input())
    if "--time" in sys.argv[1:]:
        time_fits()
