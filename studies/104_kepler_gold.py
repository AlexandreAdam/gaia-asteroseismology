"""
Study 104: the out-of-distribution gold sample: the 199 luminous *Kepler* giants as Gaia would see them, scored as the
gold sample is (design ``design/dr4_day_plan.md``, "The out-of-distribution gold sample"; studies 70, 88, 89, 99).

**Why.** The gold sample's stars come from the template and the training prior, the data every method was built on (the
network was trained on it). Here the same cells, references and arms meet real red-giant variability the template does
not describe, so that what changes is only the data: does each method still reproduce the exact likelihood's terms (the
references), and does the likelihood itself still find the giant's ν_max and Δν?

**The stars** (``simulation.donor_signals``; ``grid_refinement.selection_pool(donors=…, donor_kind=…)``). The gold pool's
setting with 8 000 draws (the kepler kind's rich cells need more than gold's 6 000: its stars keep fewer epochs) (the training prior, the small epoch library's validation positions, seed 55; Gaia's own per-transit
errors from G, jitter and outliers, the calibrated preset), each star's signal replaced by a giant's at the amplitude
the training prior draws for it, so that its S/N (A / median σ) spans the gold cells: G epochs 0–55–95–∞ × S/N
0–0.1–0.3–1–3–∞, 8 a cell, 10 in the rich, 130 stars a kind. Two kinds, one run each:

* ``kepler-gold-k-v0``: the giant's own KEPSEISMIC light curve (2-hour bins) read at each epoch; epochs beyond Kepler's
  4 years or in its gaps are dropped, so a star keeps only what Kepler can give (truth: Yu et al.'s ν_max, Δν);
* ``kepler-gold-n-v0``: draws of the giant's richer model N at every epoch (truth: model N's ν_N, Yu's Δν).

  reference   ``gold-reference`` (gold v3's no-LSP references): two nested-sampling runs a star on the 27 population
              densities about the truth. 130 tasks, one A100 80 GB, 1 CPU, 32 GB, 8 hours (gold v2's sizing).
  gold        ``gold-summary``: the references into ``gold.npz``. genx, 10 minutes.
  arms        ``production-is`` (study 99's settings): production's head (study 62), NPE-IS at 4 096 and 16 384 draws,
              the unguided and Tweedie-guided flows at 128 steps and their defensive mixture. 130 tasks, one A100, 16 GB,
              2 hours.

Each run 3 jobs and 261 tasks; worst case 1 300 A100-hours (130 × 8 + 130 × 2), expected about 150 (gold v3's
references took about an hour a star, its arms minutes). On ceph: 130 reference files and 130 arm files, a few hundred
MB. **The donors' file** (``--input``: ``data/kepler_gold/donors.npz``, ~15 MB, from ``data/kepler_luminous`` and study
77's input) must be on ceph at ``DONORS`` before either run: Alexandre copies it (the KEPSEISMIC files are not there).

**The reading** (``--read``, written with the references; scored as study 88): each arm against the references, by
cell (centred deltas, spread, pulls, failures beyond 4), beside the gold sample's own numbers; and new, the references
against the truth (the truth's rank under each reference's posterior): where the likelihood itself fails out of
distribution, no method can be judged by agreeing with it.

**Choices left open** (``design/dr4_day_plan.md``): the kepler kind's truth (Yu's ν_max here; the template's ν_c is
offset from it, A60); donors reused across cells (199 giants for 130 stars a kind, each cell drawing in pool order).

Usage:

    python studies/104_kepler_gold.py --input            # data/kepler_gold/donors.npz (laptop), then copied to ceph
    python studies/104_kepler_gold.py --cells            # the pool's stars per cell for each kind (laptop, minutes)
    KEPLER_GOLD_KIND=kepler gaia-seismo-jobs plan studies/104_kepler_gold.py --machine rusty
    gaia-seismo-jobs submit kepler-gold-k-v0 --context --resources
    KEPLER_GOLD_KIND=N gaia-seismo-jobs plan studies/104_kepler_gold.py --machine rusty
    gaia-seismo-jobs submit kepler-gold-n-v0 --context --resources
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

NAMES = {"kepler": "kepler-gold-k-v0", "N": "kepler-gold-n-v0"}
DONORS = "kepler-gold-input/donors.npz"                   # on ceph, under the project folder (copied by Alexandre)
HEAD = "template-head-lsp-gband-v0/train/model_00.eqx"   # study 62's, production's
STRATA = "0,0.1,0.3,1,3,1e9"
EPOCHS = "0,55,95,1e9"
CELL_COUNTS = ",".join(["8"] * 10 + ["10"] * 5)
N_STARS = sum(int(v) for v in CELL_COUNTS.split(","))
SELECTION = {"prior": "t1-v1", "strata": STRATA, "stratum_counts": CELL_COUNTS, "epoch_strata": EPOCHS, "n_draw": 8000, "seed": 55}
REFERENCE = {**SELECTION, "runs": 2, "n_live": 1000, "delete": 0.5, "inner_steps": 20, "alpha": 0.1}
ARMS = {**SELECTION, "head": HEAD, "head_draws": 512, "head_steps": 128, "flow_steps": 128, "is_draws": "4096,16384",
        "flow_draws": "4096,16384", "flow_forms": "none,tmpd,mix"}
BIN_DAYS = 1.0 / 12.0                                    # the light curves' 2-hour bins


def gpu(hours: int, mem: str) -> dict:
    return {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": mem,
            "time": f"{hours:02d}:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


GENX = {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:20:00"}


def run(kind: str | None = None, local: bool = False, donors: str = ""):
    """The run of ``kind`` (``KEPLER_GOLD_KIND``: "kepler" or "N"; module docstring). ``local``: two cells' first
    stars, small pools and budgets, no resources (``donors`` the local file)."""
    from gaia_asteroseismology.tasks import Run, Stage
    kind = kind or os.environ.get("KEPLER_GOLD_KIND", "kepler")
    if kind not in NAMES:
        raise ValueError(f"KEPLER_GOLD_KIND {kind!r}: one of {sorted(NAMES)}")
    pool = {"donors": donors or DONORS, "donor_kind": kind}
    ref, arms, n = {**REFERENCE, **pool}, {**ARMS, **pool}, N_STARS
    res_ref, res_arm, res_sum = gpu(8, "32G"), gpu(2, "16G"), GENX
    if local:
        small = {"stratum_counts": ",".join(["1"] * 15), "n_draw": 600}
        ref.update(small, n_live=100, runs=1, inner_steps=5, max_iterations=200, refits=0)
        arms.update(small, head_draws=64, head_steps=8, flow_steps=8, is_draws="256", flow_draws="", flow_forms="none")
        n, res_ref, res_arm, res_sum = 2, {}, {}, {}
    name = NAMES[kind] + ("-local" if local else "")
    return Run(name, (Stage("reference", "gold-reference", ref, count=n, resources=res_ref),
                      Stage("gold", "gold-summary", {"from_stage": "reference", "from_count": n}, resources=res_sum,
                            depends_on=("reference",)),
                      Stage("arms", "production-is", arms, count=n, resources=res_arm)),
               description=f"Study 104: the out-of-distribution gold sample, {kind} stars (the Kepler giants as Gaia "
                           f"sees them): the references and production's arms")


def build_input(out=None) -> Path:
    """The donors' file (``simulation.donor_signals.Donors``): each of study 77's 199 giants' KEPSEISMIC light curve in
    2-hour bins (study 72's files), Yu et al.'s ν_max and Δν, and model N's terms and centre (study 77's input)."""
    import importlib.util

    import study_support as support
    spec = importlib.util.spec_from_file_location("s72", Path(__file__).parent / "72_kepler_luminous.py")
    s72 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s72)
    z = dict(np.load(support.DATA / "template_injection" / "mocks.npz"))
    times, fluxes, start, count = [], [], [], []
    for kic in z["kic"]:
        lc = s72.load(int(kic))
        b = np.floor((lc["t"] - lc["t"][0]) / BIN_DAYS).astype(np.int64)
        u, inv = np.unique(b, return_inverse=True)
        n = np.bincount(inv)
        start.append(sum(count))
        count.append(u.size)
        times.append(lc["t"][0] + (u + 0.5) * BIN_DAYS)
        fluxes.append(np.bincount(inv, weights=lc["flux"]) / n)
    out = Path(out) if out else support.DATA / "kepler_gold" / "donors.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, kic=z["kic"], numax_yu=z["numax_yu"], dnu_yu=z["dnu_yu"],
                        time=np.concatenate(times), flux=np.concatenate(fluxes).astype(np.float32),
                        start=np.array(start, np.int64), count=np.array(count, np.int64),
                        terms_n=z["terms_N"], start_n=z["start_N"], count_n=z["count_N"], nu_n=z["nu_N"],
                        has_n=z["has_N"])
    print(f"{out}: {len(count)} giants, {sum(count):,} bins, {out.stat().st_size / 1e6:.1f} MB")
    return out


def cells(donors=None, n_draw: int = 8000) -> dict:
    """The pool's stars in T1's domain per cell, for each kind (the counts the run needs: ``CELL_COUNTS``)."""
    import study_support as support

    from gaia_asteroseismology.tasks.grid_refinement import selection_pool
    donors = str(donors or support.DATA / "kepler_gold" / "donors.npz")
    s_edges = [float(v) for v in STRATA.split(",")]
    e_edges = [float(v) for v in EPOCHS.split(",")]
    need = [int(v) for v in CELL_COUNTS.split(",")]
    out = {}
    for kind in NAMES:
        _, _, snr, ok, g = selection_pool(n_draw, 55, False, donors, kind, prior="t1-v1")
        grid = np.zeros((3, 5), int)
        for e in range(3):
            for k in range(5):
                grid[e, k] = int(np.sum(ok & (g >= e_edges[e]) & (g < e_edges[e + 1]) & (snr >= s_edges[k])
                                        & (snr < s_edges[k + 1])))
        short = [(e, k) for e in range(3) for k in range(5) if grid[e, k] < need[5 * e + k]]
        out[kind] = {"per_cell": grid.tolist(), "short": short}
        print(kind, grid.tolist(), "short:", short)
    return out


if __name__ == "__main__":
    if "--input" in sys.argv[1:]:
        build_input()
    if "--cells" in sys.argv[1:]:
        cells()
