"""
Study 84: the gold sample's LSP references, a pilot of four stars (lab notebook A54, section "v3"; design
T1_production_rehearsal_and_dr4_first_look.md, H3).

The gold sample must hold stars with a long secondary period before any method's arms are scored: production's model is
the template plus an LSP in every star (2026-11-24), and gold-v1/v2's stars and references have none. ``gold-reference
--lsp`` draws its stars from the training prior with an LSP (``selection_pool(lsp=True)``) and picks each cell's stars
so that their LSPs are physical: the LSP's rms over the oscillation's follows OGLE-III's LMC giants (study 73's 300
fits: median 0.37, 5 % above 1), except one star in six, adversarial, with an LSP above 3 times its oscillation
(``grid_refinement.lsp_order``; the training prior alone gives a median of 3.7, half the stars above 3: a standard so
adversarial it would mislead about the pipeline). It integrates the LSP's three parameters jointly with the template's
four by nested sampling (``nested_terms(lsp_box=...)``: seven dimensions, the per-star stage's interim prior on the
LSP). Its cost at production settings is unknown: one real star at reduced settings took 6 minutes on the laptop;
four-dimensional runs on an A100 took 38–118 minutes in gold-v2. So four stars first, spanning the range, to measure the
time per run, the convergence and the two runs' agreement before gold-v3 is sized:

  cell 0   sparse epochs, the faintest S/N stratum: S/N 0.02, a physical LSP (0.40 times the oscillation);
  cell 7   typical epochs, S/N 0.3–1: S/N 0.77, physical (0.36);
  cell 14  rich epochs, S/N ≥ 3: S/N 5.3, physical (0.40), and S/N 3.3, adversarial (5.3): the costliest likelihoods.

  reference  4 tasks (``gold-reference --lsp``): two runs per star at gold-v2's settings (1000 live points, half replaced
             per step by 20 slice moves); one A100 80 GB, 1 CPU, 32 GB, 8 h; each run saved as it finishes.
             ≤ 32 A100-hours (four stars × 8 h); 4 tasks at once, at most 8 hours' wall time.

On ceph: four star files and their runs, a few MB. Read on the laptop (rsync) with ``python
studies/84_gold_lsp_pilot.py --read``: minutes per run, likelihoods, ESS, convergence, the two runs' agreement.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/84_gold_lsp_pilot.py --machine rusty
    gaia-seismo-jobs submit gold-lsp-pilot --context --resources
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

NAME = "gold-lsp-pilot"
STRATA, EPOCHS = "0,0.1,0.3,1,3,1e9", "0,55,95,1e9"
CELLS = {0: 1, 7: 1, 14: 2}            # sparse faint, typical mid (physical); rich bright (physical, adversarial)
CELL_COUNTS = ",".join(str(CELLS.get(k, 0)) for k in range(15))
REFERENCE = {"prior": "t1-v1", "strata": STRATA, "stratum_counts": CELL_COUNTS, "epoch_strata": EPOCHS, "n_draw": 6000, "seed": 55,
             "runs": 2, "n_live": 1000, "delete": 0.5, "inner_steps": 20, "alpha": 0.1, "lsp": True}
LOCAL = {**REFERENCE, "n_draw": 600, "stratum_counts": "1," + ",".join(["0"] * 14), "runs": 1, "n_live": 60,
         "inner_steps": 5, "max_iterations": 40, "refits": 0, "offsets_x": "0,0.1", "offsets_d": "0", "chunk": 1024}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "time": "08:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run(local: bool = False):
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(NAME, (Stage("reference", "gold-reference", LOCAL if local else REFERENCE, count=1 if local else sum(CELLS.values()),
                            resources={} if local else GPU),),
               description="Study 84: four gold stars with an LSP (three physical, one adversarial), to measure the LSP references' cost")


def read(folder: Path | None = None) -> list[dict]:
    """Each pilot star's runs: minutes, likelihoods, iterations, ESS, convergence, and the two runs' agreement (pulls
    centred per star, as the scoring centres them)."""
    import json

    import study_support as support
    folder = folder or support.DATA / "runs" / NAME / "reference"
    out = []
    for f in sorted(folder.glob("star_[0-9][0-9][0-9].npz")):
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            runs = np.asarray(z["terms_runs"], float)
            sd = np.array([np.asarray(z[f"run{k}/terms_sd"], float) for k in range(len(runs))])
        pull = (runs[0] - runs[1]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2) if len(runs) > 1 else np.full(1, np.nan)
        out.append({"star": meta["index"], "snr": meta["snr"], "rows": meta["rows"], "role": meta.get("lsp_role"),
                    "lsp_ratio": meta.get("lsp_ratio"),
                    "minutes": [p["seconds"] / 60 for p in meta["runs"]],
                    "likelihoods": [p["evaluations"] for p in meta["runs"]], "ess": [p["ess"] for p in meta["runs"]],
                    "converged": [p["converged"] for p in meta["runs"]],
                    "pull_sd": float(np.std(pull - pull.mean())), "spread_max": meta["spread_max"]})
    done = {r["star"] for r in out}
    for f in sorted(folder.glob("star_[0-9][0-9][0-9]_run0.npz")):         # a star stopped by its limit: its finished run
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
        i = int(f.name[5:8])
        if i not in done:
            p = meta["run"]
            out.append({"star": i, "partial": True, "minutes": [p["seconds"] / 60], "likelihoods": [p["evaluations"]],
                        "ess": [p["ess"]], "converged": [p["converged"]], "pull_sd": np.nan, "spread_max": np.nan})
    for r in out:
        print(r)
    return out


def numbers(rows: list[dict]) -> dict:
    """The numbers A54 quotes (prefix glp), per star (A sparse faint, B typical, C rich bright physical, D adversarial):
    minutes a run, millions of likelihoods a run, likelihoods a second, the runs' pull sd and largest spread."""
    out = {}
    for r in rows:
        t = "glp" + "ABCD"[r["star"]]
        m, n = float(np.mean(r["minutes"])), float(np.mean(r["likelihoods"]))
        out |= {t + "Minutes": f"{m:.0f}", t + "Million": f"{n / 1e6:.2f}", t + "Rate": f"{n / (60 * m):.0f}",
                t + "Converged": "yes" if all(r["converged"]) else "no"}
        if np.isfinite(r["pull_sd"]):
            out |= {t + "PullSd": f"{r['pull_sd']:.2f}", t + "Spread": f"{r['spread_max']:.2f}"}
    return out


if __name__ == "__main__" and "--read" in sys.argv[1:]:
    import study_support as support
    support.replace_numbers("glp", numbers(read()))
