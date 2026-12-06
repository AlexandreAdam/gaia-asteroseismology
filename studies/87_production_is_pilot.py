"""
Study 87: production's per-star route on the gold sample, a pilot of two stars (design
T1_production_rehearsal_and_dr4_first_look.md §1c job 1, §2 H3a; lab notebook A54, "v3").

The unguided route for the bulk of T1 (NPE-IS, §2b; S1, the guided flow, runs in study 89) is the one model's G-band
head (study 62,
``template-head-lsp-gband-v0``, its final ``model_00.eqx``) proposing (ν_c, Γ, s, c, σ_L, ν_L, Q_L), and importance
sampling against the exact likelihood with the LSP (``production-is``, ``tasks/production_arms.py``). It has never run on
the cluster. Before it runs on every gold star, two of gold-v2's finished stars, whose nested-sampling references exist:

  star 0   sparse epochs, the faintest stratum: S/N 0.07, 39 rows (its references took 36 and 35 minutes a run);
  star 74  typical epochs, a bright star: S/N 11.5, 60 rows (77 and 75 minutes).

Gold-v2's stars have no LSP: the LSP's negligible integral shifts each star's terms by one constant, which the scoring's
centring removes (A54, "What was kept"). Each star: 512 head draws, then importance sampling at 1 024, 4 096 and 16 384
draws on the reference's 27 population densities; the largest arm's draws kept (any population model later).

  production  2 tasks (``production-is``, gold-v2's selection, ``indices`` 0,74): one A100 80 GB, 1 CPU, 16 GB, 30 min
              (the head's sampling and the likelihood's compilation: minutes; 16 384 likelihoods with the LSP: about a
              minute on an A100 at the evaluator's measured cost). ≤ 1 A100-hour.

On ceph: two star files, under 10 MB (the kept draws). Read on the laptop (the folder fetched, gold-v2's references
beside it) with ``python studies/87_production_is_pilot.py --read``: seconds per arm, ESS, k̂, and each arm's terms against
the reference's, centred per star, in units of their combined error.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/87_production_is_pilot.py --machine rusty
    gaia-seismo-jobs submit production-is-pilot --context --resources
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

NAME = "production-is-pilot"
HEAD = "template-head-lsp-gband-v0/train/model_00.eqx"
STARS = (0, 74)
SELECTION = {"prior": "t1-v1", "strata": "0,0.1,0.3,1,3,1e9", "stratum_counts": ",".join(["8"] * 10 + ["10"] * 5),
             "epoch_strata": "0,55,95,1e9", "n_draw": 6000, "seed": 55}
ARM = {**SELECTION, "head": HEAD, "indices": ",".join(str(i) for i in STARS), "head_draws": 512,
       "is_draws": "1024,4096,16384"}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
       "time": "00:30:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(NAME, (Stage("production", "production-is", ARM, count=len(STARS), resources=GPU),),
               description="Study 87: production's IS route (study 62's head) on two gold stars, a pilot")


def read(folder: Path | None = None, gold: Path | None = None) -> list[dict]:
    """Each star's arms against its gold reference: seconds, ESS, k̂, and the centred deltas' spread in units of the
    combined error (the arm's se and the reference's runs' spread)."""
    import study_support as support
    folder = folder or support.DATA / "runs" / NAME / "production"
    gold = gold or support.DATA / "runs" / "gold-v2" / "reference"
    out = []
    for f in sorted(folder.glob("star_[0-9][0-9][0-9].npz")):
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            arms = {n: (np.asarray(z[f"{n}/terms"]), np.asarray(z[f"{n}/se"])) for n in meta["arms"]}
        with np.load(gold / f.name) as g:
            ref = np.asarray(g["terms"], float)
            runs = np.asarray(g["terms_runs"], float)
        ref_se = np.std(runs, axis=0, ddof=1) / np.sqrt(len(runs)) if len(runs) > 1 else np.zeros_like(ref)
        for n, (t, se) in arms.items():
            d = t - ref
            d -= d.mean()                                       # the per-star constant (the LSP's Occam factor) out
            pull = d / np.sqrt(se**2 + ref_se**2)
            a = meta["arms"][n]
            out.append({"star": meta["index"], "arm": n, "snr": round(meta["snr"], 2), "seconds": round(a["seconds"], 1),
                        "ess": round(a["ess"]), "k_hat": round(a["k_hat"], 2), "max_abs_delta": float(np.max(np.abs(d))),
                        "pull_sd": float(np.std(pull)), "pull_max": float(np.max(np.abs(pull)))})
    for r in out:
        print(r)
    return out


def numbers(rows: list[dict], folder: Path | None = None) -> dict:
    """The numbers A54 quotes (prefix isp): per star (Faint: star 0, Bright: star 74) and arm, seconds, ESS, k̂ and the
    pulls' sd and largest |pull|; the task's wall time (the done files)."""
    import study_support as support
    folder = folder or support.DATA / "runs" / NAME / "production"
    tag = {0: "Faint", 74: "Bright"}
    arm = {"is1024": "One", "is4096": "Four", "is16384": "Sixteen"}
    out = {}
    for r in rows:
        t = f"isp{tag[r['star']]}{arm[r['arm']]}"
        out |= {t + "Seconds": f"{r['seconds']:.1f}", t + "Ess": f"{r['ess']:,}".replace(",", "\\,"),
                t + "Khat": f"{r['k_hat']:.2f}", t + "PullSd": f"{r['pull_sd']:.2f}", t + "PullMax": f"{r['pull_max']:.1f}"}
    walls = [json.loads(f.read_text())["seconds"] for f in sorted((folder / "done").glob("*.json"))]
    peaks = [json.loads(f.read_text())["peak_memory_bytes"] for f in sorted((folder / "done").glob("*.json"))]
    for i, t in tag.items():                                         # the gold reference's own cost, both runs
        with np.load(support.DATA / "runs" / "gold-v2" / "reference" / f"star_{i:03d}.npz") as g:
            runs = json.loads(str(g["meta"]))["runs"]
        out[f"isp{t}RefMinutes"] = f"{sum(r['seconds'] for r in runs) / 60:.0f}"
    out["ispTaskMinutes"] = f"{max(walls) / 60:.1f}"
    out["ispPeakGb"] = f"{max(peaks) / 1e9:.1f}"
    return out


if __name__ == "__main__" and "--read" in sys.argv[1:]:
    import study_support as support
    support.replace_numbers("isp", numbers(read()))
