"""
Study 94: the two methods built after study 89, on four gold stars first (lab notebook A54, "Every method on the gold
stars", "Does the network need a different architecture?").

Study 89 found the network's methods failing in two ways (A54, Figure bp04): unguided proposals ignore the population on
faint stars, and every network proposal is wider than a bright star's likelihood peak; inside the population the
target is a comb of alias peaks no network draw resolves. Two methods that move the draws with the exact likelihood
were then built in ``production-is`` and tested on the laptop:

  hybrid<C>  the network places a small adaptive grid of at most C cells over (x, u) (A51's network-seeded grid), its
             cells drawn in proportion to their likelihood mass, the other five coordinates from the network's kernels,
             every draw importance-weighted with the full likelihood;
  smc<N>     twisted sequential Monte Carlo on the network's reverse chain, guided to the population, with
             Metropolis–Hastings moves under the exact likelihood at 8 levels below noise 0.3 (A53's S4): the likelihood
             moves the particles into the comb.

Their cost on an A100 is unmeasured, so a pilot of four stars of gold-v2's selection, spanning the cells: star 0 (sparse,
faint), 20 (sparse, S/N 0.9), 32 (sparse, S/N 3.1) and 80 (rich epochs, no signal), the stars of A54's draws figure
where it has them.

  pilot  4 tasks (``production-is``, study 62's head): the hybrid at 300, 1 000 and 3 000 cells (16 384 draws each), SMC
         at 1 024 particles (256 steps, 8 checkpoints, 2 moves each), and beside them the kernels and the guided flow at
         16 384 draws (128 integration steps) for comparison. One A100 80 GB, 1 CPU, 16 GB, 1 hour.

Worst case 4 A100-hours, expected about 1. On ceph: four star files (a few MB). Read with study 88: each arm's terms
against the references (``--score pilot:hybrid1000`` etc.), its seconds, ESS and k̂; it sizes the full run on all 130
gold stars.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/94_new_arms_pilot.py --machine rusty
    gaia-seismo-jobs submit new-arms-pilot --context --resources
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

NAME = "new-arms-pilot"
HEAD = "template-head-lsp-gband-v0/train/model_00.eqx"
STARS = (0, 20, 32, 80)
SELECTION = {"prior": "t1-v1", "strata": "0,0.1,0.3,1,3,1e9", "stratum_counts": ",".join(["8"] * 10 + ["10"] * 5),
             "epoch_strata": "0,55,95,1e9", "n_draw": 6000, "seed": 55}
ARMS = {**SELECTION, "head": HEAD, "indices": ",".join(str(i) for i in STARS), "head_draws": 512, "head_steps": 128,
        "is_draws": "16384", "flow_draws": "16384", "flow_forms": "tmpd", "hybrid_cells": "300,1000,3000",
        "hybrid_draws": 16384, "smc_particles": "1024", "smc_steps": 256, "smc_checkpoints": 8, "smc_mh": 2}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "16G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(NAME, (Stage("pilot", "production-is", ARMS, count=len(STARS), resources=GPU),),
               description="Study 94: the hybrid and twisted SMC with the likelihood, a pilot on four gold stars")


ARM_WORDS = {"is16384": "Kernels", "tmpd16384": "Guided", "hybrid300": "HybridThreeHundred",
             "hybrid1000": "HybridThousand", "hybrid3000": "HybridThreeThousand", "smc1024": "Smc"}
STAR_WORDS = {0: "Zero", 20: "Twenty", 32: "ThirtyTwo", 80: "Eighty"}


def read(path: Path | None = None) -> dict:
    """The pilot against the gold references (study 88's ``score_star``): per arm and star the centred rms of the 27
    terms' errors [nat], the largest pull, the median effective sample under the 27 densities, k̂ and the seconds;
    numbers ``nap…`` (A54, "Moving the draws with the likelihood"). An arm whose terms are not finite, or whose log Z
    is beyond any likelihood's (|log Z| > 10⁶: an overflow), is reported as broken for that star."""
    import importlib.util

    import study_support as support
    spec = importlib.util.spec_from_file_location("s88", Path(__file__).with_name("88_gold_v3_scoring.py"))
    s88 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s88)
    runs = support.DATA / "runs"
    folder = path or runs / NAME / "pilot"
    refs = s88.load_references(runs)
    out, nums = {}, {}
    for arm, word in ARM_WORDS.items():
        rows = s88.load_arm(folder, arm)
        for key, v in rows.items():
            star = key[1]
            with np.load(folder / f"star_{star:03d}.npz") as z:
                meta = json.loads(str(z["meta"]))["arms"][arm]
                ess = float(np.median(z[f"{arm}/ess_population"]))
            broken = not np.all(np.isfinite(v["terms"])) or abs(meta.get("log_z", 0.0)) > 1e6
            sc = None if broken or key not in refs else s88.score_star(v, refs[key])
            out[(arm, star)] = {"broken": broken, "ess": ess, "k_hat": v["k_hat"], "seconds": v["seconds"],
                                "log_z": meta.get("log_z"), **(sc or {})}
            tag = f"nap{word}{STAR_WORDS[star]}"
            nums[tag + "Spread"] = "broken" if sc is None else f"{sc['spread']:.2f}"
            nums[tag + "Pull"] = "--" if sc is None else f"{sc['pull_max']:.0f}"
            nums[tag + "Ess"] = f"{ess:.0f}"
            nums[tag + "Sec"] = f"{v['seconds']:.0f}"
            if broken:
                nums[tag + "LogZ"] = f"{meta.get('log_z', float('nan')):.1e}"
        sec = [out[(arm, k[1])]["seconds"] for k in rows]
        nums[f"nap{word}SecMin"], nums[f"nap{word}SecMax"] = f"{min(sec):.0f}", f"{max(sec):.0f}"
    if refs:
        snr = {k[1]: refs[k]["snr"] for k in refs if not k[0] and k[1] in STAR_WORDS}
        for star, word in STAR_WORDS.items():
            if star in snr:
                nums[f"napSnr{word}"] = f"{snr[star]:.2f}"
    support.replace_numbers("nap", nums)
    return {"rows": out, "numbers": nums}


if __name__ == "__main__" and "--read" in sys.argv[1:]:
    for (arm, star), r in read()["rows"].items():
        print(f"{arm:12s} {star:3d} {'broken' if r['broken'] else round(r['spread'], 3)} ess {r['ess']:.0f} "
              f"{r['seconds']:.0f} s")
