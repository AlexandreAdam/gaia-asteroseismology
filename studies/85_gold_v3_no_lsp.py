"""
Study 85: gold-v3 part (a), gold-v2's stars without an LSP finished (lab notebook A54, section "v3"; design
T1_production_rehearsal_and_dr4_first_look.md, §1b).

gold-v2 (study 70) was cancelled before its rich cells ran: of its 130 stars (15 cells of G epochs × S/N, 8 a cell for
sparse and typical epochs, 10 for rich), 84 have both reference runs, 11 one run, 35 none, and 44 of these 46 are rich,
v2's reason to exist. This run computes only those 46 (``indices``), at gold-v2's selection and settings, reusing by the
star's identity in the pool first gold-v2's finished runs (the 11 single runs give only their second run to compute),
then gold-v1's, for the 13 of them that gold-v1 also selected and gold-v2 never reached (36, 77, 100–102, 110–113,
120–123): a finished gold-v1 star is copied in seconds, a single run kept. No arms: they run once part (b), the stars
with an LSP (study 84's pilot first), is done too, with production's head on both.

  reference  46 tasks (``gold-reference``, ``indices`` the unfinished stars, ``reuse_run`` gold-v2 then gold-v1): two
             runs per star at gold-v2's settings (1000 live points, half replaced per step by 20 slice moves), each saved
             as it finishes, so a task stopped by its limit and run again does only the runs it lacks. One A100 80 GB,
             1 CPU, 32 GB, 8 h (gold-v1's bright stars took up to 3.6 hours a run).

  Worst case 368 A100-hours (46 × 8 h, the limit). Expected about 80–120: 81 runs at most (35 × 2 + 11), gold-v2's
  rich runs took 59 minutes in the median, bright ones up to 3.6 hours, fewer runs where gold-v1 has them. At most 16
  tasks at once (the gpu QOS's 16 GPUs), so about three waves, roughly 6–20 hours' wall time.

On ceph: 46 star files and their runs, under 100 MB. gold-v2's 84 finished stars stay in gold-v2/reference: the gold
sample is assembled from both (``gold-summary`` later, or study 70's analysis reading both folders).

``python studies/85_gold_v3_no_lsp.py --check`` recomputes the unfinished list from gold-v2's fetched references.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/85_gold_v3_no_lsp.py --machine rusty
    gaia-seismo-jobs submit gold-v3-no-lsp --context --resources
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

NAME = "gold-v3-no-lsp"
STRATA, V1_COUNTS = "0,0.1,0.3,1,3,1e9", "20,20,24,32,32"              # gold-v1's selection: S/N strata only
EPOCHS = "0,55,95,1e9"
V2_COUNTS = ",".join(["8"] * 10 + ["10"] * 5)                          # gold-v2's selection (study 70)
UNFINISHED = (36, 77, 81, 83, 84, 85, 86, 89, *range(92, 130))          # gold-v2's stars without a finished reference
SINGLE_RUN = (36, 77, 81, 83, 84, 86, 89, 92, 93, 94, 95)               # of these, those with one run done
REFERENCE = {"prior": "t1-v1", "strata": STRATA, "stratum_counts": V2_COUNTS, "epoch_strata": EPOCHS, "n_draw": 6000, "seed": 55,
             "runs": 2, "n_live": 1000, "delete": 0.5, "inner_steps": 20, "alpha": 0.1,
             "reuse_run": "gold-v2,gold-v1", "reuse_strata": f"{STRATA}/{STRATA}",
             "reuse_counts": f"{V2_COUNTS}/{V1_COUNTS}", "reuse_epoch_strata": f"{EPOCHS}/",
             "indices": ",".join(str(i) for i in UNFINISHED)}
LOCAL = {**REFERENCE, "n_draw": 600, "stratum_counts": ",".join(["1"] * 15), "reuse_counts": ",".join(["1"] * 15)
         + "/6,6,6,6,6", "indices": "14", "runs": 1, "n_live": 60, "inner_steps": 5, "max_iterations": 40, "refits": 0,
         "offsets_x": "0,0.1", "offsets_d": "0", "chunk": 1024}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "time": "08:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run(local: bool = False):
    from gaia_asteroseismology.tasks import Run, Stage
    return Run(NAME, (Stage("reference", "gold-reference", LOCAL if local else REFERENCE,
                            count=1 if local else len(UNFINISHED), resources={} if local else GPU),),
               description="Study 85: gold-v3 (a), gold-v2's 46 unfinished stars without an LSP (44 rich); no arms")


def check(folder: Path | None = None) -> tuple[list[int], list[int]]:
    """gold-v2's unfinished stars and those with one run, from its fetched references; compared with the run's list."""
    import study_support as support
    folder = folder or support.DATA / "runs" / "gold-v2" / "reference"
    unfinished = [i for i in range(130) if not (folder / f"star_{i:03d}.npz").exists()]
    single = [i for i in unfinished if any((folder / f"star_{i:03d}_run{r}.npz").exists() for r in (0, 1))]
    print(f"{len(unfinished)} unfinished, {len(single)} with one run; the run's list "
          f"{'matches' if tuple(unfinished) == UNFINISHED and tuple(single) == SINGLE_RUN else 'DIFFERS'}")
    return unfinished, single


if __name__ == "__main__" and "--check" in sys.argv[1:]:
    check()
