"""
Study 82: the December list's DR4 identities and pre-cut, then the epochs' fetch (T1.18 items 1, 2; audit D6).

After study 81's downloads (the list's DR4 rows, the quiet stars, the commanded scan law), on the cluster:

1. **Run ``dr4-list-v0``** (one Slurm job, ``dr4-list``; ``tasks.dr4_campaign``): the list's DR4 identities (only
   unambiguous ones kept, the losses counted) and the **DR4 pre-cut** (decided 2026-11-28): T1's G range and study
   50's luminosity bound with DR4's parallaxes (zero point ``ZERO_POINT``, stated: register C2), so that only stars
   that can be in T1 have their epochs fetched (the list's 3.9 × 10⁶ stars would be some 78 000 anonymous DataLink
   calls). Writes ``precut.npz`` (the sources of every later stage), ``sources.npz``, ``identity.npz`` and the counts.
   One task: 1 core, 16 GB, under an hour (``genx``); four small files on ceph.
2. **The epochs' fetch** (a login node, in tmux; ``--fetch-epochs list``, ``--fetch-epochs quiet``;
   ``gaia_archive.fetch_raw_epochs``): every pre-cut star's and every quiet star's DR4 epoch photometry, kept raw, in
   batches of ``PER_FILE`` stars (``data/dr4_epochs/<list|quiet>/batch_<k>.zip``, ~45 MB each); ``--part i --parts n``
   shares a fetch among n processes (batch k to the process with k mod n = i); each resumes where it stopped. The
   quiet stars' fetch needs only study 81 and may start at once.

Then study 83, the campaign.

Usage (Alexandre; ``GAIA_SEISMO_ROOT`` the project folder on ceph, as for study 81):

    gaia-seismo-jobs plan studies/82_dr4_list.py --machine rusty
    gaia-seismo-jobs submit dr4-list-v0 --context --resources
    python studies/82_dr4_list.py --fetch-epochs quiet --part 0 --parts 2      # login node, tmux; and part 1
    python studies/82_dr4_list.py --fetch-epochs list --part 0 --parts 4       # after dr4-list-v0; parts 1–3
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

from gaia_asteroseismology.tasks import Run, Stage  # noqa: E402

NAME = "dr4-list-v0"
TABLES = "data/dr4_tables"                       # study 81's outputs, under the project folder
EPOCHS = "data/dr4_epochs"                       # the raw batches
LIST_FILE = "december-list-refine-v0/summary/list.npz"
PRECUT = f"{NAME}/list/precut.npz"
QUIET = f"{TABLES}/quiet_sources.npz"
ZERO_POINT = "0.0"            # mas, stated (register C2): DR4's is unknown; 0 keeps more stars than DR3's −0.017
PER_FILE = 1000               # stars a raw batch
LIST = {"partition": "genx", "cpus_per_task": 1, "mem": "16G", "time": "01:00:00",
        "environment": {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}}


def run(local: bool = False) -> Run:
    opts = {"list_file": LIST_FILE, "rows": f"{TABLES}/list_rows.npz", "zero_point": ZERO_POINT}
    return Run(NAME, (Stage("list", "dr4-list", opts, resources={} if local else LIST),),
               description="Study 82: the December list's DR4 identities and the DR4 pre-cut")


def fetch_epochs(kind: str, part: int = 0, parts: int = 1, load=None, wait: float = 30.0):
    """Step 2 on a login node (module docstring): the pre-cut list's or the quiet stars' raw epochs."""
    from gaia_asteroseismology.observations import gaia_archive as archive
    ids_file = support.ROOT / {"list": PRECUT, "quiet": QUIET}[kind]
    if not ids_file.exists():
        raise FileNotFoundError(f"{ids_file}: {'run dr4-list-v0' if kind == 'list' else 'study 81 --fetch-quiet'} first")
    with np.load(ids_file) as f:
        ids = f["source_id"]
    kw = {} if load is None else {"load": load}
    return archive.fetch_raw_epochs(ids, support.ROOT / EPOCHS / kind, per_file=PER_FILE, part=part, parts=parts,
                                    wait=wait, **kw)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--fetch-epochs" in args:
        kind = args[args.index("--fetch-epochs") + 1]
        part = int(args[args.index("--part") + 1]) if "--part" in args else 0
        parts = int(args[args.index("--parts") + 1]) if "--parts" in args else 1
        fetch_epochs(kind, part, parts)
    else:
        print(__doc__)
