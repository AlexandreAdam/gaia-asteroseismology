"""
Study 42: the infrared catalogue for T1.7, staged on ceph before DR4 (lab notebook A34).

T1.7's luminosities and temperatures need 2MASS J, H, K_s and AllWISE W1, W2 for every giant of T1 (of order 10⁶ in
DR4). Rather than the Gaia archive's cross-match tables, fetched in the middle of DR4's traffic, the catalogue is
staged on ceph now and the cross-match done locally (``observations.infrared``): AllWISE's source catalogue, which
carries each source's 2MASS association, read from IRSA's public S3 bucket (Parquet, partitioned by order-5 HEALPix
pixels), only the columns T1.7 needs and only sources brighter than 12 in W1 or K_s (T1's giants have G ≤ 13 and are
red: K_s ≲ 11).

  allwise   96 tasks (``allwise-block``): block i of contiguous order-5 pixels (128 each), read with pyarrow, filters
            pushed down, written as block_<i>.npz. Network-bound, almost no CPU: 1 CPU, 4 GB, 2 h. Resumes (a written
            block is skipped). Writes 96 files, a few GB in all (the bright fraction of AllWISE's 747 M sources).
  match-dr3 one task (``infrared-match``), after allwise: study 41's DR3 sample (data/dr3_rehearsal/sample.npz, copied
            to ``GAIA_FILE``) matched within 1.5″ at AllWISE's epoch. Writes match.npz. Optional: the laptop can do it
            on fetched blocks instead.

**The route** (2026-11-20): stream from IRSA's public S3 bucket, over plain HTTPS (rusty's pyarrow has no S3
module), only the 17 columns T1.7 needs, keep only sources brighter than 12 in W1 or K_s, and write that cut to ceph (a
few GB); nothing of the full catalogue (12 288 files, 365 GB, listed 2026-11-20) is copied. Parquet stores each column apart, so only those columns' bytes travel; ``--estimate`` reads a
sample of the files' footers first and gives the transfer exactly. It runs by hand on a rusty login node (scicomp,
2026-11-20: plain downloads are fine at 1–2 Gbit/s), inside tmux (``--here``), or as Slurm tasks; it needs pyarrow
(any build: the files are read through Python file objects that fetch byte ranges).
Fallback: IRSA's query service, the cut applied on their server, for a laptop (``--irsa``).

Usage:

    python studies/42_infrared_catalogue.py --estimate             # what streaming our columns transfers (footers only)
    python studies/42_infrared_catalogue.py --schema               # the catalogue's columns (check before the first run)
    python studies/42_infrared_catalogue.py --irsa OUT [--workers 4]   # the laptop route, into OUT/allwise_tap/ (resumes)
    python studies/42_infrared_catalogue.py --match OUT GAIA.npz   # the cross-match of GAIA.npz on what was fetched
    python studies/42_infrared_catalogue.py --here OUT [--first N] # the Parquet route by hand, into OUT/allwise/
    gaia-seismo-jobs plan studies/42_infrared_catalogue.py --machine <profile>   # or as Slurm tasks
    gaia-seismo-jobs submit infrared-catalogue-v0 --context --resources

The laptop route needs astroquery only; the streaming route needs pyarrow (no S3 support required) where it runs.
"""
from __future__ import annotations

import sys
from pathlib import Path

from gaia_asteroseismology.tasks import Run, Stage

NAME = "infrared-catalogue-v0"
N_BLOCKS, N_SLICES, MAG_MAX = 96, 180, 12.0
GAIA_FILE = ""                      # set to the DR3 sample's path on ceph to plan the match stage
SOURCE = ""                         # "": IRSA's S3 bucket, streamed (a local copy's path otherwise)
CPU = {"cpus_per_task": 1, "mem": "4G", "time": "02:00:00"}
MATCH_CPU = {"cpus_per_task": 1, "mem": "16G", "time": "01:00:00"}


def run(local: bool = False) -> Run:
    opts = {"n_blocks": 3 if local else N_BLOCKS, "mag_max": MAG_MAX, **({"source": SOURCE} if SOURCE else {})}
    stages = [Stage("allwise", "allwise-block", opts,
                    count=3 if local else N_BLOCKS, resources={} if local else CPU)]
    if GAIA_FILE or local:
        stages.append(Stage("match-dr3", "infrared-match",
                            {"gaia_file": GAIA_FILE, "n_blocks": 3 if local else N_BLOCKS},
                            resources={} if local else MATCH_CPU, depends_on=("allwise",)))
    return Run(NAME, tuple(stages), description="Study 42: AllWISE with 2MASS, bright stars, staged on ceph for T1.7")


def irsa(out: str, workers: int = 4):
    """The laptop route: the 180 declination bands by IRSA's TAP service, ``workers`` at a time, into OUT/allwise_tap/."""
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from gaia_asteroseismology.tasks.infrared import fetch_slice
    target, t0, done = Path(out) / "allwise_tap", time.time(), 0

    def one(i):
        for attempt in range(6):
            try:
                return fetch_slice(i, N_SLICES, target, MAG_MAX)
            except Exception as error:                     # noqa: BLE001 (a busy service, a dropped connection)
                print(f"  band {i}, attempt {attempt + 1}: {error!r:.80}", flush=True)
                time.sleep(min(60 * 2**attempt, 600))
        return {"slice": i, "failed": True}

    with ThreadPoolExecutor(workers) as pool:
        for fut in as_completed([pool.submit(one, i) for i in range(N_SLICES)]):
            r = fut.result()
            done += 1
            print(f"{done}/{N_SLICES} {r} {(time.time() - t0) / 60:.0f} min", flush=True)


def match(out: str, gaia_file: str):
    """The cross-match of ``gaia_file`` on the fetched catalogue, into OUT/match.npz: the blocks in OUT/allwise/ (the
    Parquet route, ``--here``) if there, the bands in OUT/allwise_tap/ (``--irsa``) otherwise."""
    from types import SimpleNamespace

    from gaia_asteroseismology.tasks.infrared import infrared_match
    stage = "allwise" if (Path(out) / "allwise").is_dir() else "allwise_tap"
    ctx = SimpleNamespace(output_root=Path(out) / "x", output_dir=Path(out), index=0)
    print(infrared_match(ctx, gaia_file=gaia_file, catalogue_run=".", catalogue_stage=stage, n_blocks=N_BLOCKS))


def here(out: str, first: int | None = None):
    """The download by hand (a login or transfer node): the allwise stage's tasks one after the other."""
    from gaia_asteroseismology.tasks import run_index
    r = run()
    stage = r.stages[0]
    for i in range(stage.count if first is None else min(first, stage.count)):
        print(run_index(r, stage.name, i, Path(out)), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--schema" in args:
        from gaia_asteroseismology.tasks.infrared import schema
        print(schema())
    elif "--estimate" in args:
        from gaia_asteroseismology.observations.infrared import COLUMNS
        from gaia_asteroseismology.tasks.infrared import transfer_estimate
        e = transfer_estimate(COLUMNS)
        print(f"{e['files']} files, {e['rows']:.3g} rows; all columns {e['all_columns_gb']:.0f} GB; "
              f"our {len(COLUMNS) - 1} columns {e['our_columns_gb']:.0f} GB (from {e['sampled']} files' footers)")
    elif "--irsa" in args:
        workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 4
        irsa(args[args.index("--irsa") + 1], workers)
    elif "--match" in args:
        i = args.index("--match")
        match(args[i + 1], args[i + 2])
    elif "--here" in args:
        out = args[args.index("--here") + 1]
        first = int(args[args.index("--first") + 1]) if "--first" in args else None
        here(out, first)
    else:
        print(__doc__)
