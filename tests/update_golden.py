"""Run the study steps in a temp root and freeze the numbers they export.

    python tests/update_golden.py            # steps 01-03            -> golden_numbers.json
    python tests/update_golden.py --cached   # steps 04 and 06, from the caches in data/
                                             #                         -> golden_numbers_cached.json

Only regenerate when a change is *meant* to alter the quoted numbers, and say why in the commit.

Steps 04 and 06 read the expensive results cached in data/ (Monte Carlo light curves and grids,
hierarchical grids, fits and chains). They run in about two minutes from the caches; without
them they take hours, so their test is skipped when the caches are absent.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).with_name("golden_numbers.json")
GOLDEN_CACHED = Path(__file__).with_name("golden_numbers_cached.json")
STUDIES = REPO / "studies"
STEPS = ["01_gaia_sampling", "02_population_spectrum_forecast", "03_single_star_methods"]
CACHED_STEPS = ["04_single_star_recovery", "06_hierarchical_inference"]
# Large caches the cached steps only read: linked into the temp root.
READ_ONLY_CACHES = ["seismo_mc.pkl", "hier_grids.pkl"]
# Caches a step may add entries to: copied, so the originals are never written.
WRITABLE_CACHES = ["hier_cache.pkl"]
# Wall-clock benchmarks vary between runs and machines.
TIMING_PREFIXES = ("cost", "cpuh", "usPerStar", "hPass", "hFit")


def caches_present() -> bool:
    return all((REPO / "data" / f).exists() for f in READ_ONLY_CACHES + WRITABLE_CACHES)


def run_steps(root: Path, steps=STEPS, with_caches: bool = False) -> dict:
    """Run ``steps`` with outputs under ``root``; return the numbers they export (timings removed)."""
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    if with_caches:
        for f in READ_ONLY_CACHES:
            (data / f).symlink_to(REPO / "data" / f)
        for f in WRITABLE_CACHES:
            shutil.copy(REPO / "data" / f, data / f)
    env = dict(os.environ, GAIA_SEISMO_ROOT=str(root), MPLBACKEND="Agg",
               PYTHONPATH=os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")]))
    for step in steps:
        proc = subprocess.run([sys.executable, str(STUDIES / f"{step}.py")], cwd=REPO, env=env,
                              capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"{step} failed:\n{proc.stderr[-4000:]}")
    numbers = json.loads((data / "numbers.json").read_text())
    return {k: v for k, v in numbers.items() if not k.startswith(TIMING_PREFIXES)}


if __name__ == "__main__":
    cached = "--cached" in sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        numbers = (run_steps(Path(tmp), CACHED_STEPS, with_caches=True) if cached
                   else run_steps(Path(tmp)))
    out = GOLDEN_CACHED if cached else GOLDEN
    out.write_text(json.dumps(numbers, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(numbers)} numbers to {out}")
