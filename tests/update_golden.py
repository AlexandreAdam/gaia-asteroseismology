"""Run the fast study steps (01-03) in a temp root and freeze their numbers.

    python tests/update_golden.py

Only regenerate when a change is *meant* to alter the quoted numbers, and say why in the commit.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).with_name("golden_numbers.json")
STEPS = ["01_gaia_window", "02_fisher_forecast", "03_seismology_context"]
# Wall-clock benchmarks vary between runs and machines.
TIMING_PREFIXES = ("cost", "cpuh")


def run_steps(root: Path) -> dict:
    """Run STEPS with outputs under `root`; return the numbers they export (timings removed)."""
    env = dict(os.environ, GAIA_SEISMO_ROOT=str(root), MPLBACKEND="Agg",
               PYTHONPATH=os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")]))
    for step in STEPS:
        subprocess.run([sys.executable, str(REPO / "scripts" / f"{step}.py")], cwd=REPO, env=env,
                       check=True, capture_output=True, text=True)
    numbers = json.loads((root / "data" / "numbers.json").read_text())
    return {k: v for k, v in numbers.items() if not k.startswith(TIMING_PREFIXES)}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        numbers = run_steps(Path(tmp))
    GOLDEN.write_text(json.dumps(numbers, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(numbers)} numbers to {GOLDEN}")
