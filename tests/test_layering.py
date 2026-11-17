"""Import rules of the package layout (design M2b, D6).

1. Each part of the package imports only from itself and the parts before it:

       foundations → observations → stars → simulation → star_inference → population_inference
       → validation → tasks → jobs

   so the file contract (M3) depends on the observations alone, the simulator (M4, M10) on no
   inference code, and the star models on neither.
2. No package module imports matplotlib (design M2b, D5): plotting lives in
   ``studies/study_support.py``, so the simulator (M4), a JAX backend (M9) and batch jobs on
   DR4 never drag it in.

``LAYERS`` maps each module prefix to its rank; the longest matching prefix wins.
"""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE = "gaia_asteroseismology"
SRC = Path(__file__).resolve().parents[1] / "src" / PACKAGE

LAYERS = {
    # foundations
    "conventions": 0, "coordinates": 0,
    # observations
    "observations": 1,
    # stars
    "stars": 2,
    # simulation
    "simulation": 3,
    # star inference
    "star_inference": 4,
    # population inference
    "population_inference": 5,
    # validation
    "validation": 6,
    # the amortized pipeline's data (M10): after validation, whose generative model it draws from
    "amortized": 6.5,
    # the work layer of cluster runs (design M5d)
    "tasks": 7,
    # the jobs layer (autoslurm), last: nothing imports it
    "jobs": 8,
}


def module_name(path: Path) -> str:
    parts = path.relative_to(SRC).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def imported_modules(path: Path):
    """Package-relative names of the package modules imported by ``path`` (absolute or relative)."""
    name = module_name(path)
    package = name.split(".") if path.name == "__init__.py" else name.split(".")[:-1]
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - node.level + 1]
                target = [*base, *(node.module.split(".") if node.module else [])]
            elif (node.module or "").startswith(PACKAGE):
                target = node.module.split(".")[1:]
            else:
                continue
            yield ".".join(target)
            for alias in node.names:                   # `from . import x` imports module x
                yield ".".join([*target, alias.name])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(PACKAGE + "."):
                    yield alias.name.split(".", 1)[1]


def layer(name: str) -> int:
    """Rank of a package module: that of its longest matching prefix in ``LAYERS``."""
    matches = [p for p in LAYERS if name == p or name.startswith(p + ".")]
    if not matches:
        raise KeyError(f"{name} is not assigned to a layer in LAYERS")
    return LAYERS[max(matches, key=len)]


MODULES = [p for p in SRC.rglob("*.py") if module_name(p)]


@pytest.mark.parametrize("path", MODULES, ids=module_name)
def test_imports_only_from_earlier_layers(path):
    rank = layer(module_name(path))
    bad = sorted({m for m in imported_modules(path) if layer(m) > rank})
    assert not bad, f"{module_name(path)} (layer {rank}) imports later layers: {bad}"


@pytest.mark.slow
def test_package_imports_without_matplotlib():
    names = sorted({module_name(p) for p in MODULES})
    code = (f"import sys\nfor m in {names!r}:\n    __import__('{PACKAGE}.' + m)\n"
            "print(sorted(k for k in sys.modules if k.split('.')[0] == 'matplotlib')[:3])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", f"importing the package loads matplotlib: {out.stdout}"
