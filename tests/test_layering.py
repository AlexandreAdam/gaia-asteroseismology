"""Import rules of the package layout (design M2b, D6).

1. Each part of the package imports only from itself and the parts before it:

       foundations → observations → stars → simulation → star_inference → population_inference
       → validation

   so the file contract (M3) depends on the observations alone, the simulator (M4, M10) on no
   inference code, and the star models on neither.
2. The parts before the inference code import without matplotlib, so the simulator (M4) and a
   JAX backend (M9) do not drag in plotting.

``LAYERS`` maps each module prefix to its rank; the longest matching prefix wins. During M2b it
lists the current paths of each part; it ends as one prefix per top-level subpackage.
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
    "source": 1, "lightcurve": 1, "lightcurve_set": 1, "photometry": 1, "sampling.epochs": 1,
    # stars
    "stars": 2,
    # simulation
    "sampling": 3, "photometry.noise_model": 3,  # stars.populations joins in M2b.4
    # star inference
    "spectral": 4, "likelihoods": 4, "inference": 4,
    # population inference
    "population_inference": 5,
    # validation
    "validation": 6,
    # study support (leaves the package in M2b.5)
    "paths": 7, "plotting": 7,
}
WITHOUT_MATPLOTLIB = [name for name, rank in LAYERS.items() if rank <= 3]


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


def test_light_modules_import_without_matplotlib():
    present = [m for m in WITHOUT_MATPLOTLIB
               if (SRC / f"{m.replace('.', '/')}.py").exists()
               or (SRC / m.replace(".", "/") / "__init__.py").exists()]
    code = (f"import sys\nfor m in {present!r}:\n    __import__('{PACKAGE}.' + m)\n"
            "print(sorted(k for k in sys.modules if k.split('.')[0] == 'matplotlib')[:3])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", f"matplotlib imported by {present}: {out.stdout}"
