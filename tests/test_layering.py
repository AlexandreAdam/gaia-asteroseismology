"""Import rules of the package layout (design M2, D4; forward constraints for M3 and M4).

1. The new layout never imports a flat module. Flat modules may import from the new layout
   while they shrink; never the reverse. ``FLAT_MODULES`` loses an entry each time one is deleted.
2. The core data objects never import inference, simulation, study or plotting code, so the file
   contract (``io/``, M3) can depend on them alone.
3. The core objects, the samplers and the star models import without matplotlib, so the
   simulator (M4) and a JAX backend (M9) do not drag in plotting.
"""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE = "gaia_asteroseismology"
SRC = Path(__file__).resolve().parents[1] / "src" / PACKAGE

FLAT_MODULES = {"common", "gaia_nsl", "population", "seismo", "seismo_mc", "hier", "spectral"}
CORE = ["conventions", "coordinates", "source", "lightcurve", "lightcurve_set", "photometry",
        "sampling.epochs"]
NOT_FOR_CORE = ["likelihoods", "inference", "population_inference", "simulation", "validation",
                "plotting", "paths", *FLAT_MODULES]
WITHOUT_MATPLOTLIB = ["conventions", "coordinates", "source", "lightcurve", "lightcurve_set",
                      "photometry", "sampling", "stars"]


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


def is_under(name: str, roots) -> bool:
    return any(name == r or name.startswith(r + ".") for r in roots)


NEW_LAYOUT = [p for p in SRC.rglob("*.py") if module_name(p).split(".")[0] not in FLAT_MODULES]


@pytest.mark.parametrize("path", NEW_LAYOUT, ids=module_name)
def test_new_layout_does_not_import_flat_modules(path):
    bad = sorted({m for m in imported_modules(path) if is_under(m, FLAT_MODULES)})
    assert not bad, f"{module_name(path)} imports flat modules {bad}"


@pytest.mark.parametrize("path", [p for p in SRC.rglob("*.py") if is_under(module_name(p), CORE)],
                         ids=module_name)
def test_core_does_not_import_downstream_code(path):
    bad = sorted({m for m in imported_modules(path) if is_under(m, NOT_FOR_CORE)})
    assert not bad, f"{module_name(path)} imports {bad}"


def test_light_modules_import_without_matplotlib():
    present = [m for m in WITHOUT_MATPLOTLIB
               if (SRC / f"{m}.py").exists() or (SRC / m / "__init__.py").exists()]
    code = (f"import sys\nfor m in {present!r}:\n    __import__('{PACKAGE}.' + m)\n"
            "print(sorted(k for k in sys.modules if k.split('.')[0] == 'matplotlib')[:3])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", f"matplotlib imported by {present}: {out.stdout}"
