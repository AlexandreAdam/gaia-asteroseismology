"""Code snapshots: the exact tree a run uses, built here and shipped once (design M5d, D3).

A snapshot holds what a task imports, ``src/`` and ``pyproject.toml`` (not the notes, figures or studies). For
a clean working tree it is ``git archive`` of the commit; for a dirty one (a development run) it is the tracked
and untracked, non-ignored files of those paths as they are now. Either way it gets two files
at its root,

    CODE_ID        the code id (commit, or commit+diff hash),
    DEPENDENCIES   the hash of pyproject's dependency list,

which ``tasks.provenance`` reads on the machine (the snapshot has no ``.git``). A snapshot is built once per id
into ``data/snapshots/<id>/`` and reused.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``code_id``         —           commit, or commit+diff hash
``repo``            —           the repository the snapshot is taken from
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D3; docs/cluster_workflow_pattern.md, "Code on the cluster".
"""
from __future__ import annotations

import io
import shutil
import subprocess
import tarfile
from pathlib import Path

from ..tasks import provenance
from .layout import LOCAL_SNAPSHOTS, REPO

PATHS = provenance.CODE_PATHS


def _git(repo, *args, binary=False):
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True)
    return out.stdout if binary else out.stdout.decode()


def build_snapshot(repo=REPO, cache=LOCAL_SNAPSHOTS) -> tuple[str, Path]:
    """The code id of ``repo`` as it is now, and its snapshot directory (built if absent)."""
    repo = Path(repo)
    code = provenance.code_id_from_git(repo)
    target = Path(cache) / code.replace("+", "_")
    if (target / "CODE_ID").exists():
        return code, target
    tmp = target.with_name(target.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    if "+" not in code:                                      # clean: exactly the commit
        archive = _git(repo, "archive", "--format=tar", "HEAD", *PATHS, binary=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tmp, filter="data")
    else:                                                    # dirty: the working tree as it is
        for rel in _git(repo, "ls-files", "-co", "--exclude-standard", "-z", "--", *PATHS).split("\0"):
            src = repo / rel
            if rel and src.is_file():
                dst = tmp / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    (tmp / "CODE_ID").write_text(code + "\n")
    (tmp / "DEPENDENCIES").write_text(provenance.dependency_hash(tmp / "pyproject.toml") + "\n")
    shutil.rmtree(target, ignore_errors=True)
    tmp.rename(target)
    return code, target
