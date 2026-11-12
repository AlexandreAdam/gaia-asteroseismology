"""The machine, through autoslurm: its roots, and moving files to and from it (design M5d, D3, D9).

autoslurm owns the machine profile (host, account, roots, environment). This module asks it for the execution
context, ``(project_root, results_root, remote or local, ssh host)``, and moves files:

* ``ship(local_dir, project_relative)``: put a directory at a path under the project root, once (skipped if a
  ``.shipped`` marker is there). Asked of autoslurm as G7; until then ``rsync`` over the profile's host, or a
  copy for a local profile.
* ``list_done(results_relative)``: which indices of which stages have a done marker (one listing).
* ``fetch(results_relative, local_dir)``: bring a directory under the results root back (G1, autoslurm's
  filtered retrieval; until then ``rsync``, or a copy).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``machine``         —           an autoslurm machine profile name (None: its default)
``project_root``    —           the machine's project root (autoslurm profile)
``results_root``    —           the machine's results root (autoslurm profile)
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D3 and D9; docs/cluster_workflow_pattern.md, "What belongs in autoslurm".
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class Machine:
    """What we need of an autoslurm execution context."""

    name: str
    project_root: str
    results_root: str
    is_remote: bool
    ssh_host: str | None

    def project_path(self, rel) -> str:
        return str(PurePosixPath(self.project_root) / str(rel))

    def results_path(self, rel) -> str:
        return str(PurePosixPath(self.results_root) / str(rel))


def machine(name: str | None = None) -> Machine:
    from autoslurm.execution import resolve_execution_context
    from autoslurm.utils import ssh_host_from_config
    ctx = resolve_execution_context(name)
    host = ssh_host_from_config(ctx.config, ctx.machine_name) if ctx.is_remote else None
    if ctx.project_root is None:
        raise ValueError(f"machine {ctx.machine_name}: its autoslurm profile needs a project_root")
    return Machine(ctx.machine_name, str(ctx.project_root), str(ctx.results_root), bool(ctx.is_remote), host)


def _ssh(m: Machine, command: str) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", *shlex.split(m.ssh_host), command], capture_output=True, text=True)


def ship(m: Machine, local_dir, project_relative) -> bool:
    """Put ``local_dir`` at ``project_root/project_relative`` once; True if it was copied now."""
    target = m.project_path(project_relative)
    if not m.is_remote:
        if (Path(target) / ".shipped").exists():
            return False
        tmp = Path(target + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(local_dir, tmp)
        (tmp / ".shipped").write_text("")
        shutil.rmtree(target, ignore_errors=True)
        tmp.rename(target)
        return True
    if _ssh(m, f"test -e {shlex.quote(target)}/.shipped").returncode == 0:
        return False
    _ssh(m, f"mkdir -p {shlex.quote(target)}")
    out = subprocess.run(["rsync", "-a", "--delete", f"{Path(local_dir)}/",
                          f"{m.ssh_host}:{target}/"], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"shipping {local_dir} to {m.name}:{target} failed: {out.stderr.strip()}")
    _ssh(m, f"touch {shlex.quote(target)}/.shipped")
    return True


def put_file(m: Machine, local_file, project_relative) -> None:
    """Copy one small file (a run file) to ``project_root/project_relative``, replacing it."""
    target = m.project_path(project_relative)
    if not m.is_remote:
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local_file, target)
        return
    _ssh(m, f"mkdir -p {shlex.quote(str(PurePosixPath(target).parent))}")
    out = subprocess.run(["rsync", "-a", str(local_file), f"{m.ssh_host}:{target}"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"copying {local_file} to {m.name}:{target} failed: {out.stderr.strip()}")


def fetch(m: Machine, results_relative, local_dir) -> Path:
    """Bring ``results_root/results_relative`` back into ``local_dir`` (replaced)."""
    source = m.results_path(results_relative)
    local_dir = Path(local_dir)
    local_dir.parent.mkdir(parents=True, exist_ok=True)
    if not m.is_remote:
        if not Path(source).is_dir():
            raise FileNotFoundError(f"{source} does not exist (has the run finished?)")
        shutil.rmtree(local_dir, ignore_errors=True)
        shutil.copytree(source, local_dir)
        return local_dir
    out = subprocess.run(["rsync", "-a", "--delete", f"{m.ssh_host}:{source}/", f"{local_dir}/"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"fetching {m.name}:{source} failed: {out.stderr.strip()}")
    return local_dir


def list_done(m: Machine, results_relative) -> dict[str, set[int]]:
    """Stage → indices with a done marker under ``results_root/results_relative`` (one listing; no contents)."""
    root = m.results_path(results_relative)
    if not m.is_remote:
        files = [str(p.relative_to(root)) for p in Path(root).glob("*/done/*.json")] if Path(root).is_dir() else []
    else:
        out = _ssh(m, f"cd {shlex.quote(root)} 2>/dev/null && ls -1 */done/*.json 2>/dev/null")
        files = out.stdout.split()
    done: dict[str, set[int]] = {}
    for f in files:
        stage, _, name = PurePosixPath(f).parts
        done.setdefault(stage, set()).add(int(name.removesuffix(".json")))
    return done
