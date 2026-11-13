"""A run as data: named stages, each a registered task with its configuration (design M5d, D2).

A run is what a study asks the cluster (or the laptop) to compute. It is a DAG of stages,

    Run(name, stages),   Stage(name, task, config, count, resources, depends_on),

where ``task`` names a registered task (its ``gaia-seismo-task`` command), ``config`` holds that task's options
by name (scalars: ``registry`` checks them before any job is written), ``count`` is the number of indices (the
size of the Slurm array; 1 for a single job), ``resources`` is a plain dict of Slurm keys used only by the jobs
layer, and ``depends_on`` lists earlier stages that must finish first (the Slurm dependencies; a task names the
stages it reads in its own options). Each job receives its stage's options one by one on its command line, so
the job script and the bundle JSON say everything; the run file (``data/runs/<name>/run.json``) is the local
record of the whole run.

Its hash, the sha256 of its canonical JSON (sorted keys, no whitespace), identifies it in every output.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``name``            —           run or stage name: letters, digits, ``-``, ``_``
``task``            —           name of a registered task (``tasks.registry``), its command
``config``          —           the task's options, by name
``count``           N           indices of a stage, 0 … N − 1
``resources``       —           Slurm keys for the stage's job (jobs layer only)
``depends_on``      —           earlier stages whose outputs the stage reads
``run_hash``        —           sha256 of the run's canonical JSON
==================  ==========  ===============================================================

Reference: design/M5d_compute.md, D2; docs/cluster_workflow_pattern.md, "A run is data".
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


@dataclass(frozen=True)
class Stage:
    """One stage of a run: a registered task, its configuration and its indices."""

    name: str
    task: str
    config: dict = field(default_factory=dict)
    count: int = 1
    resources: dict = field(default_factory=dict)
    depends_on: tuple = ()

    def __post_init__(self):
        if not NAME.match(self.name):
            raise ValueError(f"stage name {self.name!r}: letters, digits, '-' and '_' only")
        if int(self.count) < 1:
            raise ValueError(f"stage {self.name}: count must be ≥ 1")
        object.__setattr__(self, "count", int(self.count))
        object.__setattr__(self, "depends_on", tuple(self.depends_on))
        json.dumps(self.config)                                   # plain JSON only
        json.dumps(self.resources)

    def to_dict(self) -> dict:
        return {"name": self.name, "task": self.task, "config": self.config, "count": self.count,
                "resources": self.resources, "depends_on": list(self.depends_on)}


@dataclass(frozen=True)
class Run:
    """A named DAG of stages (module docstring)."""

    name: str
    stages: tuple
    description: str = ""

    def __post_init__(self):
        if not NAME.match(self.name):
            raise ValueError(f"run name {self.name!r}: letters, digits, '-' and '_' only")
        stages = tuple(s if isinstance(s, Stage) else Stage(**s) for s in self.stages)
        if not stages:
            raise ValueError("a run needs at least one stage")
        seen = set()
        for s in stages:
            if s.name in seen:
                raise ValueError(f"stage {s.name} appears twice")
            missing = [d for d in s.depends_on if d not in seen]
            if missing:
                raise ValueError(f"stage {s.name} depends on {missing}, which must be earlier stages")
            seen.add(s.name)
        object.__setattr__(self, "stages", stages)

    def stage(self, name: str) -> Stage:
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(f"run {self.name} has no stage {name!r}")

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description,
                "stages": [s.to_dict() for s in self.stages]}

    @classmethod
    def from_dict(cls, d: dict) -> Run:
        return cls(d["name"], tuple(Stage(**s) for s in d["stages"]), d.get("description", ""))

    @property
    def run_hash(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode()).hexdigest()

    def write(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        return path

    @classmethod
    def read(cls, path) -> Run:
        return cls.from_dict(json.loads(Path(path).read_text()))


def canonical_json(obj) -> str:
    """Sorted keys, no whitespace: the form that is hashed."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))
