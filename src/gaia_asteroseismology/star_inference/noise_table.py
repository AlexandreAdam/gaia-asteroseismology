"""The one noise model's θ for each star: the per-star fit's bins as a table (2026-12-11; PLAN T1.35 (2) (c)).

The per-star fit (``noise_star_fit``, task ``noise-v5-star-fit``) gives θ per G bin, bin b covering [G_b, G_{b+1}),
in one ``star_fit_<b>.json`` each. A star of magnitude G takes the θ of its bin,

    θ(G) = θ_b   for G_b ≤ G < G_{b+1},

with no interpolation: θ steps at the bins' edges (at 12.85 and 13.0 the AF window and the gate change, and κ_W
doubles at 13), and a star beyond the outer edges takes the nearest bin's θ (``nearest`` records it). The table is
read from one or more of the fit's stage directories, the later replacing the earlier bin by bin (a rerun of some
bins, ``dr4-noise-v5-star-v3-r1``). θ was fitted around one drift curve (the stage's ``instrument`` option, from the
run's ``run.json``, or the fit file's own ``instrument``): a star's likelihood must subtract the same curve, and
``check_drift`` refuses another. A run's ``run.json`` is written where it is planned, not on the cluster's storage, so a
task there may find neither: the caller then declares the drift (``declared_drift``), which its study checked against
the run's ``run.json`` when it planned (``run_drift``).

A directory may name one arm of the v5 fit (``DIR:ARM``, its ``star_fit_<b>_<ARM>.json``; without one, the plain
``star_fit_<b>.json``). The colour arm's θ carries the weeks term's slope with colour, γ; a star of colour c then takes

    κ_W(c) = κ_W γ^{c − c₀},      c₀ = ``noise_star_fit.COLOUR_REF``,

folded into its θ (``for_star`` needs c, and the stage's kernel sees a plain κ_W). θ with a term the stage's kernel
does not have (v4's K_sat, v5's visit, day and ψ terms) is refused.

Symbols
-------
==============  ==========  ===============================================================
symbol          code        meaning
==============  ==========  ===============================================================
G               ``G``       the star's mean G magnitude
G_b             ``edges``   the bins' edges
θ_b             ``theta``   bin b's fitted θ (v5's names, ``noise_parts.NAMES_V5``, with ν)
c               ``colour``  the star's BP − RP
γ               ``slope_w`` the weeks term's change per magnitude of BP − RP (the colour arm)
==============  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B3, "The instrument level" (the one noise model).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .noise_star_fit import COLOUR_REF, V5_TERMS

UNSUPPORTED = ("kappa_s", "ell_s", *(k for k in V5_TERMS if k != "slope_w"))   # terms the stage's kernel lacks


@dataclass(frozen=True)
class NoiseTable:
    """θ by G bin, from the per-star fit (module docstring)."""

    lo: tuple
    hi: tuple
    theta: tuple
    source: tuple            # each bin's file
    drift: str               # the drift curve θ was fitted around ("" if no run.json says)

    @classmethod
    def from_runs(cls, dirs, declared_drift: str = "") -> NoiseTable:
        """The bins of ``dirs`` (stage directories of ``star_fit_*.json``; a str is split at commas), later
        directories replacing earlier ones bin by bin; ``DIR:ARM`` reads that arm's files. Refuses overlapping bins of
        different ranges, runs fitted around different drifts, and θ with a term the stage's kernel lacks. A run that
        records no drift (no ``run.json``, no ``instrument`` in its files) takes ``declared_drift``."""
        if isinstance(dirs, (str, Path)):
            dirs = [d for d in str(dirs).split(",") if d.strip()]
        bins, drifts = {}, set()
        for entry in map(str, dirs):
            d, _, arm = entry.partition(":")
            d = Path(d)
            pattern = f"star_fit_[0-9][0-9][0-9][0-9]_{arm}.json" if arm else "star_fit_[0-9][0-9][0-9][0-9].json"
            files = sorted(d.glob(pattern))
            if not files:
                raise FileNotFoundError(f"{d}: no {pattern}")
            recorded = set()
            for p in files:
                f = json.loads(p.read_text())
                recorded.add(str(f.get("instrument", "")))
                theta = dict(f["fit"]["theta"])
                extra = [k for k in UNSUPPORTED if theta.get(k, 0.0) > 0]
                if extra:
                    raise ValueError(f"{p}: θ has {extra}, which the stage's kernel does not model")
                bins[int(f["bin"])] = (tuple(float(v) for v in f["g_range"]), theta, str(p))
            recorded.discard("")
            run = _run_drift(d)
            if len(recorded) > 1 or (run and recorded and run not in recorded):
                raise ValueError(f"{d}: its files and run.json name different drifts: {sorted(recorded | {run})}")
            drifts.add(run or (recorded.pop() if recorded else declared_drift))
        drifts.discard("")
        if len(drifts) > 1:
            raise ValueError(f"the runs were fitted around different drifts: {sorted(drifts)}")
        order = sorted(bins, key=lambda b: bins[b][0][0])
        lo = np.array([bins[b][0][0] for b in order])
        hi = np.array([bins[b][0][1] for b in order])
        if np.any(lo[1:] < hi[:-1]):
            raise ValueError(f"overlapping G bins: {list(zip(lo, hi, strict=True))}")
        return cls(tuple(lo), tuple(hi), tuple(bins[b][1] for b in order), tuple(bins[b][2] for b in order),
                   drifts.pop() if drifts else "")

    def bin_of(self, G: float) -> tuple[int, bool]:
        """The index of G's bin, and whether G lies outside every bin (then the nearest)."""
        lo, hi = np.asarray(self.lo), np.asarray(self.hi)
        inside = np.flatnonzero((G >= lo) & (G < hi))
        if inside.size:
            return int(inside[0]), False
        return int(np.argmin(np.minimum(np.abs(G - lo), np.abs(G - hi)))), True

    def for_star(self, G: float, colour: float | None = None) -> dict:
        """θ of the bin holding G (the nearest beyond the bins); with the colour arm's γ, κ_W at the star's BP − RP
        ``colour`` (module docstring), which it then needs."""
        theta = dict(self.theta[self.bin_of(float(G))[0]])
        gamma = theta.pop("slope_w", 0.0)
        if gamma > 0:
            if colour is None or not np.isfinite(colour):
                raise ValueError("this table's θ changes with colour: for_star needs the star's BP − RP")
            theta["kappa_w"] = theta["kappa_w"] * gamma ** (float(colour) - COLOUR_REF)
        return theta

    def check_drift(self, drift: str):
        """Refuse a drift other than the one θ was fitted around (compared as paths' trailing parts)."""
        if not self.drift:
            raise ValueError("the noise table does not say which drift it was fitted around (no run.json)")
        a, b = Path(self.drift).parts, Path(drift).parts
        n = min(len(a), len(b))
        if n == 0 or a[-n:] != b[-n:]:
            raise ValueError(f"the noise table was fitted around {self.drift}, not {drift}")


def run_drift(stage_dir) -> str:
    """The drift a per-star fit's stage directory was fitted around, from its run's ``run.json`` (for a study to check
    when it plans, where the file is); refuses a directory without one."""
    d = Path(str(stage_dir).partition(":")[0])
    drift = _run_drift(d)
    if not drift:
        raise FileNotFoundError(f"{d.parent / 'run.json'}: missing, or no stage {d.name!r} with an instrument")
    return drift


def _run_drift(stage_dir: Path) -> str:
    """The ``instrument`` option of the stage in its run's ``run.json`` ("" without one)."""
    run = stage_dir.parent / "run.json"
    if not run.exists():
        return ""
    for st in json.loads(run.read_text()).get("stages", []):
        if st.get("name") == stage_dir.name:
            return str(st.get("config", {}).get("instrument", ""))
    return ""
