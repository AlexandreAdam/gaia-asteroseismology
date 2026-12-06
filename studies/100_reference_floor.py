"""
Study 100: the reference's floor. Which reference can resolve a method's bias at the science's budget (lab notebook
A54, "Is nested sampling the right reference?", "The reference's floor")?

The gold sample scores every method against nested-sampling references, two blackjax runs a star (1 000 live points).
Their own noise sets the scale below which no bias can be seen: scored against each other, the two runs give a floor of
311 (bound 910) in bp01's units, while the science's budget is 9 (c) to 13 (b): the floor must come down about 35 times
(100 on the bound). The floor is linear in each star's reference error, which is 0.06 nat a star at the population's
centre and the same in the term's shape across the 27 densities (a constant per star would not matter; it does not
help here). So the target is a reference good to about 0.001--0.002 nat a star in the shape of its term.

Nested sampling cannot get there: its error falls as one over the square root of its cost, so 35--100 times the
precision is 1 000--10 000 times the cost; dynesty is the same class of method (its error set by the live points),
no more precise for the same cost, and slower here (our likelihood is built for batches; one point at a time it takes
about a second on a CPU). Only a deterministic quadrature that converges can, and the adaptive grid is one: its
5 000- and 20 000-cell versions already agree to 0.05 nat a star, below the references' 0.07 (A54). This study measures
how far it converges, in each of the approximations it makes, and checks it against more nested sampling, on study 91's
15 stars (the first of each gold cell, no LSP), whose 20 000-cell grids and two-run references exist:

  grid-80000   15 tasks (``grid-refine``, the adaptive grid capped at 80 000 cells, then the one model's LSP branch, as
               study 91's grid-20000): the cap. One A100 80 GB, 1 CPU, 32 GB, 8 hours (study 91's 20 000 took about
               23 A100-minutes a star; four times the cells, about 1.5 hours).
  grid-qs      15 tasks: 20 000 cells with the quadrature in log Q and s refined, 17 × 13 nodes instead of 9 × 7: the
               integration within each cell. Same resources (3.5 times the work per cell, about 1.3 hours).
  grid-refits  15 tasks: 20 000 cells with two outlier refits instead of one: the outliers' EM. 4 hours (about 0.5).
  ns-more      15 tasks (``gold-reference``, the references' settings, ``--runs 4 --first-run 2``): four more independent
               nested-sampling runs a star, six with the references' two: how the nested-sampling floor falls with
               runs, and a six-run reference to check the grid against. 12 hours (about 1.2 A100-hours a run, the
               runs stepped together; each saved as it ends, so a time limit loses at most the run in progress).

Expected about 120 A100-hours (15 × (1.5 + 1.3 + 0.5 + 4.8)); worst case 480 (the limits); at most 16 at once, about
12 hours of wall time, the nested sampling the longest. On ceph: 60 star files, about 1 GB (the grids' cells, the runs'
dead points).

**The reading, fixed before the data** (``--read``; figure bu01, numbers ``rfl``). Each pair of references scored
against each other as the references' floor is (study 88's ``route_bias``, no error terms: the measured worst
exponent's bias, in bp01's units):
  * the grid's convergence, each refinement against study 91's 20 000-cell grid: the cap (80 000), the quadrature
    (17 × 13), the refits (2); and 20 000 against 5 000 (study 91), so that the cap's curve has three points;
  * nested sampling's floor with k runs a side, the mean of k runs against the mean of k others (k = 1, 2, 3), against
    the 1/√k it should follow;
  * the grid against the six-run nested sampling: their agreement, limited by the nested sampling's floor at k = 6.
What it decides: if each of the grid's refinements moves its terms by less than the science's budget (its floor
against the previous step below about 10), the refined grid is the reference, run then on all 130 gold stars (about
200 A100-hours at 80 000 cells); if the grid agrees with six-run nested sampling within the latter's floor, no shared
bias shows. If a refinement still moves the terms by more, the next step of that refinement, or the gold sample cannot
certify a method at the science's level and the rehearsal (a simulated law with a known truth, A49) is the only judge.

Usage (Alexandre submits; plan on the machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/100_reference_floor.py --machine rusty
    gaia-seismo-jobs submit reference-floor-v0 --context --resources
    python studies/100_reference_floor.py --read          # after the fetch
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

NAME = "reference-floor-v0"
V2_COUNTS = (8,) * 10 + (10,) * 5
SUBSET = tuple(sum(V2_COUNTS[:k]) for k in range(15))                          # study 91's: the first star of each cell
SELECTION = {"prior": "t1-v1", "strata": "0,0.1,0.3,1,3,1e9", "stratum_counts": ",".join(str(c) for c in V2_COUNTS),
             "epoch_strata": "0,55,95,1e9", "n_draw": 6000, "seed": 55}
GRID = {**SELECTION, "arms": "grid", "grid_minutes": 0.0, "no_reference": True, "lsp_branch": True}
GRIDS = {"grid-80000": ({"max_cells": 80_000}, 8), "grid-qs": ({"max_cells": 20_000, "n_q": 17, "n_s": 13}, 8),
         "grid-refits": ({"max_cells": 20_000, "refits": 2}, 4)}
NS = {**SELECTION, "runs": 4, "first_run": 2, "n_live": 1000, "alpha": 0.1, "delete": 0.5, "inner_steps": 20}
SCIENCE = 9.0                     # the science's budget in bp01's units (c₁, c₂; b₁, b₂ have 13: A54)


def gpu(hours: int) -> dict:
    return {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
            "time": f"{hours:02d}:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}


def run():
    from gaia_asteroseismology.tasks import Run, Stage
    stars = ",".join(map(str, SUBSET))
    stages = [Stage(name, "grid-refine", {**GRID, "stars": stars, **opts}, count=len(SUBSET), resources=gpu(h))
              for name, (opts, h) in GRIDS.items()]
    stages.append(Stage("ns-more", "gold-reference", {**NS, "indices": stars}, count=len(SUBSET), resources=gpu(12)))
    return Run(NAME, tuple(stages), description="Study 100: the grid refined in its cap, its quadrature and its "
                                                "refits, and four more nested-sampling runs, on study 91's 15 stars")


def _terms_of_grid(folder: Path) -> dict:
    """{star index: the LSP branch's terms} from a ``grid-refine`` stage (study 88's ``load_arm``, arm "lsp")."""
    import importlib
    s88 = importlib.import_module("88_gold_v3_scoring")
    return {key[1]: a["terms"] for key, a in s88.load_arm(folder, "lsp").items() if np.all(np.isfinite(a["terms"]))}


def _runs_of_ns(runs: Path) -> dict:
    """{star index: (k, 27) the terms of every nested-sampling run}: the references' two and ``ns-more``'s."""
    out = {}
    for p in ("gold-v2/reference", "gold-v3-no-lsp/reference"):
        for f in sorted((runs / p).glob("star_[0-9][0-9][0-9].npz")):
            with np.load(f) as z:
                meta = json.loads(str(z["meta"]))
                if meta.get("lsp", False) is True or int(meta["index"]) not in SUBSET:
                    continue
                out[int(meta["index"])] = [np.asarray(t, float) for t in z["terms_runs"]]
    for f in sorted((runs / NAME / "ns-more").glob("star_[0-9][0-9][0-9].npz")):
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            out.setdefault(int(meta["index"]), []).extend(np.asarray(t, float) for t in z["terms_runs"])
    return {i: np.array(v) for i, v in out.items()}


def floor(a: dict, b: dict, runs: Path | None = None) -> dict:
    """Two references scored against each other, as study 88's references' floor: the measured worst exponent's bias
    and its bound (no error terms), on the stars both have."""
    import importlib

    import study_support as support
    s88 = importlib.import_module("88_gold_v3_scoring")
    runs = runs or support.DATA / "runs"
    refs = s88.load_references(runs)
    raw = s88.real_scores(runs, refs)
    f_bar = np.load(support.DATA / "population_budget" / "stars.npz")["F"].mean(axis=0)
    stars = [{"key": (False, i), "delta": a[i] - b[i], "se": np.zeros(a[i].size), "se_gold": np.zeros(a[i].size),
              "cell": refs[(False, i)]["cell"]} for i in sorted(set(a) & set(b)) if (False, i) in refs]
    if len(stars) < 5:
        return {"measured": np.nan, "bound": np.nan, "n": len(stars)}
    return s88.route_bias(stars, raw, s88.cell_weights(), f_bar, False)


def _mean_runs(t: np.ndarray) -> np.ndarray:
    return np.logaddexp.reduce(t, axis=0) - np.log(len(t))


def read(write: bool = True) -> dict:
    """bu01 and numbers ``rfl`` (module docstring)."""
    import matplotlib.pyplot as plt
    import study_support as support
    runs = support.DATA / "runs"
    grids = {"5000": _terms_of_grid(runs / "route-curves-v0" / "grid-5000"),
             "20000": _terms_of_grid(runs / "route-curves-v0" / "grid-20000")}
    for name in GRIDS:
        if (runs / NAME / name).exists():
            grids[name] = _terms_of_grid(runs / NAME / name)
    out, nums = {}, {}
    pairs = {"CapFive": ("5000", "20000"), "CapEighty": ("20000", "grid-80000"), "Quadrature": ("20000", "grid-qs"),
             "Refits": ("20000", "grid-refits")}
    for tag, (a, b) in pairs.items():
        if a in grids and b in grids:
            f = floor(grids[a], grids[b], runs)
            out[tag] = f
            nums.update({f"rfl{tag}Measured": f"{f['measured']:.0f}", f"rfl{tag}Bound": f"{f['bound']:.0f}",
                         f"rfl{tag}Stars": str(f["n"])})
    ns = _runs_of_ns(runs)
    words = {1: "One", 2: "Two", 3: "Three"}
    for k in (1, 2, 3):
        have = {i: t for i, t in ns.items() if len(t) >= 2 * k}
        if len(have) >= 5:
            f = floor({i: _mean_runs(t[:k]) for i, t in have.items()}, {i: _mean_runs(t[k:2 * k]) for i, t in have.items()},
                      runs)
            out[f"ns{k}"] = f
            nums.update({f"rflNs{words[k]}Measured": f"{f['measured']:.0f}", f"rflNs{words[k]}Bound": f"{f['bound']:.0f}"})
    best = next((g for g in ("grid-80000", "20000") if g in grids), None)
    six = {i: _mean_runs(t) for i, t in ns.items() if len(t) >= 6}
    if best and len(six) >= 5:
        f = floor(grids[best], six, runs)
        out["grid_vs_ns"] = f
        nums.update({"rflGridNsMeasured": f"{f['measured']:.0f}", "rflGridNsBound": f"{f['bound']:.0f}"})
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 12}
    with plt.rc_context(big):
        fig, ax = plt.subplots(figsize=(10, 5.5))
        labels, values, colours = [], [], []
        for tag, lab, c in (("CapFive", "grid: 5 000 vs 20 000 cells", "k"), ("CapEighty", "grid: 20 000 vs 80 000", "k"),
                            ("Quadrature", "grid: quadrature 9×7 vs 17×13", "tab:blue"),
                            ("Refits", "grid: 1 vs 2 outlier refits", "tab:purple"),
                            ("ns1", "nested sampling: 1 run vs 1", "tab:orange"),
                            ("ns2", "nested sampling: 2 runs vs 2", "tab:orange"),
                            ("ns3", "nested sampling: 3 runs vs 3", "tab:orange"),
                            ("grid_vs_ns", "grid vs 6-run nested sampling", "tab:green")):
            if tag in out and np.isfinite(out[tag]["measured"]):
                labels.append(lab)
                values.append(max(out[tag]["measured"], 0.1))
                colours.append(c)
        y = np.arange(len(values))
        ax.barh(y, values, color=colours)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.axvline(SCIENCE, color="tab:green", ls="--", lw=1.5)
        ax.text(SCIENCE * 1.1, len(values) - 0.5, "science's budget", color="tab:green", fontsize=12)
        ax.set(xscale="log", xlabel="floor: one reference against the other [bp01's units]",
               title="how low can a reference go?")
        fig.tight_layout()
        if write:
            fig.savefig(support.FIGURES / "bu01_reference_floor.pdf", bbox_inches="tight")
        plt.close(fig)
    if write:
        support.replace_numbers("rfl", nums)
    return {"floors": out, "numbers": nums}


if __name__ == "__main__" and "--read" in sys.argv[1:]:
    print(read()["numbers"])
