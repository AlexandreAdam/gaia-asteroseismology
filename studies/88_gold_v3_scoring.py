"""
Study 88: every per-star route scored against the gold-v3 references, by cell (design
T1_production_rehearsal_and_dr4_first_look.md §1c, §2b; lab notebook A54, "v3").

The references: gold-v2's finished stars (``gold-v2/reference``) and study 85's (``gold-v3-no-lsp/reference``), both
without an LSP and in gold-v2's selection (15 cells: G epochs < 55, 55–94, ≥ 95 × S/N < 0.1, 0.1–0.3, 0.3–1, 1–3, ≥ 3,
e-major), and gold-v3 (b)'s stars with an LSP (``gold-v3-lsp/reference``, ``gold-reference --lsp``: the same cells, each
star physical or adversarial, its ``lsp_role`` in its meta). An arm is a run's stage of star files (``production-is``'s,
``grid-refine``'s), each with ``<arm>/terms`` and ``<arm>/se`` on the reference's 27 population densities.

Per star and arm, the deltas d_Λ = log Î_arm(Λ) − log I_ref(Λ), centred over Λ (a per-star constant cancels in the
population fit: the LSP's Occam factor, the evidence's noise), and in units of the combined error (the arm's se, the
reference's runs' spread / √runs):

  spread   the centred deltas' rms [nat]: the arm's error on the shape of the star's term, what biases the population;
  pull_sd  the pulls' standard deviation: 1 for honest errors;
  fail     the largest |pull| above ``FAIL_PULL`` (4): a star the arm gets wrong.

By cell (and by LSP role): the median spread, the median pull_sd, the share of failures, the median k̂ and seconds. The
cells weighted by T1's mix (study 71's corrected S/N shares × the pool's split of each S/N stratum over the epoch strata,
as study 70's v2 analysis) give each arm's T1-weighted failure share and spread: with the arms' costs, what sets the
routing thresholds (§2b).

    python studies/88_gold_v3_scoring.py --score RUN/STAGE[:ARM] ...     # e.g. production-is-v0/production:is4096
    python studies/88_gold_v3_scoring.py --draft                         # bp01, bp02 on fake routes

**The figures: the v0 method arms', redrawn** (study 59's bb01 and bb05, A51; design §1c). Each route and knob is
scored as studies 55, 59 and 70 score an arm (study 70's ``score``): each star's centred deltas propagated to the four
exponents through the population budget at 10⁶ stars (``validation.method_error``, ``population_budget``), the worst
exponent's random part and the upper bound on its systematic bias, in units of the budget's tolerance (0.1 σ_b within
budget); a random arm's deltas corrected by +½ se². Its cost: the A100-seconds a star (mean), and the A100-hours for 10⁶
stars.

  bp01  the Pareto plot (as bb01): the worst exponent's random part and systematic bound against the A100-hours for 10⁶
        stars, T1-weighted over the cells; every route a curve along its knob (``CURVES``: NPE-IS, unguided, and S1,
        Tweedie-guided (A53), along K, the final head's curve (earlier checkpoints are in bp06): guiding against not, and
        the head along its training; the grid along its cell cap; production nested sampling along n_live; the
        unguided flow, T and the control as points), the reference's own cost a vertical line (its runs' measured
        A100-seconds, ``reference_cost``: T1-weighted here, per cell in bp02). One figure per kind of star (no LSP; LSP,
        physical).
  bp02  by cell (as bb05): each cell's contribution to the systematic bound (filled) and to the random part (hollow),
        rows the epoch strata, columns the S/N strata (each cell's share of T1 in the panel), against the A100-seconds a
        star, the knob growing with the marker.

``--draft`` draws both on fake routes (``fake_scores``: errors falling with each knob, larger in the rich and bright
cells), so the figures can be judged before the runs (``*_draft.pdf``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

REFERENCES = (("gold-v2", "reference", False), ("gold-v3-no-lsp", "reference", False),
              ("gold-v3-lsp", "reference", True))
SNR_EDGES, EPOCH_EDGES = (0, 0.1, 0.3, 1, 3, 1e9), (0, 55, 95, 1e9)
V2_COUNTS = (8,) * 10 + (10,) * 5
FAIL_PULL = 4.0
SCIENCE_BIAS = {"b1": 0.01, "c1": 0.1, "b2": 0.01, "c2": 0.1}   # proposed: a tenth of the departures the paper looks for
T1_STARS = 1.6e5                     # T1's stars after all cuts (DR3's count, study 37): the scale's conversion


def cell_of(index: int, counts=V2_COUNTS) -> int:
    from gaia_asteroseismology.tasks.grid_refinement import stratum_slot
    return stratum_slot(index, tuple(counts))[0]


def load_references(runs: Path, counts_lsp=None) -> dict:
    """{(lsp, star index): {"terms", "se", "cell", "role", "snr", "seconds"}} from every reference folder present; a star
    without a finished reference (``star_<i>.npz``) is absent. ``seconds``: the reference's cost, its runs' A100-seconds
    summed (each run's own, kept when a run is copied from an earlier study). ``counts_lsp``: gold-v3 (b)'s cell counts
    (its selection)."""
    out = {}
    for run, stage, lsp in REFERENCES:
        folder = runs / run / stage
        if not folder.exists():
            continue
        for f in sorted(folder.glob("star_[0-9][0-9][0-9].npz")):
            with np.load(f) as z:
                meta = json.loads(str(z["meta"]))
                terms, runs_ = np.asarray(z["terms"], float), np.asarray(z["terms_runs"], float)
            i = int(meta["index"])
            se = np.std(runs_, axis=0, ddof=1) / np.sqrt(len(runs_)) if len(runs_) > 1 else np.zeros_like(terms)
            cell = cell_of(i, counts_lsp if lsp and counts_lsp is not None else V2_COUNTS)
            seconds = sum(float(r.get("seconds", np.nan)) for r in meta.get("runs", []) if isinstance(r, dict))
            out[(lsp, i)] = {"terms": terms, "se": se, "cell": cell, "snr": float(meta["snr"]),
                             "role": meta.get("lsp_role", "none" if not lsp else "physical"),
                             "seconds": seconds if meta.get("runs") else np.nan}
    return out


def reference_cost(refs: dict, weights, lsp: bool = False) -> dict:
    """The reference's cost (nested sampling, all its runs), as a route's: the mean A100-seconds a star per cell, and
    their T1-weighted mean over the cells that have references (the weights renormalized over them)."""
    cells = {}
    for (is_lsp, _), r in refs.items():
        if is_lsp == lsp and np.isfinite(r.get("seconds", np.nan)):
            cells.setdefault(r["cell"], []).append(r["seconds"])
    per = {c: {"seconds": float(np.mean(v)), "median": float(np.median(v)), "stars": len(v)}
           for c, v in sorted(cells.items())}
    w = np.array([weights[c] for c in per])
    mean = float(np.sum(w * [per[c]["seconds"] for c in per]) / w.sum()) if per else np.nan
    return {"seconds": mean, "cells": per}


def load_arm(folder: Path, arm: str) -> dict:
    """{(lsp, star index): {"terms", "se", "k_hat", "seconds"}} from a stage's star files, whatever task wrote them
    (``lsp`` from each star's meta: the selection it was run on):

    * ``production-is``'s: ``<arm>/terms``, ``<arm>/se``, the arm's row in ``meta["arms"]``;
    * ``grid-refine``'s: the star in ``meta["star"]``, the arm's row at the meta's top level; no se for a grid's terms;
      the ``lsp`` arm (the one model's branch) costs the first grid's seconds as well as its own;
    * ``gold-reference``'s (``arm`` "ns": production nested sampling): ``terms``, its error the run's ``run0/terms_sd``,
      its cost the run's seconds."""
    out = {}
    for f in sorted(folder.glob("star_[0-9][0-9][0-9].npz")):
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            star = int(meta.get("star", meta["index"]))
            if arm == "ns":
                if "terms" not in z.files:
                    continue
                terms, se = np.asarray(z["terms"], float), np.asarray(z["run0/terms_sd"], float)
                row = {"k_hat": np.nan, "seconds": float(meta.get("seconds", np.nan))}
            else:
                if f"{arm}/terms" not in z.files:
                    continue
                terms = np.asarray(z[f"{arm}/terms"], float)
                se = np.asarray(z[f"{arm}/se"], float) if f"{arm}/se" in z.files else np.zeros_like(terms)
                rows = meta.get("arms", meta)
                row = dict(rows.get(arm, {}))
                if arm == "lsp" and "grid" in rows:                      # the branch starts from the grid's cells
                    row["seconds"] = float(row.get("seconds", 0.0)) + float(rows["grid"].get("seconds", 0.0))
        lsp = meta.get("lsp", False)                                    # grid-refine's "lsp" is its branch's row
        out[(lsp is True, star)] = {"terms": terms, "se": se,
                                                     "k_hat": float(row.get("k_hat", np.nan)),
                                                     "seconds": float(row.get("seconds", np.nan))}
    return out


def score_star(arm: dict, ref: dict) -> dict:
    """The star's centred deltas, their rms, the pulls' sd and largest |pull| (module docstring)."""
    d = arm["terms"] - ref["terms"]
    d = d - d.mean()
    pull = d / np.sqrt(arm["se"] ** 2 + ref["se"] ** 2 + 1e-12)
    return {"spread": float(np.sqrt(np.mean(d**2))), "pull_sd": float(np.std(pull)),
            "pull_max": float(np.max(np.abs(pull))), "fail": bool(np.max(np.abs(pull)) > FAIL_PULL)}


def cell_weights(shares=None, n_draw: int = 6000, seed: int = 55) -> np.ndarray:
    """T1's weight of each of the 15 cells: the S/N shares (study 71's corrected ``shares``, else the pool's) times each
    S/N stratum's split over the epoch strata in the pool (study 70's v2 analysis)."""
    from gaia_asteroseismology.tasks.grid_refinement import selection_pool
    _, _, snr, ok, g = selection_pool(n_draw, seed, prior="t1-v1")
    count = np.array([[np.sum(ok & (g >= EPOCH_EDGES[e]) & (g < EPOCH_EDGES[e + 1]) & (snr >= SNR_EDGES[k])
                              & (snr < SNR_EDGES[k + 1])) for k in range(5)] for e in range(3)], float)
    if shares is None:
        import study_support as support
        f = support.DATA / "snr_mix" / "shares.json"
        shares = json.loads(f.read_text())["shares"] if f.exists() else count.sum(axis=0) / count.sum()
    w = count / np.maximum(count.sum(axis=0, keepdims=True), 1) * np.asarray(shares, float)[None, :]
    return (w / w.sum()).ravel()


def score(arm: dict, refs: dict, weights=None) -> dict:
    """An arm against the references: per star, per (LSP, role, cell), and T1-weighted over the cells (each kind of star
    apart: no LSP, physical LSP, adversarial LSP)."""
    stars = []
    for key, a in arm.items():
        if key not in refs:
            continue
        r = refs[key]
        stars.append({"lsp": key[0], "star": key[1], "cell": r["cell"], "role": r["role"], "snr": r["snr"],
                      "k_hat": a["k_hat"], "seconds": a["seconds"], **score_star(a, r)})
    cells = {}
    for s in stars:
        cells.setdefault((s["role"], s["cell"]), []).append(s)
    table = [{"role": role, "cell": c, "n": len(v), "spread": float(np.median([s["spread"] for s in v])),
              "pull_sd": float(np.median([s["pull_sd"] for s in v])), "fail": float(np.mean([s["fail"] for s in v])),
              "k_hat": float(np.nanmedian([s["k_hat"] for s in v])), "seconds": float(np.nanmedian([s["seconds"] for s in v]))}
             for (role, c), v in sorted(cells.items())]
    weighted = {}
    if weights is not None:
        for role in sorted({t["role"] for t in table}):
            rows = [t for t in table if t["role"] == role]
            w = np.array([weights[t["cell"]] for t in rows])
            if w.sum() > 0:
                w = w / w.sum()
                weighted[role] = {k: float(np.sum(w * np.array([t[k] for t in rows])))
                                  for k in ("spread", "fail", "seconds")} | {"cells": len(rows)}
    return {"stars": stars, "cells": table, "weighted": weighted}


# ---- the budget's units: the v0 arms' figures -----------------------------------------------------------------------
# the curves (route, colour, [(knob label, run/stage, arm)]): run names as planned in design §1c (to fill as they run)
CHECKPOINTS = (500_000, 1_000_000, 2_000_000, 3_000_000, 4_000_000)
CURVES = (                                       # studies 90 (checkpoints), 91 (grid, NS); guiding against not
    *((f"NPE-IS, {c / 1e6:g}M steps", "tab:purple", [(f"{k}", f"checkpoint-curve-v1/arms-{c}", f"is{k}")
                                                    for k in (4096, 16384)]) for c in CHECKPOINTS),
    *((f"S1, {c / 1e6:g}M steps", "tab:blue", [(f"{k}", f"checkpoint-curve-v1/arms-{c}", f"tmpd{k}")
                                              for k in (4096, 16384)]) for c in CHECKPOINTS),
    ("hybrid", "tab:green", [(f"{c} cells", "gold-hybrid-v0/arms", f"hybrid{c}") for c in (300, 3000)]),   # study 96
    ("grid", "k", [(f"{n} cells", f"route-curves-v0/grid-{n}", "lsp") for n in (1000, 2000, 5000, 20000)]),
    ("nested sampling", "tab:orange", [(f"{n} live", f"route-curves-v0/ns-{n}", "ns") for n in (100, 250, 500)]),
    # study 99: production's flows at 128 steps, their mixture, and the population-conditioned network's flow
    ("guided, 128 steps", "navy", [(f"{k}", "gold-flows-v0/production", f"tmpd{k}") for k in (4096, 16384)]),
    ("exact density, 128 steps", "tab:cyan", [(f"{k}", "gold-flows-v0/production", f"flow{k}") for k in (4096, 16384)]),
    ("mixture, 128 steps", "tab:pink", [(f"{k}", "gold-flows-v0/production", f"mix{k}") for k in (4096, 16384)]),
    ("learnt guidance", "tab:olive", [(f"{k}", "gold-flows-v0/pop-seven-d", f"flow{k}") for k in (4096, 16384)]),
    ("7-D variant, exact density", "tab:brown", [(f"{k}", "gold-flows-v0/seven-d", f"flow{k}") for k in (4096, 16384)]),
    # study 99 v1: study 95's 2-D variant (the flow in (x, u), the kernels in the rest) and its learnt guidance
    ("2-D variant, exact density", "crimson", [(f"{k}", "gold-flows-v1/two-d", f"flow{k}") for k in (4096, 16384)]),
    ("2-D variant, mixture", "crimson", [(f"{k}", "gold-flows-v1/two-d", f"mix{k}") for k in (4096, 16384)]),
    ("2-D learnt guidance", "darkolivegreen", [(f"{k}", "gold-flows-v1/pop-two-d", f"flow{k}") for k in (4096, 16384)]),
)
FLOW, TEMPER = "NPE's own density, unguided", "T (tempering from S1)"
POINTS = ((FLOW, "tab:cyan", "production-arms-v0/production", "flow16384"),
          (TEMPER, "tab:red", "production-arms-v0/production", "temper1024"),
          ("control (no LSP head)", "tab:gray", "production-arms-v0/control", "is4096"))


LABEL_SIDE = {"NPE-IS": "above", "S1": "below", "hybrid": "above", "grid": "below",
              "nested sampling": "above", "guided, 128 steps": "below", "exact density, 128 steps": "above",
              "mixture, 128 steps": "above", "learnt guidance": "below", "7-D variant, exact density": "above"}                                                           # one side per method
DISPLAY = {"NPE-IS": "Network draws as kernels + IS (by draws)", "S1": "Network guided to the population + IS (by draws)",
           "hybrid": "Network-placed grid + kernels + IS (by cells)",
           "grid": "Adaptive grid (by cells)", "nested sampling": "Nested sampling, one run (by live points)",
           FLOW: "Network draws with their exact density + IS", TEMPER: "Tempered SMC from the guided draws",
           "control (no LSP head)": "Control: network without the LSP, kernels + IS",
           "guided, 128 steps": "Guided + IS, 128 steps (study 99)", "exact density, 128 steps":
           "Exact density + IS, 128 steps (study 99)", "mixture, 128 steps": "Their mixture + IS (study 99)",
           "learnt guidance": "Network conditioned on the population + IS (study 99)",
           "7-D variant, exact density": "Study 95's 7-D network, exact density + IS (study 99)"}


def _s70():
    import importlib.util
    spec = importlib.util.spec_from_file_location("s70", Path(__file__).with_name("70_gold_sample.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def budget_score(deltas, se_arm, se_gold, cells, props, offsets, f_bar, shares, random: bool) -> dict:
    """Study 70's ``score`` on these stars, the cells as its strata (``shares``: each cell's weight): the worst
    exponent's random part and systematic bound at 10⁶ stars, in units of the budget's tolerance."""
    cells = np.asarray(cells, int)
    present = sorted(set(cells.tolist()))
    remap = np.array([present.index(c) for c in cells])
    w = np.array([shares[c] for c in present], float)
    r = _s70().score(deltas, se_arm, se_gold, offsets, remap, props, w, f_bar, random)
    return {"random": r["worst_random"], "bound": r["worst_bound"], "pull_sd": r["pull_sd"]}


def route_points(stars: list, props_of, offsets, f_bar, weights, random: bool) -> dict:
    """One route at one knob: ``stars`` a list of {"key", "delta", "se", "se_gold", "cell", "seconds"}; the T1-weighted
    score and cost, and each cell's contribution to it, as study 59's bb05 (the random part scaled by √w_c, the
    systematic bound by w_c, w_c the cell's share of T1)."""
    deltas = [s["delta"] + (0.5 * s["se"] ** 2 if random else 0.0) for s in stars]
    se, se_g = [s["se"] for s in stars], [s["se_gold"] for s in stars]
    cells = [s["cell"] for s in stars]
    props = [props_of(s["key"]) for s in stars]
    seconds = float(np.mean([s["seconds"] for s in stars]))
    out = {"all": {**budget_score(deltas, se, se_g, cells, props, offsets, f_bar, weights, random),
                   "seconds": seconds, "hours_1e6": seconds * 1e6 / 3600}, "cells": {}}
    if max(cells.count(c) for c in set(cells)) < 2:          # one star a cell (study 91): the random part pooled
        pooled = budget_score(deltas, se, se_g, [0] * len(cells), props, offsets, f_bar, [1.0], random)
        out["all"]["random"], out["all"]["pooled"] = pooled["random"], True
    for c in sorted(set(cells)):
        sel = [i for i, v in enumerate(cells) if v == c]      # a one-star cell: its bound 3|m| (stratum_mean), no random
        pick = lambda xs, sel=sel: [xs[i] for i in sel]                                   # noqa: E731
        own = budget_score(pick(deltas), pick(se), pick(se_g), [0] * len(sel), pick(props), offsets, f_bar, [1.0],
                           random)
        w = weights[c] / sum(weights[k] for k in set(cells))           # the cell's share of these stars' T1 weight
        out["cells"][c] = {"random": own["random"] * np.sqrt(w), "bound": own["bound"] * w,   # its contribution (bb05)
                           "seconds": float(np.mean([stars[i]["seconds"] for i in sel]))}
    return out


def fake_scores(rng=None, n_per_cell: int = 4) -> dict:
    """Fake routes on fake gold stars, for the draft figures: each route's per-star error falls with its knob as a
    power of its cost, larger in the rich and bright cells; the costs at the measured orders (NPE-IS ~ 10–100 s, the grid
    ~ 10³ s, nested sampling ~ 10³–10⁴ s, the reference ~ 10⁴ s a star)."""
    from gaia_asteroseismology.tasks.grid_refinement import population_densities
    rng = rng or np.random.default_rng(88)
    offsets = np.array([[a, b] for a, b, _ in population_densities(np.ones(10), [-0.3, -0.2, -0.1, -0.05, 0, 0.05, 0.1,
                                                                               0.2, 0.3], [-0.04, 0, 0.04])])
    props = {(False, i): {"ell": float(rng.uniform(2.5, 3.7)), "tau": float(np.log10(rng.uniform(3600, 4800)))}
             for i in range(15 * n_per_cell)}
    hard = np.array([1.0 + 0.6 * (c // 5) + 0.5 * (c % 5) for c in range(15)])      # rich and bright: harder

    def stars(err, seconds, se=0.0):
        out = []
        for i in range(15 * n_per_cell):
            c = i // n_per_cell
            slope = rng.normal(0, err * hard[c], 2)                                     # a tilt over the densities
            d = offsets @ slope / 0.1 + rng.normal(0, 0.3 * err * hard[c], len(offsets))
            out.append({"key": (False, i), "delta": d, "se": np.full(len(offsets), se), "se_gold": np.full(len(offsets),
                        0.02), "cell": c, "seconds": seconds * rng.uniform(0.7, 1.3) * (1 + 0.2 * (c % 5))})
        return out
    curves = {}
    for j, ckpt in enumerate(CHECKPOINTS):
        better = 1.0 / (1 + 0.6 * j)                                                     # the head improves with training
        curves[f"NPE-IS, {ckpt / 1e6:g}M steps"] = [(f"{k}", stars(0.08 * better * (1024 / k) ** 0.3, 8 + k / 400,
                                                                    0.05 * (1024 / k) ** 0.5), True)
                                                   for k in (1024, 4096, 16384)]
        curves[f"S1, {ckpt / 1e6:g}M steps"] = [(f"{k}", stars(0.03 * better * (1024 / k) ** 0.4, 15 + k / 150,
                                                                0.04 * (1024 / k) ** 0.5), True)
                                               for k in (1024, 4096)]
    curves["grid"] = [(f"{n} cells", stars(0.05 * (1000 / n) ** 0.6, 0.15 * n), False) for n in (1000, 2000, 5000, 20000)]
    curves["nested sampling"] = [(f"{n} live", stars(0.03 * (100 / n) ** 0.5, 8 * n, 0.02), False)
                                 for n in (100, 250, 500)]
    points = {"unguided flow": (stars(0.07, 40, 0.04), True), "T": (stars(0.015, 90, 0.02), True),
              "control (no LSP head)": (stars(0.12, 20, 0.05), True)}
    reference = {"seconds": 2 * 3600.0, "cells": {c: {"seconds": 3600.0 * (1.2 + 0.25 * (c % 5) + 0.3 * (c // 5))}
                                                   for c in range(15)}}
    return {"offsets": offsets, "props": props, "curves": curves, "points": points, "reference": reference}


def scores_of(raw: dict, f_bar, weights) -> dict:
    """Every curve's and point's budget score (``route_points``) from per-star lists (``fake_scores``' layout)."""
    props_of = raw["props"].__getitem__
    curves = {name: [(label, route_points(st, props_of, raw["offsets"], f_bar, weights, rnd)) for label, st, rnd in knobs]
              for name, knobs in raw["curves"].items()}
    points = {name: route_points(st, props_of, raw["offsets"], f_bar, weights, rnd)
              for name, (st, rnd) in raw["points"].items()}
    return {"curves": curves, "points": points, "reference": raw["reference"]}


def knob_label(name: str, label: str) -> str:
    """A knob's value written short: 1k, 4k, 16k (draws, 1 024 = 1k), 2k, 20k (cells), 100 (live points); the legend
    names the knob."""
    head = label.split(" ", 1)[0]                                  # the number alone: the unit is in the legend
    if not head.isdigit():
        return head
    v = int(head)
    return f"{v // 1000}k" if v >= 1000 and v % 1000 == 0 else (f"{v / 1024:g}k" if v % 1024 == 0 else str(v))


def figures(res: dict, weights, tag: str = "", draft: bool = False):
    """bp01 (the Pareto plot) and bp02 (by cell), module docstring; ``tag`` names the kind of star (``_no_lsp``)."""
    import matplotlib.pyplot as plt
    import study_support as support
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from misspecification_figures import style
    colour = {name: c for name, c, _ in CURVES} | {name: c for name, c, *_ in POINTS}
    families = ("NPE-IS", "S1")                                    # one curve per checkpoint, paler for earlier ones
    family = lambda name: next((f for f in families if name.startswith(f + ", ")), None)    # noqa: E731
    ckpt_alpha = {f"{fam}, {c / 1e6:g}M steps": 0.25 + 0.75 * j / (len(CHECKPOINTS) - 1)
                  for fam in families for j, c in enumerate(CHECKPOINTS)}
    final = {f"{fam}, {CHECKPOINTS[-1] / 1e6:g}M steps" for fam in families}
    family_label = {f: DISPLAY[f] for f in families}
    shown = lambda name: DISPLAY.get(family(name) or name, name)                          # noqa: E731
    lo, hi = 0.05, 3e4

    def clip(y, floor=lo):
        """A value off the axis drawn at its edge, as a triangle pointing out of it (no point disappears)."""
        y = float(y)
        if not np.isfinite(y) or y <= floor * 1.15:
            return floor * 1.15, "v"
        if y >= hi / 1.15:
            return hi / 1.15, "^"
        return y, None
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    suffix = tag + ("_draft" if draft else "")
    big = {"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12}
    with style(), plt.rc_context(big):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharex=True, sharey=True)
        ref_hours = res["reference"]["seconds"] * 1e6 / 3600
        ref_text = {}
        for a, key, title in zip(axes, ("random", "bound"),
                                 ("Random part (averages down with N)", "Systematic part (does not average down)"),
                                 strict=True):
            if key == "random":                                       # its benchmark: error bars √2 wider
                a.axhspan(1e-4, 1.0, color="tab:green", alpha=0.10, lw=0)
                a.axhline(1.0, color="tab:green", ls="--", lw=1.5)
                a.text(0.03, 0.85, r"error bars at most $\sqrt{2}$ wider", transform=a.get_yaxis_transform(),
                       va="top", fontsize=12, color="tab:green")
            if key == "bound" and "floor" in res:                     # the gold sample's resolution, the science's
                a.axhline(res["floor"], color="0.45", ls=":", lw=1.8)
                a.text(0.03, res["floor"] * 1.15, "below: unresolved by the references", fontsize=12, color="0.35",
                       transform=a.get_yaxis_transform())
            if key == "bound" and "science" in res:
                a.axhspan(1e-4, res["science"], color="tab:green", alpha=0.10, lw=0)
                a.axhline(res["science"], color="tab:green", ls="--", lw=1.5)
                a.text(0.03, res["science"] * 0.85, "within the science's budget", fontsize=12, va="top",
                       color="tab:green", transform=a.get_yaxis_transform())
            if key == "bound" and "grid" in res["curves"] and "floor" in res:  # the grid against its own reference
                gx = [k[1]["all"]["hours_1e6"] for k in res["curves"]["grid"]]
                a.text(np.sqrt(min(gx) * max(gx)), res["floor"] / 3.2, "grid: within the\nreferences' own noise",
                       ha="center", va="top", fontsize=12, color="k")
            a.axvline(ref_hours, color="k", ls="--", lw=1.5)
            ref_text[a] = a.text(ref_hours, 0.04, " reference: nested sampling, 2 runs",
                                 transform=a.get_xaxis_transform(), va="bottom", ha="right", rotation=90, fontsize=12)
            if draft:
                a.text(0.5, 0.5, "FAKE DATA", transform=a.transAxes, ha="center", va="center", fontsize=40,
                       color="0.85", rotation=20, zorder=0)
            for name, knobs in res["curves"].items():
                if family(name) is not None and name not in final:      # the final head only (2026-12-01)
                    continue
                xs = [k[1]["all"]["hours_1e6"] for k in knobs]
                yc = [clip(k[1]["all"][key]) for k in knobs]
                ys = [y for y, _ in yc]
                alpha = ckpt_alpha.get(name, 1.0)
                show = family(name) is not None and alpha < 1.0
                a.plot(xs, ys, "o-" if name != "grid" else "s-", color=colour[name], alpha=alpha, ms=8, lw=2,
                       label=None if (a is not axes[0] or show) else family_label.get(family(name), shown(name)))
                for x, (y, m) in zip(xs, yc, strict=True):
                    if m:
                        a.plot(x, y, m, color=colour[name], ms=11, mec="k", alpha=alpha, zorder=4)
                if not show:
                    above = LABEL_SIDE.get(family(name) or name, "above") == "above"
                    for (label, _), x, y in zip(knobs, xs, ys, strict=True):
                        a.annotate(knob_label(name, label), (x, y), xytext=(4, 5) if above else (4, -5),
                                   textcoords="offset points", fontsize=13, color=colour[name], ha="left",
                                   va="bottom" if above else "top", rotation=45 if above else -45,
                                   rotation_mode="anchor")
            for name, p in res["points"].items():
                y, m = clip(p["all"][key])
                a.plot(p["all"]["hours_1e6"], y, m or "D", color=colour[name], ms=10, mec="k",
                       label=shown(name) if a is axes[0] else None)
            a.set_title(title, fontsize=16)
            a.set(xscale="log", yscale="log", ylim=(lo, hi), xlabel=r"A100-hours for $10^6$ stars")
            for ax in (a.xaxis, a.yaxis):
                ax.set_major_formatter(plain)
                ax.set_minor_formatter(NullFormatter())
        axes[0].set_ylabel("Error in the law's worst exponent\n" + r"[statistical errors at $10^6$ stars]")
        fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 1.26))
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bp01_route_pareto{suffix}.pdf", bbox_inches="tight")
        plt.close(fig)

        snr_names = ["S/N $<$0.1", "0.1–0.3", "0.3–1", "1–3", "S/N $>$3"]
        epoch_names = ["sparse", "typical", "rich"]
        fig, grid = plt.subplots(3, 5, figsize=(17.0, 9.5), sharex=True, sharey=True)
        for c in range(15):
            a = grid[c // 5, c % 5]
            a.axhspan(1e-4, 0.1, color="tab:green", alpha=0.12, lw=0)
            a.axhline(0.1, color="tab:green", lw=1.2)
            if c // 5 == 0:
                a.set_title(snr_names[c % 5], fontsize=14)
            a.text(0.04, 0.05, f"{100 * weights[c]:.1f}\\% of T1", transform=a.transAxes, fontsize=12)
            if draft:
                a.text(0.5, 0.5, "FAKE", transform=a.transAxes, ha="center", va="center", fontsize=22, color="0.85",
                       rotation=20, zorder=0)
            for name, knobs in res["curves"].items():
                if family(name) is not None and name not in final:            # the final head's only
                    continue
                pts = [(k[1]["cells"][c]["seconds"], k[1]["cells"][c]["bound"], k[1]["cells"][c]["random"])
                       for k in knobs if c in k[1]["cells"]]
                if not pts:
                    continue
                x = np.array([q[0] for q in pts])
                yb = np.array([clip(q[1], 0.01)[0] for q in pts])
                yr = np.array([clip(q[2], 0.01)[0] for q in pts])
                a.plot(x, yb, "-", color=colour[name], lw=1.8)
                a.scatter(x, yb, s=[20 + 25 * i for i in range(len(x))], color=colour[name], zorder=3,
                          label=shown(name) if c == 0 else None)
                a.scatter(x, yr, s=[20 + 25 * i for i in range(len(x))], facecolors="none", edgecolors=colour[name],
                          zorder=3, marker="v" if np.all(yr <= 0.0116) else "o")
            for name, p in res["points"].items():
                if c in p["cells"]:
                    y, m = clip(p["cells"][c]["bound"], 0.01)
                    a.plot(p["cells"][c]["seconds"], y, m or "D", color=colour[name], ms=7, mec="k",
                           label=shown(name) if c == 0 else None)
            ref_cell = res["reference"]["cells"].get(c, res["reference"]["cells"].get(str(c)))
            if ref_cell:                                              # the reference's own cost in this cell
                a.axvline(ref_cell["seconds"], color="k", ls="--", lw=1.2)
            a.set(xscale="log", yscale="log", ylim=(0.01, 3e4))
            for ax in (a.xaxis, a.yaxis):
                ax.set_major_formatter(plain)
                ax.set_minor_formatter(NullFormatter())
            if c % 5 == 0:
                a.set_ylabel(f"{epoch_names[c // 5]} epochs\n" + r"$|\Delta b|/\sigma_b$", fontsize=14)
            if c // 5 == 2:
                a.set_xlabel("A100-seconds a star", fontsize=13)
        fig.legend(loc="upper center", ncol=4, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 1.07))
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bp02_route_cells{suffix}.pdf", bbox_inches="tight")
        plt.close(fig)


def draft():
    """bp01, bp02 on fake routes (``fake_scores``), T1's corrected cell weights."""
    import study_support as support
    f_bar = np.load(support.DATA / "population_budget" / "stars.npz")["F"].mean(axis=0)
    weights = cell_weights()
    res = scores_of(fake_scores(), f_bar, weights)
    real = reference_cost(load_references(support.DATA / "runs"), weights)
    if real["cells"]:                                                 # the reference's measured cost, where fetched
        res["reference"] = real
    figures(res, weights, "_no_lsp", draft=True)
    return res


ARMS_89 = {"IsOne": "production:is1024", "IsFour": "production:is4096", "IsSixteen": "production:is16384",
           "FlowFour": "production:flow4096", "FlowSixteen": "production:flow16384",
           "SoneFour": "production:tmpd4096", "SoneSixteen": "production:tmpd16384", "Temper": "production:temper1024",
           "ControlOne": "control:is1024", "ControlFour": "control:is4096", "ControlSixteen": "control:is16384"}
K_HAT_FLAG = 0.7


def arms_reading(scores: dict, run: str = "production-arms-v0") -> dict:
    """Study 89 against the references (A54): each arm's T1-weighted spread, failing share and cost; k̂'s catch (the
    failures above ``K_HAT_FLAG``, the failing share below it); production's failures against the control's, star by
    star; S1's and T's evidence against NPE-IS's (numbers pra; figure bp03)."""
    import study_support as support
    out = {}
    stars = {}
    for tag, spec in ARMS_89.items():
        s = scores.get(f"{run}/{spec}")
        if s is None:
            continue
        w = s["weighted"]["none"]
        out |= {f"pra{tag}Spread": f"{w['spread']:.2f}", f"pra{tag}Fail": f"{100 * w['fail']:.0f}",
                f"pra{tag}Seconds": f"{w['seconds']:.1f}" if w["seconds"] < 100 else f"{w['seconds']:.0f}"}
        st = {x["star"]: x for x in s["stars"]}
        stars[tag] = st
        k = np.array([x["k_hat"] for x in st.values()])
        f = np.array([x["fail"] for x in st.values()])
        if np.isfinite(k).any() and f.any():
            out[f"pra{tag}Caught"] = f"{100 * np.mean(k[f] >= K_HAT_FLAG):.0f}"
            out[f"pra{tag}Silent"] = str(int(np.sum(f & (k < K_HAT_FLAG))))
            out[f"pra{tag}BelowFail"] = f"{100 * np.mean(f[k < K_HAT_FLAG]):.0f}"
        out[f"pra{tag}Failing"] = str(int(f.sum()))
    if "IsSixteen" in stars and "ControlSixteen" in stars:
        p, c = stars["IsSixteen"], stars["ControlSixteen"]
        out["praBothFail"] = str(sum(p[i]["fail"] and c[i]["fail"] for i in p))
        out["praProdOnly"] = str(sum(p[i]["fail"] and not c[i]["fail"] for i in p))
        out["praControlOnly"] = str(sum(c[i]["fail"] and not p[i]["fail"] for i in p))
        out["praStars"] = str(len(p))
    gap, ess = {"tmpd16384": [], "temper1024": []}, []
    for f in sorted((support.DATA / "runs" / run / "production").glob("star_[0-9][0-9][0-9].npz")):
        with np.load(f) as z:
            arms = json.loads(str(z["meta"]))["arms"]
        for a in gap:
            if a in arms and "is16384" in arms:
                gap[a].append(arms[a]["log_z"] - arms["is16384"]["log_z"])
        if "tmpd4096" in arms:
            ess.append(arms["tmpd4096"]["ess"])
    if gap["tmpd16384"]:
        out["praSoneLogZGap"] = f"{np.nanmedian(gap['tmpd16384']):.1f}"
        out["praTemperLogZGap"] = f"{np.nanmedian(gap['temper1024']):.1f}"
        out["praSoneEss"] = f"{np.nanmedian(ess):.0f}"
    return out


OFFSET_BINS = ((0.01, 0.11, "Near"), (0.11, 0.21, "Mid"), (0.21, 0.4, "Far"))


def by_offset(run: str = "production-arms-v0", arms=("tmpd16384", "flow16384", "is16384")) -> dict:
    """Each arm's median |δ| against the references, δ taken relative to the density at the pilot (the truth: S1's
    guide), by the density's distance from it (x in dex, d scaled to x by 0.1/0.04): S1 is guided to one density, the
    scoring asks for 27 up to 0.3 dex away (numbers praOffset…)."""
    import study_support as support
    runs = support.DATA / "runs"
    refs = load_references(runs)
    with np.load(runs / "gold-v2" / "reference" / "star_000.npz") as z:
        off = np.array(json.loads(str(z["meta"]))["offsets"], float)
    dist = np.hypot(off[:, 0], off[:, 1] / 0.04 * 0.1)
    tag = {"tmpd16384": "Sone", "flow16384": "Flow", "is16384": "Is"}
    out = {}
    for arm in arms:
        a = load_arm(runs / run / "production", arm)
        d = np.array([v["terms"] - refs[k]["terms"] for k, v in a.items() if k in refs and np.all(np.isfinite(v["terms"]))])
        d = d - d[:, [int(np.argmin(dist))]]
        e_p, e_f = [], []
        for f in sorted((runs / run / "production").glob("star_[0-9][0-9][0-9].npz")):
            with np.load(f) as z:
                e = np.asarray(z[f"{arm}/ess_population"], float)
            e_p.append(e[int(np.argmin(dist))])
            e_f.append(np.median(e[dist > 0.2]))
        out[f"praEss{tag[arm]}Sixteen"] = f"{np.median(e_p):.0f}"         # effective draws under the pilot's density
        out[f"praEssFar{tag[arm]}Sixteen"] = f"{np.median(e_f):.0f}"      # and under the far ones
        for lo, hi, name in OFFSET_BINS:
            s = (dist >= lo) & (dist < hi)
            out[f"praOffset{tag[arm]}{name}"] = f"{np.median(np.abs(d[:, s])):.2f}"
    return out


def arms_figure(scores: dict, run: str = "production-arms-v0"):
    """bp03: the share of stars failing (|pull| > 4 on some density) by cell, the control (study 59's head, the
    references' likelihood) against production (study 62's head, the LSP in), NPE-IS and the unguided flow at 16 384."""
    import matplotlib.pyplot as plt
    import study_support as support
    lines = (("Control: network without the LSP, kernels + IS", "tab:gray", "control:is16384"),
             ("Network draws as kernels + IS", "tab:purple", "production:is16384"),
             ("Network draws with their exact density + IS", "tab:cyan", "production:flow16384"))
    snr = ["<0.1", "0.1–0.3", "0.3–1", "1–3", "≥3"]
    big = {"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 16, "xtick.labelsize": 13, "ytick.labelsize": 14,
           "legend.fontsize": 14}
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
        for e, (ax, name) in enumerate(zip(axes, ("sparse epochs", "typical epochs", "rich epochs"), strict=True)):
            for label, colour, spec in lines:
                cells = {c["cell"]: c for c in scores[f"{run}/{spec}"]["cells"]}
                y = [100 * cells[5 * e + k]["fail"] if 5 * e + k in cells else np.nan for k in range(5)]
                ax.plot(range(5), y, marker="o", ms=8, lw=2.5, color=colour, label=label)
            ax.set(title=name, xticks=range(5), ylim=(-3, 103), xlabel="S/N")
            ax.set_xticklabels(snr)
        axes[0].set_ylabel("stars failing [%]")
        axes[0].legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bp03_production_arms.pdf", bbox_inches="tight")
        plt.close(fig)


FINAL_HEAD = "production-arms-v0/production"     # study 89: the final head's NPE-IS, the 4M-step curve's stand-in


def real_scores(runs: Path, refs: dict) -> dict:
    """``scores_of``'s input from the fetched runs: every curve and point of ``CURVES`` and ``POINTS`` whose stage is
    on disk, each star's delta against its reference (the arm's se and the reference's runs' se), the stars' (ℓ, τ)
    (study 70's ``gold_properties``), the 27 densities' offsets (the references'). NPE-IS at the last checkpoint is study
    89's final head while study 90 has not run, and S1's too (its 4 096 and 16 384 draws); a star whose terms are not
    all finite is left out of that route."""
    s70 = _s70()
    keys = sorted(k for k in refs if not k[0])
    props_list, _ = s70.gold_properties([{"star": i} for _, i in keys])
    props = {k: p for k, p in zip(keys, props_list, strict=True)}
    with np.load(runs / "gold-v2" / "reference" / "star_000.npz") as z:
        offsets = np.array(json.loads(str(z["meta"]))["offsets"], float)

    def stars_of(path: str, arm: str) -> list:
        folder = runs / path
        if not folder.exists():
            return []
        out = []
        for key, a in load_arm(folder, arm).items():
            if key not in refs or not np.all(np.isfinite(a["terms"])):
                continue
            r = refs[key]
            out.append({"key": key, "delta": a["terms"] - r["terms"], "se": a["se"], "se_gold": r["se"],
                        "cell": r["cell"], "seconds": a["seconds"]})
        return out
    curves = {}
    last = f"{CHECKPOINTS[-1] / 1e6:g}M steps"
    for name, _, knobs in CURVES:
        if name == f"S1, {last}" and not any((runs / path).exists() for _, path, _ in knobs):
            knobs = [(f"{k}", FINAL_HEAD, f"tmpd{k}") for k in (4096, 16384)]      # study 89's final head
        if name == f"NPE-IS, {last}" and not any((runs / path).exists() for _, path, _ in knobs):
            knobs = [(f"{k}", FINAL_HEAD, f"is{k}") for k in (1024, 4096, 16384)]     # study 89's final head
        got = []
        for label, path, arm in knobs:
            st = stars_of(path, arm)
            if len(st) >= 2:
                got.append((label, st, arm != "lsp" and not path.startswith("route-curves-v0/grid")))
        if got:
            curves[name] = got
    points = {}
    for name, _, path, arm in POINTS:
        st = stars_of(path, arm)
        if len(st) >= 2:
            points[name] = (st, True)
    same_run = stars_of("gold-hybrid-v0/arms", "is16384")                  # study 96's kernels, the hybrid's stars
    return {"offsets": offsets, "props": props, "curves": curves, "points": points,
            "kernels_96": same_run if len(same_run) >= 2 else None}


def route_bias(stars: list, raw: dict, weights, f_bar, random: bool, keys=None) -> dict:
    """Study 70's ``score`` on a route's stars (or those in ``keys``): the worst exponent's measured systematic bias and
    its 2-standard-error bound, in units of the budget's tolerance at 10⁶ stars."""
    st = [s for s in stars if keys is None or s["key"] in keys]
    cells = np.array([s["cell"] for s in st])
    present = sorted(set(cells.tolist()))
    remap = np.array([present.index(c) for c in cells])
    d = [s["delta"] + (0.5 * s["se"] ** 2 if random else 0.0) for s in st]
    r = _s70().score(d, [s["se"] for s in st], [s["se_gold"] for s in st], raw["offsets"], remap,
                     [raw["props"][s["key"]] for s in st], np.array([weights[c] for c in present]), f_bar, random)
    return {"measured": r["worst_measured"], "bound": r["worst_bound"], "n": len(st)}


def reference_floor(runs: Path, refs: dict, raw: dict, weights, f_bar) -> dict:
    """The gold sample's resolution: one reference run scored against the other (no bias expected), every star."""
    stars = []
    for key in sorted(k for k in refs if not k[0]):
        for name, stage, _ in REFERENCES:
            f = runs / name / stage / f"star_{key[1]:03d}.npz"
            if f.exists():
                with np.load(f) as z:
                    tr = np.asarray(z["terms_runs"], float)
                break
        stars.append({"key": key, "delta": tr[0] - tr[1], "se": np.zeros(tr.shape[1]), "se_gold": np.zeros(tr.shape[1]),
                      "cell": refs[key]["cell"]})
    return route_bias(stars, raw, weights, f_bar, False)


def pareto_numbers(runs: Path, refs: dict, raw: dict, weights, f_bar) -> dict:
    """Numbers pto (A54): each route's measured bias and bound on all its stars and on study 91's 15, the references'
    floor."""
    sub = {s["key"] for s in raw["curves"]["grid"][0][1]} if "grid" in raw["curves"] else None
    def knob(curve, label):
        return next(((lab, st) for lab, st, _ in raw["curves"].get(curve, []) if lab == label), None)
    last = f"{CHECKPOINTS[-1] / 1e6:g}M steps"
    rows = {"IsSixteen": (knob(f"NPE-IS, {last}", "16384"), True),
            "Flow": ((None, raw["points"][FLOW][0]) if FLOW in raw["points"] else None, True),
            "Sone": (knob(f"S1, {last}", "16384"), True),
            "Temper": ((None, raw["points"][TEMPER][0]) if TEMPER in raw["points"] else None, True),
            "Control": ((None, raw["points"]["control (no LSP head)"][0]) if "control (no LSP head)" in raw["points"]
                        else None, True)}
    words = {"100": "OneHundred", "250": "TwoHundredFifty", "300": "ThreeHundred", "500": "FiveHundred",
             "1000": "OneThousand", "2000": "TwoThousand", "3000": "ThreeThousand", "5000": "FiveThousand",
             "20000": "TwentyThousand"}                                                  # LaTeX names take no digits
    for curve, tag in (("guided, 128 steps", "GuidedLong"), ("exact density, 128 steps", "FlowLong"),     # study 99
                       ("mixture, 128 steps", "Mix"), ("learnt guidance", "Learnt"),
                       ("7-D variant, exact density", "VariantFlow")):
        for k, kw in (("4096", "Four"), ("16384", "Sixteen")):
            got = knob(curve, k)
            if got is not None:
                rows[f"{tag}{kw}"] = ((None, got[1]), True)
    for label, st, _ in raw["curves"].get("hybrid", []):                    # study 96: importance-weighted, random
        rows[f"Hybrid{words[label.split()[0]]}"] = ((None, st), True)
    if raw.get("kernels_96"):                                               # its kernels, on the same 130 stars
        rows["KernelsNinetySix"] = ((None, raw["kernels_96"]), True)
    for label, st, _ in raw["curves"].get("grid", []):
        rows[f"Grid{words[label.split()[0]]}"] = ((None, st), False)
    for label, st, _ in raw["curves"].get("nested sampling", []):
        rows[f"Ns{words[label.split()[0]]}"] = ((None, st), True)
    out = {}
    for tag, (entry, rnd) in rows.items():
        if entry is None:
            continue
        st = entry[1]
        a = route_bias(st, raw, weights, f_bar, rnd)
        out |= {f"pto{tag}Measured": f"{a['measured']:,.0f}".replace(",", "\\,"),
                f"pto{tag}Bound": f"{a['bound']:,.0f}".replace(",", "\\,"), f"pto{tag}Stars": str(a["n"])}
        if sub is not None:
            b = route_bias(st, raw, weights, f_bar, rnd, sub)
            out |= {f"pto{tag}MeasuredFifteen": f"{b['measured']:,.0f}".replace(",", "\\,"),
                    f"pto{tag}BoundFifteen": f"{b['bound']:,.0f}".replace(",", "\\,")}
    from gaia_asteroseismology.validation.population_budget import LAMBDA
    ci = np.linalg.inv(f_bar)                                          # the scale's conversion (A54)
    for k, w in (("b1", "BOne"), ("c1", "COne"), ("b2", "BTwo"), ("c2", "CTwo")):
        one = float(np.sqrt(ci[LAMBDA.index(k), LAMBDA.index(k)]))
        out |= {f"ptoSigmaOneStar{w}": f"{one:.2g}", f"ptoSigmaMillion{w}": f"{one / 1e3:.1e}".replace("e-0", r"\times10^{-") + "}",
                f"ptoSigmaTOne{w}": f"{one / np.sqrt(T1_STARS):.1e}".replace("e-0", r"\times10^{-") + "}"}
        target = SCIENCE_BIAS[k]                                          # the science's budget, in V and in stars
        out |= {f"ptoScience{w}": f"{target:g}", f"ptoScienceV{w}": f"{target / (one / 1e3):.0f}",
                f"ptoVerifyStars{w}": f"{(one / (target / 2)) ** 2:,.0f}".replace(",", r"\,")}
    out["ptoTOneStars"] = f"{T1_STARS:.1e}".replace("e+0", r"\times10^{") + "}"
    out["ptoTOneScale"] = f"{np.sqrt(T1_STARS / 1e6):.2f}"
    if "grid" in raw["curves"]:                                       # the grid's caps against each other
        g = {lab: {s["key"]: s for s in st} for lab, st, _ in raw["curves"]["grid"]}
        a, b = g.get("5000 cells", {}), g.get("20000 cells", {})
        diff = [{**b[k], "delta": b[k]["delta"] - a[k]["delta"]} for k in a if k in b]
        if diff:
            r = route_bias(diff, raw, weights, f_bar, False)
            out |= {"ptoGridCapsMeasured": f"{r['measured']:.0f}", "ptoGridCapsBound": f"{r['bound']:.0f}"}
        if diff:                                                       # the grid's self-consistency against the
            rms = lambda d: float(np.sqrt(np.mean((d - d.mean()) ** 2)))   # reference's: per-star spreads  # noqa: E731
            out["ptoGridSelfSpread"] = f"{np.median([rms(s['delta']) for s in diff]):.2f}"
            ref_self = []
            for key in a:
                for name, stage, _ in REFERENCES:
                    f = runs / name / stage / f"star_{key[1]:03d}.npz"
                    if f.exists():
                        with np.load(f) as z:
                            tr = np.asarray(z["terms_runs"], float)
                        ref_self.append(rms(tr[0] - tr[1]) / 2.0)              # a two-run mean's error: one run's / √2
                        break
            out["ptoRefSelfSpread"] = f"{np.median(ref_self):.2f}"
        for lab, w in (("1000 cells", "OneThousand"), ("5000 cells", "FiveThousand"), ("20000 cells", "TwentyThousand")):
            if lab in g:
                out[f"ptoGrid{w}Spread"] = f"{np.median([np.sqrt(np.mean((s['delta'] - s['delta'].mean()) ** 2)) for s in g[lab].values()]):.2f}"
    st = knob(f"NPE-IS, {last}", "16384")                              # calibrating a fast method: what it takes
    if st is not None:
        a = route_bias(st[1], raw, weights, f_bar, True)
        se = (a["bound"] - a["measured"]) / 2
        target = min(SCIENCE_BIAS[k] / (np.sqrt(ci[LAMBDA.index(k), LAMBDA.index(k)]) / 1e3) for k in SCIENCE_BIAS)
        sim_stars = max(float(out["ptoVerifyStarsCOne"].replace("\\,", "")), 1.0)   # the c₁ bound's (the larger)
        out |= {"ptoCalibSe": f"{se:.0f}", "ptoCalibRefs": f"{a['n'] * (se / target) ** 2:,.0f}".replace(",", r"\,"),
                "ptoCalibHours": f"{sim_stars * 10 / 3600:.0f}"}
    floor = reference_floor(runs, refs, raw, weights, f_bar)
    out |= {"ptoFloorMeasured": f"{floor['measured']:.0f}", "ptoFloorBound": f"{floor['bound']:.0f}",
            "ptoFloorHalf": f"{floor['bound'] / 2:.0f}"}
    return out


def pareto(runs: Path | None = None) -> dict:
    """bp01 and bp02 on the fetched runs (no LSP), the references' measured cost as the vertical line."""
    import study_support as support
    runs = runs or support.DATA / "runs"
    refs = load_references(runs)
    weights = cell_weights()
    f_bar = np.load(support.DATA / "population_budget" / "stars.npz")["F"].mean(axis=0)
    raw = real_scores(runs, refs) | {"reference": reference_cost(refs, weights)}
    res = scores_of(raw, f_bar, weights)
    res["floor"] = reference_floor(runs, refs, raw, weights, f_bar)["bound"] / 2       # what two runs can resolve
    from gaia_asteroseismology.validation.population_budget import LAMBDA
    ci = np.linalg.inv(f_bar)
    res["science"] = min(v / (np.sqrt(ci[LAMBDA.index(k), LAMBDA.index(k)]) / 1e3) for k, v in SCIENCE_BIAS.items())
    figures(res, weights, "_no_lsp")
    support.replace_numbers("pto", pareto_numbers(runs, refs, raw, weights, f_bar))
    return res


TRAINING_ARMS = (("is16384", "Network draws as kernels + IS", "tab:purple"),
                 ("flow16384", "Network draws with their exact density + IS", "tab:cyan"),
                 ("tmpd16384", "Network guided to the population + IS", "tab:blue"))
SAMPLER_STEPS = (32, 64, 128, 256)                  # study 90: 128 is the checkpoints' setting (arms-4000000)


def training_curves(runs: Path | None = None, curve: str = "checkpoint-curve-v1") -> dict:
    """bp06: each network method's systematic bias (in the budget's units, ``route_bias``: measured and its 2-standard-
    error bound) and its median effective sample under the population densities, against the network's training
    (study 90's checkpoints, 128 integration steps) and against the sampler's integration steps (the last checkpoint);
    the same 30 stars throughout; the science's budget and the references' floor drawn. Numbers ``ptc…``."""
    import matplotlib.pyplot as plt
    import study_support as support
    runs = runs or support.DATA / "runs"
    refs = load_references(runs)
    weights = cell_weights()
    f_bar = np.load(support.DATA / "population_budget" / "stars.npz")["F"].mean(axis=0)
    raw = real_scores(runs, refs)
    floor = reference_floor(runs, refs, raw, weights, f_bar)["bound"] / 2
    from gaia_asteroseismology.validation.population_budget import LAMBDA
    ci = np.linalg.inv(f_bar)
    science = min(v / (np.sqrt(ci[LAMBDA.index(k), LAMBDA.index(k)]) / 1e3) for k, v in SCIENCE_BIAS.items())

    def point(stage: str, arm: str):
        folder = runs / curve / stage
        if not folder.exists():
            return None
        stars, ess = [], []
        for f in sorted(folder.glob("star_[0-9][0-9][0-9].npz")):
            with np.load(f) as z:
                if f"{arm}/terms" not in z.files:
                    continue
                meta = json.loads(str(z["meta"]))
                key = (meta.get("lsp", False) is True, int(meta.get("star", meta["index"])))
                terms = np.asarray(z[f"{arm}/terms"], float)
                if key not in refs or not np.all(np.isfinite(terms)):
                    continue
                r = refs[key]
                stars.append({"key": key, "delta": terms - r["terms"], "se": np.asarray(z[f"{arm}/se"], float),
                              "se_gold": r["se"], "cell": r["cell"]})
                if f"{arm}/ess_population" in z.files:
                    ess.append(float(np.median(z[f"{arm}/ess_population"])))
        if len(stars) < 2:
            return None
        b = route_bias(stars, raw, weights, f_bar, False)
        return {"measured": b["measured"], "bound": b["bound"], "n": b["n"],
                "ess": float(np.median(ess)) if ess else np.nan}
    axes_of = {"training": [(c / 1e6, f"arms-{c}") for c in CHECKPOINTS],
               "steps": [(n, f"arms-{CHECKPOINTS[-1]}" if n == 128 else f"steps-{n}") for n in SAMPLER_STEPS]}
    res = {"floor": floor, "science": science, "curves": {}}
    for axis, knobs in axes_of.items():
        for arm, _, _ in TRAINING_ARMS:
            res["curves"][(axis, arm)] = [(x, point(stage, arm)) for x, stage in knobs]
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 13}
    with plt.rc_context(big):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex="col")
        for col, axis in enumerate(("training", "steps")):
            for arm, label, colour in TRAINING_ARMS:
                pts = [(x, p) for x, p in res["curves"][(axis, arm)] if p is not None]
                if not pts:
                    continue
                x = np.array([q[0] for q in pts])
                axes[0, col].plot(x, [q[1]["bound"] for q in pts], "o-", color=colour, lw=2.4, ms=7,
                                  label=label if col == 0 else None)
                axes[0, col].plot(x, [max(q[1]["measured"], 1e-3) for q in pts], "o:", color=colour, lw=1.4,
                                  ms=5, mfc="none")
                axes[1, col].plot(x, [q[1]["ess"] for q in pts], "o-", color=colour, lw=2.4, ms=7)
            a = axes[0, col]
            a.set_yscale("log")
            a.axhline(science, color="tab:green", ls="--", lw=1.6)
            a.axhline(floor, color="k", ls=":", lw=1.4)
            a.text(0.98, science * 1.25, "science's budget", transform=a.get_yaxis_transform(), ha="right",
                   fontsize=12, color="tab:green")
            a.text(0.98, floor * 1.25, "what the references resolve", transform=a.get_yaxis_transform(), ha="right",
                   fontsize=12, color="k")
            axes[1, col].set_ylim(bottom=0)
        axes[0, 0].set(title="along the training", ylabel="systematic bias (budget units)")
        axes[0, 1].set(title="along the integration (4M steps)")
        axes[1, 0].set(xlabel="training steps [millions]", ylabel="median ESS under the population")
        axes[1, 1].set(xlabel="sampler's integration steps")
        axes[1, 1].set_xscale("log", base=2)
        axes[1, 1].set_xticks(SAMPLER_STEPS, [str(n) for n in SAMPLER_STEPS])
        axes[0, 0].plot([], [], "-", color="0.4", lw=2.4, label="bias: 2-standard-error bound")
        axes[0, 0].plot([], [], ":", color="0.4", lw=1.4, label="bias: measured")
        fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=False, fontsize=12)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bp06_training_and_steps.pdf", bbox_inches="tight")
        plt.close(fig)
    nums = {}
    for (axis, arm), pts in res["curves"].items():
        w = {"is16384": "Kernels", "flow16384": "Flow", "tmpd16384": "Guided"}[arm]
        for x, q in pts:
            if q is None:
                continue
            k = {0.5: "Half", 1: "One", 2: "Two", 3: "Three", 4: "Four", 32: "ThirtyTwo", 64: "SixtyFour",
                 128: "OneTwentyEight", 256: "TwoFiftySix"}[x]                  # LaTeX names take no digits
            tag = f"ptc{w}{'Train' if axis == 'training' else 'Steps'}{k}"
            nums[tag + "Bound"] = f"{q['bound']:.0f}"
            nums[tag + "Ess"] = f"{q['ess']:.0f}" if np.isfinite(q["ess"]) else "--"
    support.replace_numbers("ptc", nums)
    res["numbers"] = nums
    return res


ESS_ARMS = (   # (label, run/stage, arm, colour, marker): every method on the same 130 gold stars (studies 89 and 96)
    ("kernels + IS, 1k", "production-arms-v0/production", "is1024", "tab:purple", "o"),
    ("kernels + IS, 4k", "production-arms-v0/production", "is4096", "tab:purple", "o"),
    ("kernels + IS, 16k", "production-arms-v0/production", "is16384", "tab:purple", "o"),
    ("exact density + IS, 4k", "production-arms-v0/production", "flow4096", "tab:cyan", "s"),
    ("exact density + IS, 16k", "production-arms-v0/production", "flow16384", "tab:cyan", "s"),
    ("guided + IS, 4k", "production-arms-v0/production", "tmpd4096", "tab:blue", "D"),
    ("guided + IS, 16k", "production-arms-v0/production", "tmpd16384", "tab:blue", "D"),
    ("kernels + IS, 16k (study 96)", "gold-hybrid-v0/arms", "is16384", "tab:purple", "v"),
    ("hybrid, 300 cells", "gold-hybrid-v0/arms", "hybrid300", "tab:green", "P"),
    ("hybrid, 3000 cells", "gold-hybrid-v0/arms", "hybrid3000", "tab:green", "P"),
    ("exact density, 128 steps, 16k", "gold-flows-v0/production", "flow16384", "tab:cyan", "X"),     # study 99
    ("guided, 128 steps, 16k", "gold-flows-v0/production", "tmpd16384", "navy", "X"),
    ("mixture, 128 steps, 4k", "gold-flows-v0/production", "mix4096", "tab:pink", "X"),
    ("mixture, 128 steps, 16k", "gold-flows-v0/production", "mix16384", "tab:pink", "X"),
    ("learnt guidance, 4k", "gold-flows-v0/pop-seven-d", "flow4096", "tab:olive", "h"),
    ("learnt guidance, 16k", "gold-flows-v0/pop-seven-d", "flow16384", "tab:olive", "h"),
    ("7-D variant, exact density, 16k", "gold-flows-v0/seven-d", "flow16384", "tab:brown", "X"),
    ("7-D variant, guided, 16k", "gold-flows-v0/seven-d", "tmpd16384", "tab:brown", "D"),
    ("2-D variant, exact density, 4k", "gold-flows-v1/two-d", "flow4096", "crimson", "X"),     # study 99 v1
    ("2-D variant, exact density, 16k", "gold-flows-v1/two-d", "flow16384", "crimson", "X"),
    ("2-D variant, mixture, 16k", "gold-flows-v1/two-d", "mix16384", "crimson", "P"),
    ("2-D variant, guided, 16k", "gold-flows-v1/two-d", "tmpd16384", "crimson", "D"),
    ("2-D learnt guidance, 16k", "gold-flows-v1/pop-two-d", "flow16384", "darkolivegreen", "h"),
)
FAMILIES = {"kernels": "Network draws as kernels + IS", "exact": "Network draws with their exact density + IS",
            "guided": "Network guided to the population + IS",
            "hybrid": "Network-placed grid + kernels + IS", "nested": "Nested sampling, one run (1000 live)",
            "grid": "Adaptive grid (effective cells; 15 stars)"}
NS_REFERENCES = ("gold-v2/reference", "gold-v3-no-lsp/reference")   # the 130 stars' nested-sampling references
GRID_CAPS = (1000, 2000, 5000, 20000)                                # study 91's grids (route-curves-v0, 15 stars)


def _population_ess(log_w, x, u, densities) -> np.ndarray:
    """Kish's effective sample of the weights exp(log_w) times each population density p_Λ(x, u)."""
    from scipy.special import logsumexp
    out = []
    for *_, dens in densities:
        v = log_w + dens(x, u)
        a = np.exp(v - logsumexp(v))
        out.append(1.0 / np.sum(a**2))
    return np.array(out)


def _densities_of(meta):
    from gaia_asteroseismology.tasks.grid_refinement import population_densities
    offs = meta["offsets"]
    return population_densities(np.asarray(meta["theta"], float), sorted({o[0] for o in offs}),
                                sorted({o[1] for o in offs}))


def nested_ess(f: Path):
    """A nested-sampling reference's effective sample under each population density, from its first run's posterior
    weights under the envelope prior p_env (``nested_reference.envelope``): w p_Λ / p_env; its cost that run's
    seconds. None for a star with an LSP."""
    from scipy.special import logsumexp
    with np.load(f) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("lsp", False) is True:
            return None
        zz, lw = np.asarray(z["run0/z"], float), np.asarray(z["run0/log_w"], float)
    dens = _densities_of(meta)
    x, u = zz[:, 0], zz[:, 1]
    alpha, (x0, x1), (u0, u1) = meta["settings"]["alpha"], meta["x_range"], meta["u_range"]
    parts = np.stack([d(x, u) for *_, d in dens])
    env = np.logaddexp(logsumexp(parts, axis=0) + np.log((1 - alpha) / len(dens)),
                       np.log(alpha / ((x1 - x0) * (u1 - u0))))
    return meta, _population_ess(lw - env, x, u, dens), float(meta["runs"][0]["seconds"])


def grid_ess(f: Path):
    """A grid's effective number of cells under each population density: Kish's of the cells' masses times p_Λ at
    their centres (the grid's prior is flat in (x, u)). Not an effective sample of random draws: the grid is a
    quadrature, its error not ∝ 1/√ESS."""
    with np.load(f) as z:
        meta = json.loads(str(z["meta"]))
        x = 0.5 * (np.asarray(z["grid/x_lo"], float) + np.asarray(z["grid/x_hi"], float))
        u = 0.5 * (np.asarray(z["grid/u_lo"], float) + np.asarray(z["grid/u_hi"], float))
        lm = np.asarray(z["grid/log_mass"], float)
    return meta, _population_ess(lm, x, u, _densities_of(meta)), float(meta["grid"]["seconds"])


def ess_records(runs: Path) -> list:
    """Every method's per-star effective sample at the population's centre and its median over the 27 densities, with
    each star's cost, S/N and θ (to match stars across methods): one dict per method (``ESS_ARMS``, nested sampling,
    the grids), its arrays over the stars."""
    out = []

    def arm_star(arm):
        def read(f):
            with np.load(f) as z:
                if f"{arm}/ess_population" not in z.files:
                    return None
                meta = json.loads(str(z["meta"]))
                if meta.get("lsp", False) is True:
                    return None
                return meta, np.asarray(z[f"{arm}/ess_population"], float), float(meta["arms"][arm]["seconds"])
        return read
    sources = [(label, [runs / path], arm_star(arm), colour, marker) for label, path, arm, colour, marker in ESS_ARMS]
    sources.append(("nested sampling", [runs / p for p in NS_REFERENCES], nested_ess, "tab:orange", "*"))
    sources += [(f"grid, {n} cells", [runs / "route-curves-v0" / f"grid-{n}"], grid_ess, "k", "s")
                for n in GRID_CAPS]
    for label, folders, reader, colour, marker in sources:
        centre, median, seconds, snr, theta = [], [], [], [], []
        for folder in folders:
            for f in sorted(folder.glob("star_[0-9][0-9][0-9].npz")) if folder.exists() else []:
                got = reader(f)
                if got is None:
                    continue
                meta, e, sec = got
                offs = np.asarray(meta["offsets"], float)[:, :2]
                c = int(np.argmin(np.abs(offs[:, 0]) + np.abs(offs[:, 1])))
                centre.append(e[c])
                median.append(np.median(e))
                seconds.append(sec)
                snr.append(float(meta.get("snr", np.nan)))
                theta.append(np.asarray(meta["theta"][:5], float))
        out.append({"label": label, "colour": colour, "marker": marker, "centre": np.asarray(centre, float),
                    "median": np.asarray(median, float), "seconds": np.asarray(seconds, float),
                    "snr": np.asarray(snr, float), "theta": np.asarray(theta, float).reshape(-1, 5)})
    return out


def ess_pareto(runs: Path | None = None, write: bool = True) -> dict:
    """bp07: each method's effective sample under the population against its cost for one star, on the same 130 gold
    stars: per star the ESS at the population's centre (offset 0, 0) and the median over the 27 densities, then the
    median over the stars with its quartiles, against the median A100-seconds a star. Numbers ``pes``. With them nested
    sampling's (one run of the references, ``nested_ess``) and the grid's effective number of cells (``grid_ess``: a
    quadrature, not draws, and on study 91's 15 stars only). The tempered SMC is left out: its final particles are
    resampled to even weights, so its effective sample is its particle count by construction, not a measure of quality."""
    import matplotlib.pyplot as plt
    import study_support as support
    runs = runs or support.DATA / "runs"
    rows = []
    for r in ess_records(runs):
        centre, median, seconds, snr = r["centre"], r["median"], r["seconds"], r["snr"]
        if len(seconds) < 10:
            continue
        faint = snr < np.nanmedian(snr)
        rows.append({"label": r["label"], "colour": r["colour"], "marker": r["marker"], "n": len(seconds),
                     "seconds": float(np.median(seconds)),
                     "centre": np.quantile(centre, [0.25, 0.5, 0.75]), "median": np.quantile(median, [0.25, 0.5, 0.75]),
                     "centre_mean": float(np.mean(centre)), "median_mean": float(np.mean(median)),
                     "faint": float(np.median(centre[faint])), "bright": float(np.median(centre[~faint])),
                     "over100": float(np.mean(centre > 100))})
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 12}
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
        for a, key, title in ((axes[0], "centre", "at the population's centre"),
                              (axes[1], "median", "median over the 27 shifted populations")):
            for r in rows:
                q = r[key]
                a.errorbar(r["seconds"], q[1], [[q[1] - q[0]], [q[2] - q[1]]], fmt=r["marker"], ms=10, capsize=4,
                           color=r["colour"],
                           mfc="none" if ("study 96" in r["label"] or r["label"].startswith("grid")) else r["colour"])
                a.annotate(r["label"].split(", ")[-1].replace(" cells", "").replace(" (study 96)", "*")
                           .replace("nested sampling", "NS"),
                           (r["seconds"], q[1]), xytext=(6, 4), textcoords="offset points", fontsize=12,
                           color=r["colour"])
            for e_per_s, ls in ((0.1, ":"), (1.0, "--"), (10.0, "-.")):            # lines of equal efficiency
                x = np.logspace(-0.5, 3.8, 50)
                a.plot(x, e_per_s * x, color="0.75", ls=ls, lw=1)
                a.text(x[-1], e_per_s * x[-1], f"{e_per_s:g} per A100-s", fontsize=11, color="0.5", ha="right",
                       va="bottom")
            a.set(xscale="log", yscale="log", xlabel="A100-seconds per star", title=title)
        axes[0].set_ylabel("effective draws under the population")
        axes[0].set_ylim(0.8, None)
        handles = [plt.Line2D([], [], color=c, marker=m, ls="", ms=10, label=FAMILIES[f])
                   for f, c, m in (("kernels", "tab:purple", "o"), ("exact", "tab:cyan", "s"),
                                   ("guided", "tab:blue", "D"),
                                   ("hybrid", "tab:green", "P"), ("nested", "tab:orange", "*"))]
        handles.append(plt.Line2D([], [], color="k", marker="s", mfc="none", ls="", ms=10, label=FAMILIES["grid"]))
        handles += [plt.Line2D([], [], color=c, marker=m, ls="", ms=10, label=f"study 99, {lab}")
                    for lab, c, m in (("128 steps: exact density", "tab:cyan", "X"), ("128 steps: guided", "navy", "X"),
                    ("128 steps: mixture", "tab:pink", "X"), ("learnt guidance", "tab:olive", "h"),
                    ("7-D variant", "tab:brown", "X"), ("2-D variant", "crimson", "X"),
                    ("2-D learnt guidance", "darkolivegreen", "h"))]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False)
        axes[1].text(0.02, 0.02, "medians over 130 stars (grid: 15), bars the quartiles; * study 96's run",
                     transform=axes[1].transAxes, fontsize=11, color="0.4")
        fig.tight_layout()
        if write:
            fig.savefig(support.FIGURES / "bp07_ess_pareto.pdf", bbox_inches="tight")
        plt.close(fig)
    nums = {}
    words = {"kernels + IS, 1k": "KernelsOne", "kernels + IS, 4k": "KernelsFour", "kernels + IS, 16k": "KernelsSixteen",
             "exact density + IS, 4k": "FlowFour", "exact density + IS, 16k": "FlowSixteen",
             "guided + IS, 4k": "GuidedFour", "guided + IS, 16k": "GuidedSixteen",
             "kernels + IS, 16k (study 96)": "KernelsNinetySix", "hybrid, 300 cells": "HybridThreeHundred",
             "hybrid, 3000 cells": "HybridThreeThousand", "nested sampling": "Nested",
             "grid, 1000 cells": "GridOne", "grid, 2000 cells": "GridTwo", "grid, 5000 cells": "GridFive",
             "grid, 20000 cells": "GridTwenty",
             "exact density, 128 steps, 16k": "FlowLongSixteen", "guided, 128 steps, 16k": "GuidedLongSixteen",
             "mixture, 128 steps, 4k": "MixFour", "mixture, 128 steps, 16k": "MixSixteen",
             "learnt guidance, 4k": "LearntFour", "learnt guidance, 16k": "LearntSixteen",
             "7-D variant, exact density, 16k": "VariantFlowSixteen", "7-D variant, guided, 16k": "VariantGuidedSixteen",
             "2-D variant, exact density, 4k": "PlaneFlowFour", "2-D variant, exact density, 16k": "PlaneFlowSixteen",
             "2-D variant, mixture, 16k": "PlaneMixSixteen", "2-D variant, guided, 16k": "PlaneGuidedSixteen",
             "2-D learnt guidance, 16k": "PlaneLearntSixteen"}
    for r in rows:
        w = words[r["label"]]
        nums.update({f"pes{w}Centre": f"{r['centre'][1]:.0f}", f"pes{w}Median": f"{r['median'][1]:.0f}",
                     f"pes{w}Seconds": f"{r['seconds']:.0f}", f"pes{w}Stars": str(r["n"]),
                     f"pes{w}PerSecond": f"{r['centre'][1] / r['seconds']:.2f}", f"pes{w}Faint": f"{r['faint']:.0f}",
                     f"pes{w}Bright": f"{r['bright']:.0f}", f"pes{w}Over": f"{100 * r['over100']:.0f}"})
    if write:
        support.replace_numbers("pes", nums)
    return {"rows": rows, "numbers": nums}


NARROW = 0.03        # dex: a posterior narrower than this in log ν_max is narrower than the population (width 0.05)


def posterior_widths(runs: Path) -> list:
    """[(θ[:5], σ_x)]: each gold star's posterior width in x = log₁₀ ν_max under the population's centre, from its
    nested-sampling reference's first run (its weights reweighted from the envelope prior to that density)."""
    from scipy.special import logsumexp
    out = []
    for path in NS_REFERENCES:
        for f in sorted((runs / path).glob("star_[0-9][0-9][0-9].npz")):
            with np.load(f) as z:
                meta = json.loads(str(z["meta"]))
                if meta.get("lsp", False) is True:
                    continue
                zz, lw = np.asarray(z["run0/z"], float), np.asarray(z["run0/log_w"], float)
            dens = _densities_of(meta)
            offs = np.asarray(meta["offsets"], float)[:, :2]
            c = int(np.argmin(np.abs(offs).sum(axis=1)))
            alpha, (x0, x1), (u0, u1) = meta["settings"]["alpha"], meta["x_range"], meta["u_range"]
            parts = np.stack([d(zz[:, 0], zz[:, 1]) for *_, d in dens])
            env = np.logaddexp(logsumexp(parts, axis=0) + np.log((1 - alpha) / len(dens)),
                               np.log(alpha / ((x1 - x0) * (u1 - u0))))
            v = lw - env + parts[c]
            w = np.exp(v - logsumexp(v))
            mean = np.sum(w * zz[:, 0])
            out.append((np.asarray(meta["theta"][:5], float), float(np.sqrt(np.sum(w * (zz[:, 0] - mean) ** 2)))))
    return out


def ess_width(runs: Path | None = None, write: bool = True) -> dict:
    """bp08: why the guided proposal's effective sample spreads over three orders of magnitude. Per star, the posterior's
    width in x = log₁₀ ν_max under the population's centre, from the nested-sampling reference's first run (its weights
    reweighted from the envelope prior to that density, as ``nested_ess``), against the guided and the exact-density
    proposals' effective sample there (16 384 draws each); the stars split at the median S/N and at ``NARROW``. Numbers
    ``pew``."""
    import matplotlib.pyplot as plt
    import study_support as support
    from scipy.stats import spearmanr
    runs = runs or support.DATA / "runs"
    width = posterior_widths(runs)
    rows = []
    for f in sorted((runs / "production-arms-v0" / "production").glob("star_[0-9][0-9][0-9].npz")):
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            if meta.get("lsp", False) is True or "tmpd16384/ess_population" not in z.files:
                continue
            offs = np.asarray(meta["offsets"], float)[:, :2]
            c = int(np.argmin(np.abs(offs).sum(axis=1)))
            guided, exact = float(z["tmpd16384/ess_population"][c]), float(z["flow16384/ess_population"][c])
        t = np.asarray(meta["theta"][:5], float)
        d = [np.abs(tw - t).sum() for tw, _ in width]
        if not d or min(d) > 1e-6:                              # no reference for this star
            continue
        rows.append((float(meta["snr"]), width[int(np.argmin(d))][1], guided, exact))
    snr, sd, guided, exact = np.array(rows).T
    faint, narrow = snr < np.median(snr), sd < NARROW
    groups = {"FaintWide": faint & ~narrow, "FaintNarrow": faint & narrow, "BrightWide": ~faint & ~narrow,
              "BrightNarrow": ~faint & narrow}
    nums = {"pewStars": str(len(snr)), "pewRankGuided": f"{spearmanr(guided, sd)[0]:+.2f}",
            "pewRankExact": f"{spearmanr(exact, sd)[0]:+.2f}"}
    out = {"n": len(snr), "groups": {}}
    for name, sel in groups.items():
        g = {"n": int(sel.sum()), "guided": float(np.median(guided[sel])), "exact": float(np.median(exact[sel])),
             "width": float(np.median(sd[sel]))}
        out["groups"][name] = g
        nums.update({f"pew{name}N": str(g["n"]), f"pew{name}Guided": f"{g['guided']:.0f}",
                     f"pew{name}Exact": f"{g['exact']:.0f}", f"pew{name}Width": f"{g['width']:.3f}"})
    big = {"font.size": 16, "axes.titlesize": 17, "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14}
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
        for a, y, title in ((axes[0], guided, "guided, 16k draws"), (axes[1], exact, "exact density, 16k draws")):
            sc = a.scatter(np.clip(sd, 2e-5, None), np.maximum(y, 0.8), c=np.log10(snr), cmap="viridis", s=55)
            a.axvline(WIDTH_POPULATION, color="0.5", ls=":")
            a.text(0.045, 2e4, "population\nwidth", fontsize=13, color="0.4", va="top", ha="right")
            a.set(xscale="log", yscale="log", xlabel="posterior width, log ν_max (dex)", title=title, ylim=(0.7, 3e4),
                  xlim=(1.5e-5, 0.12))
        axes[0].set_ylabel("effective draws")
        cb = fig.colorbar(sc, ax=axes, pad=0.01)
        cb.set_label("log₁₀ S/N")
        if write:
            fig.savefig(support.FIGURES / "bp08_ess_width.pdf", bbox_inches="tight")
        plt.close(fig)
    if write:
        support.replace_numbers("pew", nums)
    out["numbers"] = nums
    return out


WIDTH_POPULATION = 0.05   # dex: the population densities' width in x (grid_refinement.WIDTH_X)


WIDTH_STRATA = ((0.0, 0.01, "narrow"), (0.01, 0.04, "middle"), (0.04, np.inf, "wide"))   # dex, posterior σ_x
SNR_STRATA = ((0, 0.1), (0.1, 0.3), (0.3, 1), (1, 3), (3, np.inf))                         # the gold sample's cells
STRATA_SKIP = ("kernels + IS, 16k (study 96)",)          # a rerun of the 16k kernels; the grids are on 15 stars only
STRATA_WORDS = {"kernels + IS, 1k": "KernelsOne", "kernels + IS, 4k": "KernelsFour", "kernels + IS, 16k": "KernelsSixteen",
                "exact density + IS, 4k": "FlowFour", "exact density + IS, 16k": "FlowSixteen",
                "guided + IS, 4k": "GuidedFour", "guided + IS, 16k": "GuidedSixteen",
                "hybrid, 300 cells": "HybridThreeHundred", "hybrid, 3000 cells": "HybridThreeThousand",
                "nested sampling": "Nested",
                "exact density, 128 steps, 16k": "FlowLongSixteen", "guided, 128 steps, 16k": "GuidedLongSixteen",
                "mixture, 128 steps, 4k": "MixFour", "mixture, 128 steps, 16k": "MixSixteen",
                "learnt guidance, 4k": "LearntFour", "learnt guidance, 16k": "LearntSixteen",
                "7-D variant, exact density, 16k": "VariantFlowSixteen", "7-D variant, guided, 16k": "VariantGuidedSixteen",
             "2-D variant, exact density, 4k": "PlaneFlowFour", "2-D variant, exact density, 16k": "PlaneFlowSixteen",
             "2-D variant, mixture, 16k": "PlaneMixSixteen", "2-D variant, guided, 16k": "PlaneGuidedSixteen",
             "2-D learnt guidance, 16k": "PlaneLearntSixteen"}


def ess_strata(runs: Path | None = None, write: bool = True) -> dict:
    """bp09 and bp10: bp07's Pareto (effective draws at the population's centre against A100-seconds a star) within
    strata, on the 130 gold stars: bp09 by the posterior's width in log₁₀ ν_max (``posterior_widths``: what sets the
    effective sample, bp08), bp10 by S/N (the gold sample's five cells, what is known before inference). Per stratum and
    method the median and quartiles over its stars, against their median cost. Numbers ``psw`` (width strata)."""
    import matplotlib.pyplot as plt
    import study_support as support
    runs = runs or support.DATA / "runs"
    widths = posterior_widths(runs)
    w_theta = np.array([t for t, _ in widths])
    w_sd = np.array([w for _, w in widths])
    records = [r for r in ess_records(runs) if r["label"] not in STRATA_SKIP and not r["label"].startswith("grid")]
    for r in records:                                    # each star's posterior width, matched by θ
        d = np.abs(r["theta"][:, None, :] - w_theta[None]).sum(axis=2)
        r["width"] = np.where(d.min(axis=1) < 1e-6, w_sd[np.argmin(d, axis=1)], np.nan)

    def table(key, strata):
        out = []
        for lo, hi, *_ in strata:
            cell = []
            for r in records:
                sel = (r[key] >= lo) & (r[key] < hi)
                if sel.sum() < 5:
                    continue
                cell.append({"label": r["label"], "colour": r["colour"], "marker": r["marker"], "n": int(sel.sum()),
                             "seconds": float(np.median(r["seconds"][sel])),
                             "centre": np.quantile(r["centre"][sel], [0.25, 0.5, 0.75])})
            out.append(cell)
        return out
    by_width = table("width", WIDTH_STRATA)
    by_snr = table("snr", SNR_STRATA)
    big = {"font.size": 16, "axes.titlesize": 17, "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14}

    def draw(cells, titles, name, size):
        with plt.rc_context(big):
            fig, axes = plt.subplots(1, len(cells), figsize=size, sharey=True)
            for a, cell, title in zip(axes, cells, titles, strict=True):
                for c in cell:
                    q = c["centre"]
                    a.errorbar(c["seconds"], max(q[1], 0.8), [[max(q[1] - q[0], 0)], [q[2] - q[1]]], fmt=c["marker"],
                               ms=11, capsize=4, color=c["colour"])
                for e_per_s, ls in ((0.1, ":"), (1.0, "--"), (10.0, "-.")):
                    x = np.logspace(-0.5, 3.8, 50)
                    a.plot(x, e_per_s * x, color="0.75", ls=ls, lw=1)
                a.set(xscale="log", yscale="log", xlabel="A100-s per star", title=title, ylim=(0.7, 2e4))
            axes[0].set_ylabel("effective draws")
            handles = [plt.Line2D([], [], color=c, marker=m, ls="", ms=11, label=lab)
                       for lab, c, m in (("kernels", "tab:purple", "o"), ("exact density", "tab:cyan", "s"),
                                         ("guided", "tab:blue", "D"),
                                         ("hybrid", "tab:green", "P"), ("nested sampling", "tab:orange", "*"))]
            handles += [plt.Line2D([], [], color=c, marker=m, ls="", ms=11, label=lab)
                        for lab, c, m in (("128 steps: exact density", "tab:cyan", "X"), ("128 steps: guided", "navy", "X"),
                    ("128 steps: mixture", "tab:pink", "X"), ("learnt guidance", "tab:olive", "h"),
                    ("7-D variant", "tab:brown", "X"), ("2-D variant", "crimson", "X"),
                    ("2-D learnt guidance", "darkolivegreen", "h"))]
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=5, frameon=False)
            fig.tight_layout()
            if write:
                fig.savefig(support.FIGURES / name, bbox_inches="tight")
            plt.close(fig)
    n_w = [max((c["n"] for c in cell), default=0) for cell in by_width]
    draw(by_width, [f"posterior {lab}\n({n} stars)" for (_, _, lab), n in zip(WIDTH_STRATA, n_w, strict=True)],
         "bp09_ess_pareto_width.pdf", (17, 6))
    draw(by_snr, [f"S/N {lo:g}–{hi:g}" if np.isfinite(hi) else f"S/N > {lo:g}" for lo, hi in SNR_STRATA],
         "bp10_ess_pareto_snr.pdf", (24, 5.8))
    nums = {}
    for (_, _, lab), cell, n in zip(WIDTH_STRATA, by_width, n_w, strict=True):
        cap = lab.capitalize()
        nums[f"psw{cap}Stars"] = str(n)
        for c in cell:
            w = STRATA_WORDS[c["label"]]
            nums[f"psw{w}{cap}"] = f"{c['centre'][1]:.0f}"
            nums[f"psw{w}{cap}PerSecond"] = f"{c['centre'][1] / c['seconds']:.2f}"
    if write:
        support.replace_numbers("psw", nums)
    return {"width": by_width, "snr": by_snr, "numbers": nums}

def main(specs):
    import study_support as support
    runs = support.DATA / "runs"
    refs = load_references(runs)
    weights = cell_weights()
    out = {"reference": reference_cost(refs, weights), "reference_lsp": reference_cost(refs, weights, lsp=True)}
    for spec in specs:
        path, _, arm = spec.partition(":")
        run, stage = path.split("/")
        out[spec] = score(load_arm(runs / run / stage, arm or "is4096"), refs, weights)
    (support.DATA / "gold_v3_scores.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        if k.startswith("reference"):
            print(k, f"{v['seconds'] / 3600:.2f} A100-hours a star (T1-weighted);",
                  {c: round(r["seconds"] / 3600, 2) for c, r in v["cells"].items()})
        else:
            print(k, v["weighted"])


if __name__ == "__main__" and "--draft" in sys.argv[1:]:
    draft()
if __name__ == "__main__" and "--pareto" in sys.argv[1:]:
    import study_support as support
    r = pareto()
    for name, knobs in r["curves"].items():
        for label, v in knobs:
            print(f"{name:22s} {label:10s} random {v['all']['random']:8.3g} bound {v['all']['bound']:8.3g} "
                  f"{v['all']['seconds']:8.1f} s")
    for name, v in r["points"].items():
        print(f"{name:22s} {'':10s} random {v['all']['random']:8.3g} bound {v['all']['bound']:8.3g} "
              f"{v['all']['seconds']:8.1f} s")
if __name__ == "__main__" and "--training" in sys.argv[1:]:
    r = training_curves()
    for (axis, arm), pts in r["curves"].items():
        print(axis, arm, [(x, None if q is None else (round(q["measured"]), round(q["bound"]), round(q["ess"])))
                          for x, q in pts])
    print("floor", round(r["floor"]), "science", round(r["science"]))
if __name__ == "__main__" and "--ess" in sys.argv[1:]:
    for r in ess_pareto()["rows"]:
        print(f"{r['label']:30s} n={r['n']:3d} {r['seconds']:7.1f} s  centre {r['centre'][1]:7.1f} "
              f"[{r['centre'][0]:.1f}, {r['centre'][2]:.1f}]  27-median {r['median'][1]:7.1f}  "
              f"mean centre {r['centre_mean']:.0f}  faint {r['faint']:.0f} bright {r['bright']:.0f}")
if __name__ == "__main__" and "--ess-width" in sys.argv[1:]:
    print(ess_width()["numbers"])
if __name__ == "__main__" and "--ess-strata" in sys.argv[1:]:
    for kind, cells in ess_strata().items():
        if kind != "numbers":
            for cell in cells:
                print(kind, [(c["label"], c["n"], round(c["seconds"], 1), round(c["centre"][1], 1)) for c in cell])
if __name__ == "__main__" and "--arms-89" in sys.argv[1:]:
    import study_support as support
    s = json.loads((support.DATA / "gold_v3_scores.json").read_text())
    arms_figure(s)
    support.replace_numbers("pra", arms_reading(s) | by_offset())
if __name__ == "__main__" and "--score" in sys.argv[1:]:
    main([a for a in sys.argv[sys.argv.index("--score") + 1:] if not a.startswith("--")])


# ---- where each method draws: the draws against the likelihood and the population (bp04, A54) -----------------------
DRAW_STARS = (0, 32, 80)    # study 91's stars: faint (all pass); S/N 3.1 and rich epochs (production fails, control passes)
DRAW_METHODS = (("kernels", "Network draws as kernels", "tab:purple"),
                ("flow", "Network draws, exact density", "tab:cyan"),
                ("guided", "Network guided to the population", "tab:blue"),
                ("hybrid", "Grid placed by a network (1 000 cells)", "k"))


def method_draws(index: int, k: int = 2048, steps: int = 128, grid_cells: int = 20000, hybrid_cells: int = 1000) -> dict:
    """One of study 91's gold stars on the laptop: the likelihood without the LSP from study 91's adaptive grid of
    ``grid_cells`` cells over (x, u) (the picture: the likelihood integrated over q and s in each cell), the population
    density at the truth, and ``k`` draws of each method's proposal with their importance weights under that density
    (the one model's likelihood, the LSP in): the network's draws as kernels, its draws with their exact density, guided
    to the population (``steps`` integration steps), and the network-placed grid (study 91's grid of ``hybrid_cells``
    cells, placed by study 59's network's seeds: the hybrid's proposal shape)."""
    from types import SimpleNamespace

    import jax
    jax.config.update("jax_enable_x64", True)
    import study_support as support

    from gaia_asteroseismology.amortized import guided_flow as gf
    from gaia_asteroseismology.amortized import importance_terms as it
    from gaia_asteroseismology.amortized.checkpoints import load_portable
    from gaia_asteroseismology.amortized.stream import pack
    from gaia_asteroseismology.star_inference.grid_evaluator import CellEvaluator, GridPriors
    from gaia_asteroseismology.star_inference.lsp_marginal import LSPPrior
    from gaia_asteroseismology.star_inference.star_stage import U_RANGE
    from gaia_asteroseismology.stars.seismic_prior import T1_V1
    from gaia_asteroseismology.tasks.grid_refinement import (
        population_densities,
        population_gaussian,
        select_stratified,
    )
    from gaia_asteroseismology.tasks.production_arms import HEAD_NAMES, g_rows, z_of_draws
    snr, theta, star, _, token = select_stratified(index, list(SNR_EDGES), V2_COUNTS, 6000, 55, list(EPOCH_EDGES),
                                                   False, prior="t1-v1")
    model, _ = load_portable(support.DATA / "runs" / "template-head-lsp-gband-v0" / "train" / "model_00.eqx")
    batch = pack([g_rows(token)])
    enc = model.encoder.encode(batch)[0]
    priors = GridPriors()
    ev = CellEvaluator(star, priors, lsp_model=True)
    box = it.Box.of(T1_V1.core_x, U_RANGE, priors.q_range, LSPPrior().box())
    dens = population_densities(theta, [0.0], [0.0])[0][2]
    mean, cov = population_gaussian(theta)
    rng = np.random.default_rng(index)
    d = model.sample(batch, jax.random.PRNGKey(index), 512, steps=32, method="heun")
    z_head = z_of_draws({n: np.asarray(d[n])[0] for n in HEAD_NAMES})
    def grid_of(cells):                       # study 91's files are numbered by task: the one holding this star
        folder = support.DATA / "runs" / "route-curves-v0" / f"grid-{cells}"
        path = next(f for f in sorted(folder.glob("star_[0-9][0-9][0-9].npz"))
                    if json.loads(str(np.load(f)["meta"])).get("star") == index)
        with np.load(path) as f:
            return SimpleNamespace(**{a: np.asarray(f[f"grid/{a}"]) for a in ("x_lo", "x_hi", "u_lo", "u_hi",
                                                                              "log_mass")})
    picture, small = grid_of(grid_cells), grid_of(hybrid_cells)
    out = {"snr": snr, "pilot": mean, "cells": {a: getattr(picture, a) for a in ("x_lo", "x_hi", "u_lo", "u_hi",
                                                                                   "log_mass")}}
    draws = {"kernels": (lambda: (lambda q: (q.sample(k, rng), None))(it.head_proposal(z_head, box))),
             "hybrid": (lambda: (lambda q: (q.sample(k, rng), None))(it.hybrid_proposal(small, z_head, box)))}
    for name, form in (("flow", "none"), ("guided", "tmpd")):
        g = gf.guidance(form, model.space, model.head.sde, mean, cov)
        ph, lq = gf.sample_with_density(model.head, enc, g, jax.random.PRNGKey(index + 1), k, steps)
        z, lqz = gf.to_z(model.space, np.asarray(ph), np.asarray(lq), lsp=True)
        draws[name] = (lambda z=z, lqz=lqz: (z, lqz))
    for name, make in draws.items():
        z, lqz = make()
        if lqz is None:                                       # a mixture proposal: its density from the mixture
            q = it.head_proposal(z_head, box) if name == "kernels" else it.hybrid_proposal(small, z_head, box)
            lqz = q.log_density(z)
        r = it.estimate_from_draws(ev, z, lqz, box, [dens], keep=True)
        lw = r.draws["log_l"] + r.draws["log_pi"] - lqz + dens(z[:, 0], z[:, 1])
        out[name] = {"z": z[:, :2], "log_w": lw, "ess": float(r.ess_population[0])}
        print(f"star {index} {name}: ESS under the population {r.ess_population[0]:.1f} of {k}", flush=True)
    return out


def smooth(x, w, grid, width: float) -> np.ndarray:
    """A Gaussian kernel density of points ``x`` (weights ``w``, or equal) on ``grid``, kernel width ``width``."""
    x = np.asarray(x, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(w)
    out = np.zeros_like(grid)
    for k in range(0, int(ok.sum()), 4096):                          # in chunks: (grid × points) in memory
        xi, wi = x[ok][k:k + 4096], w[ok][k:k + 4096]
        out += np.exp(-0.5 * ((grid[:, None] - xi[None, :]) / width) ** 2) @ wi
    return out


def cell_density(cells: dict, x, u) -> np.ndarray:
    """The likelihood's density at points (x, u) from a grid's cells: each point takes its cell's mass over the cell's
    area (a column cell's mass spread over its whole span of u), 0 outside every cell; relative to the densest."""
    x, u = np.asarray(x, float), np.asarray(u, float)
    area = (cells["x_hi"] - cells["x_lo"]) * (cells["u_hi"] - cells["u_lo"])
    log_d = cells["log_mass"] - np.log(area)
    out = np.full(x.shape, -np.inf)
    for k in range(0, len(x), 400):                                  # (points × cells) in memory, in chunks
        xs, us = x[k:k + 400, None], u[k:k + 400, None]
        inside = ((xs >= cells["x_lo"]) & (xs < cells["x_hi"]) & (us >= cells["u_lo"]) & (us < cells["u_hi"]))
        out[k:k + 400] = np.max(np.where(inside, log_d[None, :], -np.inf), axis=1)
    return np.exp(out - np.max(out[np.isfinite(out)])) if np.isfinite(out).any() else np.zeros_like(x)


def mass_levels(img, masses) -> list:
    """The density values whose upper level sets hold each fraction of ``masses`` of the image's total (90 %, 50 %:
    increasing levels, as contour wants them)."""
    v = np.sort(img.ravel())[::-1]
    c = np.cumsum(v) / max(v.sum(), 1e-300)
    return sorted(float(v[min(np.searchsorted(c, f), len(v) - 1)]) for f in masses)


def draws_figure(stars=DRAW_STARS, refresh: bool = False):
    """bp04: for each star, the likelihood (grey, integrated over everything but x), the population density (green) and
    each method's draws along x = log₁₀ ν_c, over the whole range and zoomed where the population puts its weight; then
    the zoom in (x, log₁₀ Δν): the target (likelihood times population) and each method's draws as smoothed densities,
    their regions holding 50 % and 90 % of the mass."""
    import pickle

    import matplotlib.pyplot as plt
    import study_support as support
    from matplotlib.patches import Patch
    from scipy.ndimage import gaussian_filter

    from gaia_asteroseismology.tasks.grid_refinement import WIDTH_D, WIDTH_X
    cache = support.DATA / "gold_v3_draws.pkl"
    got = pickle.loads(cache.read_bytes()) if cache.exists() and not refresh else {}
    for i in stars:
        if i not in got:
            got[i] = method_draws(i)
            cache.write_bytes(pickle.dumps(got))
    big = {"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 12, "ytick.labelsize": 12,
           "legend.fontsize": 12}
    with plt.rc_context(big):
        fig, axes = plt.subplots(len(stars), 3, figsize=(17, 4.6 * len(stars)), squeeze=False,
                                 gridspec_kw={"width_ratios": [1.2, 1, 1]})
        for row, i in zip(axes, stars, strict=True):
            g = got[i]
            c = g["cells"]
            xc, uc = 0.5 * (c["x_lo"] + c["x_hi"]), 0.5 * (c["u_lo"] + c["u_hi"])
            m = np.exp(c["log_mass"] - c["log_mass"].max())
            px, pd = g["pilot"]
            pop = np.exp(-0.5 * ((xc - px) / WIDTH_X) ** 2 - 0.5 * ((xc - uc - pd) / WIDTH_D) ** 2)
            for a, (lo, hi), target in ((row[0], (xc.min(), xc.max()), m), (row[1], (px - 0.15, px + 0.15), m * pop)):
                xs_s = np.linspace(lo, hi, 600)
                width = (hi - lo) / (80 if a is row[0] else 40)         # the smoothing kernel's width
                if a is row[0]:                                        # x's marginal: each cell's mass at its x
                    h = smooth(xc, target, xs_s, width)
                else:                                                  # × population: by points, not cell centres
                    ds = np.linspace(pd - 3 * WIDTH_D, pd + 3 * WIDTH_D, 41)
                    gx, gd = np.meshgrid(xs_s, ds, indexing="ij")      # (a column cell's centre is far in Δν)
                    dens = cell_density(c, gx.ravel(), (gx - gd).ravel()).reshape(gx.shape)
                    h = np.sum(dens * np.exp(-0.5 * ((gx - px) / WIDTH_X) ** 2 - 0.5 * ((gd - pd) / WIDTH_D) ** 2),
                               axis=1)
                a.fill_between(xs_s, h / max(h.max(), 1e-300), color="0.75",
                               label=("likelihood (left), likelihood $\\times$ population (middle)"
                                      if a is row[0] and i == stars[0] else None))
                xs = np.linspace(lo, hi, 600)
                a.plot(xs, np.exp(-0.5 * ((xs - px) / WIDTH_X) ** 2), color="tab:green", lw=2,
                       label="population density" if a is row[0] and i == stars[0] else None)
                for key, label, colour in DRAW_METHODS:
                    if a is row[1] and key not in ("flow", "guided"):    # the zoom: guided, and one unguided
                        continue
                    hh = smooth(g[key]["z"][:, 0], None, xs_s, width)
                    if hh.max() > 0:
                        a.plot(xs_s, hh / hh.max(), color=colour, lw=2.2,
                               label=label if (a is row[0] and i == stars[0]) else None)
                a.set(xlim=(lo, hi), ylim=(0, 1.08), xlabel=r"$x=\log_{10}\nu_c$ [d$^{-1}$]")
            row[0].set_ylabel(f"star {i}, S/N {g['snr']:.2f}\nrelative density")
            row[0].set_title("whole range" if i == stars[0] else "")
            row[1].set_title("zoom: where the population weighs" if i == stars[0] else "")

            a = row[2]                    # (x, log Δν), zoomed on the target: smoothed densities, 50 % and 90 % regions
            def target_image(hx, hd, cx0, cd0, c=c, px=px, pd=pd):    # density of the cell holding each pixel
                ex, ed = np.linspace(cx0 - hx, cx0 + hx, 61), np.linspace(cd0 - hd, cd0 + hd, 61)
                cx, cd = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ed[1:] + ed[:-1])
                gx, gd = np.meshgrid(cx, cd, indexing="ij")
                img = cell_density(c, gx.ravel(), (gx - gd).ravel()).reshape(gx.shape)
                img *= np.exp(-0.5 * ((gx - px) / WIDTH_X) ** 2 - 0.5 * ((gd - pd) / WIDTH_D) ** 2)
                return ex, ed, cx, cd, img
            ex, ed, cx, cd, img = target_image(3 * WIDTH_X, 3 * WIDTH_D, px, pd)      # the population's window
            w = img / max(img.sum(), 1e-300)
            gx, gd = np.meshgrid(cx, cd, indexing="ij")
            mx, md = float(np.sum(w * gx)), float(np.sum(w * gd))
            hx = float(np.clip(4 * np.sqrt(np.sum(w * (gx - mx) ** 2)), 0.02, 3 * WIDTH_X))
            hd = float(np.clip(4 * np.sqrt(np.sum(w * (gd - md) ** 2)), 0.02, 3 * WIDTH_D))
            ex, ed, cx, cd, img = target_image(hx, hd, mx, md)          # zoomed onto the target
            img = gaussian_filter(img, 1.0)
            a.contourf(cx, cd, img.T, levels=mass_levels(img, (0.9, 0.5)) + [img.max() * 1.01],
                       colors=["0.85", "0.6"])
            for key, _, colour in DRAW_METHODS:
                z = g[key]["z"]
                h = gaussian_filter(np.histogram2d(z[:, 0], z[:, 0] - z[:, 1], [ex, ed])[0], 3.5)
                inside = np.sum((np.abs(z[:, 0] - mx) < hx) & (np.abs(z[:, 0] - z[:, 1] - md) < hd))
                if inside >= 30:                                       # fewer: rings around single draws
                    a.contour(cx, cd, h.T, levels=mass_levels(h, (0.9, 0.5)), colors=colour, linewidths=[1.4, 2.4])
            a.set(xlim=(ex[0], ex[-1]), ylim=(ed[0], ed[-1]), xlabel=r"$x=\log_{10}\nu_c$",
                  ylabel=r"$\log_{10}\Delta\nu$")
            if i == stars[0]:
                a.set_title("zoom on the target in (x, log Δν)")
        extra = [Patch(facecolor="0.6", label="target (right column): 50 % region"),
                 Patch(facecolor="0.85", label="target (right column): 90 % region")]
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles=handles + extra, labels=labels + [h.get_label() for h in extra], loc="upper center", ncol=3,
                   frameon=False, fontsize=13, bbox_to_anchor=(0.5, 1.06))
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bp04_method_draws.pdf", bbox_inches="tight")
        plt.close(fig)
    return got


def draws_numbers(got: dict) -> dict:
    """Numbers pdw (A54): each star's S/N and each method's effective draws under the population density."""
    word = {0: "Faint", 32: "Bright", 80: "Rich"}
    tag = {"kernels": "Kernels", "flow": "Flow", "guided": "Guided", "hybrid": "Hybrid"}
    out = {}
    for i, g in got.items():
        if i in word:
            out[f"pdw{word[i]}Snr"] = f"{g['snr']:.2f}"
            out |= {f"pdw{word[i]}{tag[k]}": f"{g[k]['ess']:.0f}" for k in tag}
    return out


if __name__ == "__main__" and "--draws" in sys.argv[1:]:
    import study_support as support
    support.replace_numbers("pdw", draws_numbers(draws_figure(refresh="--refresh" in sys.argv[1:])))


def error_figure():
    """bp05, from first principles (A54): how one star's term error becomes an error in the law. Left: a star's term
    against the population's centre, exact and as a method returns it (a constant offset and a tilt); middle: the sum over
    N stars, its peak moved by the stars' mean tilt; right: the statistical error and the random part falling as 1/√N,
    the systematic part flat. A toy: one parameter, Gaussian terms."""
    import matplotlib.pyplot as plt
    import study_support as support
    from misspecification_figures import style
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 13}
    b = np.linspace(-1.5, 1.5, 400)                      # the parameter, in units of one star's statistical error
    with style(), plt.rc_context(big):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        a = axes[0]
        exact = -0.5 * b**2
        a.plot(b, exact, color="k", lw=2.5, label="exact term")
        a.plot(b, exact + 0.6 + 0.25 * b, color="tab:red", lw=2.5, ls="--", label="a method's term")
        a.annotate("", (1.2, -0.72 + 0.6 + 0.3), (1.2, -0.72), arrowprops={"arrowstyle": "<->", "color": "0.4"})
        a.text(1.15, -0.25, "error $\\delta$", color="0.3", ha="right")
        a.set(title="one star", xlabel="exponent $b$ [one star's error]", ylabel="log term [nat]", ylim=(-2.0, 1.0))
        a.legend(loc="lower center", frameon=False)
        a = axes[1]
        n = 10
        a.plot(b, n * (-0.5 * b**2), color="k", lw=2.5, label=f"sum over {n} exact terms")
        a.plot(b, n * (-0.5 * b**2 + 0.25 * b), color="tab:red", lw=2.5, ls="--", label="the method's sum")
        a.axvline(0, color="k", lw=1)
        a.axvline(0.25, color="tab:red", lw=1)
        a.annotate("", (0.25, 2.2), (0.0, 2.2), arrowprops={"arrowstyle": "->", "color": "tab:red", "lw": 2})
        a.text(0.3, 2.0, "$\\Delta b$: the mean tilt", color="tab:red", va="center")
        a.set(title=f"the population fit ({n} stars)", xlabel="exponent $b$ [one star's error]",
              ylabel="summed log term [nat]", ylim=(-19, 3.5))
        a.legend(loc="lower center", frameon=False)
        a = axes[2]
        ns = np.logspace(0, 6, 50)
        a.plot(ns, 1 / np.sqrt(ns), color="k", lw=2.5, label="statistical error")
        a.plot(ns, 0.5 / np.sqrt(ns), color="tab:blue", lw=2.5, ls="--", label="random part (scatter of tilts)")
        a.plot(ns, np.full_like(ns, 0.01), color="tab:red", lw=2.5, ls="--", label="systematic part (mean tilt)")
        a.axvline(1e4, color="0.6", lw=1, ls=":")
        a.text(1.2e4, 0.3, "where the\nsystematic part\nequals the\nstatistical error", fontsize=12, color="0.4")
        a.set(xscale="log", yscale="log", title="error in $b$ against the number of stars", xlabel="stars $N$",
              ylabel="error in $b$ [one star's error]", ylim=(5e-4, 2))
        a.legend(loc="lower left", frameon=False, fontsize=12)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bp05_error_principles.pdf", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__" and "--error-figure" in sys.argv[1:]:
    error_figure()
