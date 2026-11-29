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
        Tweedie-guided (A53), along K, one curve each per checkpoint, paler for earlier ones: guiding against not, and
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
        out[(bool(meta.get("lsp", False)), star)] = {"terms": terms, "se": se,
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
    _, _, snr, ok, g = selection_pool(n_draw, seed)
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
    *((f"NPE-IS, {c / 1e6:g}M steps", "tab:purple", [(f"{k}", f"checkpoint-curve-v0/arms-{c}", f"is{k}")
                                                    for k in (1024, 4096, 16384)]) for c in CHECKPOINTS),
    *((f"S1, {c / 1e6:g}M steps", "tab:blue", [(f"{k}", f"checkpoint-curve-v0/arms-{c}", f"tmpd{k}")
                                              for k in (1024, 4096)]) for c in CHECKPOINTS),
    ("grid", "k", [(f"{n} cells", f"route-curves-v0/grid-{n}", "lsp") for n in (1000, 2000, 5000, 20000)]),
    ("nested sampling", "tab:orange", [(f"{n} live", f"route-curves-v0/ns-{n}", "ns") for n in (100, 250, 500)]),
)
POINTS = (("unguided flow", "tab:cyan", "production-arms-v0/production", "flow16384"),
          ("T", "tab:red", "production-arms-v0/production", "temper1024"),
          ("control (no LSP head)", "tab:gray", "production-arms-v0/control", "is4096"))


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
    for c in sorted(set(cells)):
        sel = [i for i, v in enumerate(cells) if v == c]
        if len(sel) < 2:
            continue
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
    family_label = {"NPE-IS": "NPE-IS (unguided), by checkpoint", "S1": "S1 (guided), by checkpoint"}
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    suffix = tag + ("_draft" if draft else "")
    big = {"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12}
    with style(), plt.rc_context(big):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), sharex=True, sharey=True)
        ref_hours = res["reference"]["seconds"] * 1e6 / 3600
        for a, key, title in zip(axes, ("random", "bound"), ("Random part", "Systematic bias (upper bound)"),
                                 strict=True):
            a.axhspan(1e-4, 0.1, color="tab:green", alpha=0.12, lw=0)
            a.axhline(0.1, color="tab:green", lw=1.5)
            a.text(0.03, 0.085, "within budget", transform=a.get_yaxis_transform(), va="top", fontsize=13,
                   color="tab:green")
            a.axvline(ref_hours, color="k", ls="--", lw=1.5)
            a.text(ref_hours, 0.97, "reference\n(nested sampling,\n2 runs) ", transform=a.get_xaxis_transform(),
                   va="top", ha="right", fontsize=12)
            if draft:
                a.text(0.5, 0.5, "FAKE DATA", transform=a.transAxes, ha="center", va="center", fontsize=40,
                       color="0.85", rotation=20, zorder=0)
            for name, knobs in res["curves"].items():
                xs = [k[1]["all"]["hours_1e6"] for k in knobs]
                ys = [k[1]["all"][key] for k in knobs]
                alpha = ckpt_alpha.get(name, 1.0)
                show = family(name) is not None and alpha < 1.0
                a.plot(xs, ys, "o-" if name != "grid" else "s-", color=colour[name], alpha=alpha, ms=8, lw=2,
                       label=None if (a is not axes[0] or show) else family_label.get(family(name), name))
                if not show:
                    below = name == "nested sampling"                     # the grid's labels above, these below
                    for (label, _), x, y in zip(knobs, xs, ys, strict=True):
                        a.annotate(label, (x, y), xytext=(-4, -14) if below else (5, 6), textcoords="offset points",
                                   fontsize=11, color=colour[name], ha="right" if below else "left")
            for name, p in res["points"].items():
                a.plot(p["all"]["hours_1e6"], p["all"][key], "D", color=colour[name], ms=10, mec="k",
                       label=name if a is axes[0] else None)
            a.set_title(title, fontsize=16)
            a.set(xscale="log", yscale="log", ylim=(0.05, 5000), xlabel=r"A100-hours for $10^6$ stars")
            for ax in (a.xaxis, a.yaxis):
                ax.set_major_formatter(plain)
                ax.set_minor_formatter(NullFormatter())
        axes[0].set_ylabel(r"Bias in an exponent, $|\Delta b|/\sigma_b$")
        axes[0].text(0.03, 0.97, "paler: earlier checkpoints", transform=axes[0].transAxes, fontsize=12,
                     va="top")
        fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 1.13))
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
                x, yb, yr = map(np.array, zip(*pts, strict=True))
                a.plot(x, yb, "-", color=colour[name], lw=1.8)
                a.scatter(x, yb, s=[20 + 25 * i for i in range(len(x))], color=colour[name], zorder=3,
                          label=(f"{family(name)} (final head)" if family(name) else name) if c == 0 else None)
                a.scatter(x, yr, s=[20 + 25 * i for i in range(len(x))], facecolors="none", edgecolors=colour[name],
                          zorder=3)
            for name, p in res["points"].items():
                if c in p["cells"]:
                    a.plot(p["cells"][c]["seconds"], p["cells"][c]["bound"], "D", color=colour[name], ms=7, mec="k",
                           label=name if c == 0 else None)
            ref_cell = res["reference"]["cells"].get(c, res["reference"]["cells"].get(str(c)))
            if ref_cell:                                              # the reference's own cost in this cell
                a.axvline(ref_cell["seconds"], color="k", ls="--", lw=1.2)
            a.set(xscale="log", yscale="log", ylim=(0.01, 300))
            for ax in (a.xaxis, a.yaxis):
                ax.set_major_formatter(plain)
                ax.set_minor_formatter(NullFormatter())
            if c % 5 == 0:
                a.set_ylabel(f"{epoch_names[c // 5]} epochs\n" + r"$|\Delta b|/\sigma_b$", fontsize=14)
            if c // 5 == 2:
                a.set_xlabel("A100-seconds a star", fontsize=13)
        fig.legend(loc="upper center", ncol=6, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 1.04))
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
if __name__ == "__main__" and "--score" in sys.argv[1:]:
    main([a for a in sys.argv[sys.argv.index("--score") + 1:] if not a.startswith("--")])
