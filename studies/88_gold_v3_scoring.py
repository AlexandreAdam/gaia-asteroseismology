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

Writes ``data/gold_v3_scores.json``. No numbers or figures until the references and arms are in.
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
    """{(lsp, star index): {"terms", "se", "cell", "role", "snr"}} from every reference folder present; a star without a
    finished reference (``star_<i>.npz``) is absent. ``counts_lsp``: gold-v3 (b)'s cell counts (its selection)."""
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
            out[(lsp, i)] = {"terms": terms, "se": se, "cell": cell, "snr": float(meta["snr"]),
                             "role": meta.get("lsp_role", "none" if not lsp else "physical")}
    return out


def load_arm(folder: Path, arm: str) -> dict:
    """{(lsp, star index): {"terms", "se", "k_hat", "seconds"}} from a stage's star files (``lsp`` from each star's
    meta: the selection it was run on)."""
    out = {}
    for f in sorted(folder.glob("star_[0-9][0-9][0-9].npz")):
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            if f"{arm}/terms" not in z.files:
                continue
            rows = meta.get("arms", meta)
            row = rows.get(arm, {})
            out[(bool(meta.get("lsp", False)), int(meta["index"]))] = {"terms": np.asarray(z[f"{arm}/terms"], float),
                                              "se": np.asarray(z[f"{arm}/se"], float),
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


def main(specs):
    import study_support as support
    runs = support.DATA / "runs"
    refs = load_references(runs)
    weights = cell_weights()
    out = {}
    for spec in specs:
        path, _, arm = spec.partition(":")
        run, stage = path.split("/")
        out[spec] = score(load_arm(runs / run / stage, arm or "is4096"), refs, weights)
    (support.DATA / "gold_v3_scores.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        print(k, v["weighted"])


if __name__ == "__main__" and "--score" in sys.argv[1:]:
    main([a for a in sys.argv[sys.argv.index("--score") + 1:] if not a.startswith("--")])
