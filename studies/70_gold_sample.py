"""
Study 70: the gold sample, simulated T1 stars with nested-sampling references, and every method's arms on them (T1.15
(b), (c), (c′); lab notebook A54, "The gold sample"; PLAN T1.15, WP12 of design/T1_model_simplification.md).

**v2 (2026-11-28): stratified by the number of epochs.** A62 showed that the sampling decides what a star can tell
(the alias forest, the anchors, the template's bias), more than its S/N; v1's selection, by S/N alone with the sky
positions of T1's mix, put 14 of its 128 stars on the rich sampling (lab notebook A54, figure bd04). v2's cells are (number of G epochs, S/N): three
epoch strata, sparse (< 55 G epochs), typical (55–94) and rich (≥ 95), the pool's 893, 2415 and 306 stars in T1's domain,
each split into v1's five S/N strata; 8 stars a cell for sparse and typical, 10 for rich (oversampled): 130 stars,
weighted back to T1's mix afterwards. The pool is v1's (seed 55, 6000 validation draws of the small epoch library's
validation positions: the rich stars come from few sky positions). gold-v1's finished stars, and the finished runs of
its timed-out ones, are reused by the star's identity in the pool (``reuse_strata``: v1's selection), so only the stars
new to v2 are computed (76 copied, 6 with one run left, 48 new: 36 of the 50 rich). The references get 8 h (13 of v1's 128 needed more than 4; a bright star takes up to 3.6 h a run). The template is v1's (c free, s
integrated: A62's proposal keeps both). The analysis by epoch stratum is written when the results come (v1's analysis
below maps studies 55 and 59's stars by S/N stratum).

Study 55's references were the grid itself, refined further: 59 of its 60 stopped on their time limit, not their own
criterion (A44), and the grid integrates (q, s) by nodes where the random arms integrate them exactly, so every arm's
measured error held some of the reference's. The gold sample replaces them with an independent standard (your decision,
2026-11-26): each star's terms by nested sampling (blackjax's nested slice sampling, Yallup, Kroupa & Handley 2026,
arXiv:2601.23252), the same pointwise likelihood the random arms integrate, converged by its own criterion, two
independent runs per star so that the reference states and checks its own error. It is kept apart, and grown by new
runs (the next stars of each stratum's pool), never recomputed.

The stars: the S/N-stratified selection of studies 55 and 59 (seed 55, 6000 validation draws, the strata's pools 1340,
443, 492, 492, 847 stars), 20, 20, 24, 32 and 32 from faint to bright (bright-weighted, where the network misses and the
methods fail; the population's S/N mix weights the strata afterwards). The first 12 of each stratum are studies 55 and
59's 60 stars, so their results are rescored directly. Stages:

  reference  128 tasks (``gold-reference``): two nested-sampling runs per star, 1000 live points, half replaced per
             step by 20 slice moves, the prior the 27 population densities' mixture with 10 % of the box (one run gives
             every density's term); the terms, each run's terms, evidence and dead points. One A100 80 GB, 1 CPU,
             32 GB, 4 h. gold-v0 (2 h) measured 30–80 minutes a run on the faintest stratum (42–102 rows; ≈ 0.7–1.4 ×
             10⁶ likelihoods), so its 102-row star timed out after one run; brighter stars need more iterations. So
             gold-v1: 4 h, each run saved as it finishes (a timed-out task, resubmitted, does only the runs it lacks),
             and gold-v0's finished stars copied, not recomputed (``reuse_run``).
  gold       one task (``gold-summary``): gold.npz and gold.json, the gold sample. 1 CPU, 8 GB, 20 min.
  arms       128 tasks (``grid-refine``), after the reference (your decision: the arms start once the references are
             done): every method of studies 55, 59 and 69 on every star, no grid reference:
               grid, cap5k, settled   study 55's grid arms (≤ 2 × 10⁴ cells, a 5000-cell cap, the settled rule; 10
                                      minutes each at most);
               is<K>, pop<K>          NPE-IS and tilted NPE-IS, K = 256 … 16 384 (study 59);
               hybrid<C>              NPE-seeded grid IS, C = 300, 1000, 3000 cells, 4096 draws (study 59);
               flow<K>, tmpd<K>       the network's flow unguided and guided (S1), K = 256 … 16 384 (A53: S1 the guided one);
               temper1024             T, the corrector (A53), on every star, so that routing can be scored;
             the head: study 59's export of template-head-v0 at 10⁶ steps (method-arms-v0/head/model.eqx, on ceph).
             One A100 80 GB, 1 CPU, 32 GB, 4 h (≈ 30 minutes of grid arms and ≈ 20 of random arms expected; 4 h so that
             no task's limit blocks the summary, which needs every star).
  summary    one task (``grid-summary --terms-only``): every arm's terms, errors, ESS, k̂, likelihoods, seconds.

What it decides: every number of studies 55 and 59 again against the gold references (honesty, random part, bias bound,
cost per stratum, the Pareto plot), first on their 60 stars (do the conclusions survive the new standard?), then on all
128; and the guided sampler's questions (S1, its k̂ as a flag for its own failures, T, the routed estimator: S1, T where
k̂ > 0.7) on the same footing. Figures and numbers
with the analysis (prefix ``gld``).

The analysis, once both summaries are fetched (``data/runs/gold-v1/{gold,summary}``; studies 55 and 59's summaries
for the 60 shared stars): ``python studies/70_gold_sample.py --analyse`` -> figures bd01–bd03, numbers ``gld…``,
data/gold_analysis.json.

Usage (Alexandre submits; blackjax 1.7.1 must be installed in the cluster environment, which needs JAX ≥ 0.9; plan on the
machine that submits; the code committed and pushed first):

    gaia-seismo-jobs plan studies/70_gold_sample.py --machine rusty
    gaia-seismo-jobs submit gold-v2 --context --resources
"""
from __future__ import annotations

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "gold-v2"
REUSE = "gold-v1"                 # its finished stars and runs, found by identity (v1's selection: STRATA, COUNTS)
HEAD = "method-arms-v0/head/model.eqx"
STRATA, COUNTS = "0,0.1,0.3,1,3,1e9", "20,20,24,32,32"           # S/N strata; COUNTS: v1's selection
EPOCHS = "0,55,95,1e9"                                              # G epochs: sparse, typical, rich
CELL_COUNTS = ",".join(["8"] * 10 + ["10"] * 5)                     # (epoch stratum, S/N stratum), e-major
N_STARS = sum(int(v) for v in CELL_COUNTS.split(","))
DRAWS = "256,1024,4096,16384"
SELECTION = {"prior": "t1-v1", "strata": STRATA, "stratum_counts": CELL_COUNTS, "epoch_strata": EPOCHS, "n_draw": 6000, "seed": 55}
REFERENCE = {**SELECTION, "runs": 2, "n_live": 1000, "delete": 0.5, "inner_steps": 20, "alpha": 0.1, "reuse_run": REUSE,
             "reuse_strata": STRATA, "reuse_counts": COUNTS}
ARMS = {**SELECTION, "arms": "grid,cap5k,settled", "max_cells": 20_000, "grid_minutes": 10.0, "no_reference": True,
        "chunk": 16384, "head": HEAD, "head_draws": 512, "head_steps": 32, "is_draws": DRAWS, "pop_draws": DRAWS,
        "pop_pilot": "0,0", "hybrid_cells": "300,1000,3000", "hybrid_draws": 4096, "flow_draws": DRAWS,
        "flow_forms": "none,tmpd", "temper_particles": 1024}
LOCAL_SELECTION = {"prior": "t1-v1", "strata": STRATA, "stratum_counts": ",".join(["1"] * 15), "epoch_strata": EPOCHS, "n_draw": 600,
                   "seed": 55}
LOCAL_REFERENCE = {**LOCAL_SELECTION, "runs": 2, "n_live": 200, "delete": 0.5, "inner_steps": 20, "refits": 0,
                   "offsets_x": "0,0.1", "offsets_d": "0"}
LOCAL_ARMS = {**LOCAL_SELECTION, "arms": "grid", "max_cells": 600, "no_reference": True, "n_q": 3, "n_s": 3,
              "refits": 0, "offsets_x": "0,0.1", "offsets_d": "0", "chunk": 1024, "head": "", "head_draws": 64,
              "head_steps": 8, "is_draws": "256", "pop_draws": "256", "flow_draws": "64", "flow_forms": "none,tmpd",
              "temper_particles": 256, "temper_seed": 256}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:20:00"}


def run(local: bool = False, head: str = "", stars: int = 1) -> Run:
    """``local``: ``stars`` stars, small settings, ``head`` a local template head (the tests train a tiny one)."""
    n = stars if local else N_STARS
    ref_opts = LOCAL_REFERENCE if local else REFERENCE
    arm_opts = {**LOCAL_ARMS, "head": head} if local else ARMS
    res = (lambda hours: {}) if local else (lambda hours: {**GPU, "time": f"{hours:02d}:00:00"})
    return Run(NAME, (
        Stage("reference", "gold-reference", ref_opts, count=n, resources=res(8)),
        Stage("gold", "gold-summary", {"from_stage": "reference", "from_count": n},
              resources={} if local else SUMMARY, depends_on=("reference",)),
        Stage("arms", "grid-refine", arm_opts, count=n, resources=res(4), depends_on=("reference",)),
        Stage("summary", "grid-summary", {"from_stage": "arms", "from_count": n, "terms_only": True},
              resources={} if local else SUMMARY, depends_on=("arms",))),
        description="Study 70: the gold sample (nested-sampling references) and every method's arms on it")


# ---- the analysis (python studies/70_gold_sample.py --analyse) ------------------------------------------------------
OLD_REFERENCE_RUN, OLD_ARMS_RUN = "method-reference-v0", "method-arms-v0"
OLD_PER_STRATUM = 12
GRID_ARMS = ("grid", "cap5k", "settled")
RANDOM_FAMILIES = ("is", "pop", "hybrid", "flow", "tmpd", "temper")
FAMILY = {"is": ("NPE-IS", "tab:purple"), "pop": ("tilted NPE-IS", "tab:green"),
          "hybrid": ("NPE-seeded grid IS", "tab:brown"), "flow": ("NPE flow, unguided", "tab:gray"),
          "tmpd": ("S1: guided NPE-IS (Tweedie)", "tab:orange"), "temper": ("T: tempered", "tab:red"),
          "route": (r"S1, T where $\hat k > 0.7$", "black"), "grid": ("adaptive grid", "tab:blue")}
ROUTE_S1, ROUTE_T, ROUTE_KHAT = "tmpd16384", "temper1024", 0.7
FAIL_PULL = 4.0                 # a star "fails" an arm when its error spreads beyond 4 stated errors over the 27
#                                 densities (3 would call noise a failure in ~7 % of good stars)


def gold_start(counts=COUNTS) -> list[int]:
    """The gold index of each stratum's first star."""
    c = [int(v) for v in counts.split(",")]
    return [int(sum(c[:k])) for k in range(len(c))]


def old_to_gold(star: int, counts=COUNTS) -> int | None:
    """Studies 55 and 59's star number (12 a stratum) to its gold index: v1's (the first 12 of each S/N stratum), then,
    for v2, the v2 star with the same pool identity (``selection_index``), or None if v2 did not pick it."""
    k, j = divmod(int(star), OLD_PER_STRATUM)
    v1 = gold_start(counts)[k] + j
    return v2_index_of(v1, counts)


def _cells():
    snr_edges = [float(x) for x in STRATA.split(",")]
    return snr_edges, [float(x) for x in EPOCHS.split(",")], [int(x) for x in CELL_COUNTS.split(",")]


def v2_pool() -> list[int]:
    """The pool index of each of v2's stars."""
    from gaia_asteroseismology.tasks.grid_refinement import selection_index
    snr_edges, ep_edges, cells = _cells()
    return [selection_index(i, snr_edges, cells, epoch_edges=ep_edges, prior="t1-v1")[0] for i in range(sum(cells))]


def v2_index_of(v1: int, counts=COUNTS) -> int | None:
    """v1's gold star ``v1`` as a v2 index (same pool star), or None."""
    from gaia_asteroseismology.tasks.grid_refinement import selection_index
    q = selection_index(v1, [float(x) for x in STRATA.split(",")], [int(x) for x in counts.split(",")], prior="t1-v1")[0]
    pool = v2_pool()
    return pool.index(q) if q in pool else None


def arm_family(arm: str) -> str:
    return "grid" if arm in GRID_ARMS else arm.rstrip("0123456789")


def arms_of(row) -> list[str]:
    """The arms a summary row holds: the grid's, then the random families in order, each along its knob."""
    import re
    keys = [k for k in row if isinstance(row[k], dict)
            and (k in GRID_ARMS or re.fullmatch(rf"({'|'.join(RANDOM_FAMILIES)})\d+", k))]
    order = {f: i for i, f in enumerate(("grid", *RANDOM_FAMILIES))}
    return sorted(keys, key=lambda k: (order[arm_family(k)], GRID_ARMS.index(k) if k in GRID_ARMS
                                       else int(k[len(arm_family(k)):])))


def load_gold(gold_dir):
    """The gold sample: (terms (stars, M), their standard errors (stars, M), rows). A star's error combines its runs'
    spread and each run's volume-shrinkage spread, over the number of runs."""
    import json
    from pathlib import Path
    gold_dir = Path(gold_dir)
    rows = json.loads((gold_dir / "gold.json").read_text())
    z = np.load(gold_dir / "gold.npz")
    terms, se = [], []
    for i, r in enumerate(rows):
        runs = np.asarray(z[f"{i}/terms_runs"], float)
        sd = np.array([np.asarray(z[f"{i}/run{k}/terms_sd"], float) for k in range(len(runs))])
        between = np.var(runs, axis=0, ddof=1) if len(runs) > 1 else np.zeros(runs.shape[1])
        se.append(np.sqrt((between + np.mean(sd**2, axis=0)) / len(runs)))
        terms.append(np.asarray(z[f"{i}/terms"], float))
    return np.array(terms), np.array(se), rows


def gold_properties(rows, n_draw: int = 6000, seed: int = 55, strata: str = STRATA):
    """v2: each gold star's (ℓ, τ) from its pool star, and the cells' shares: T1's S/N mix (study 71) if computed, else
    the pool's, times each S/N stratum's split over the epoch strata in the pool (A54, "v2")."""
    from gaia_asteroseismology.amortized.domain import observables
    from gaia_asteroseismology.tasks.grid_refinement import selection_pool
    snr_edges, ep_edges, cells = _cells()
    tokens, _, snr, ok, g = selection_pool(n_draw, seed, prior="t1-v1")
    obs = observables(tokens)
    pool = v2_pool()
    props = [{"ell": float(np.log10(obs["L"][pool[int(r["star"])]])),
              "tau": float(np.log10(obs["Teff"][pool[int(r["star"])]]))} for r in rows]
    n_snr, n_ep = len(snr_edges) - 1, len(ep_edges) - 1
    count = np.array([[np.sum(ok & (g >= ep_edges[e]) & (g < ep_edges[e + 1]) & (snr >= snr_edges[k])
                              & (snr < snr_edges[k + 1])) for k in range(n_snr)] for e in range(n_ep)], float)
    snr_share = t1_shares()
    snr_share = count.sum(axis=0) / count.sum() if snr_share is None else np.asarray(snr_share, float)
    shares = (count / count.sum(axis=0, keepdims=True)) * snr_share[None, :]
    return props, shares.ravel() / shares.sum()             # e-major, as the cells


def gold_properties_v1(rows, n_draw: int = 6000, seed: int = 55, strata: str = STRATA):
    """Each gold star's (ℓ, τ) and the strata's shares under the training prior, by redoing the selection's draws
    (``grid_refinement.select_stratified``: stratum and position from the gold rows)."""
    from gaia_asteroseismology.amortized.domain import in_domain, observables
    from gaia_asteroseismology.amortized.stream import draw_stars, stream_rng
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.stars.selection import T1
    from gaia_asteroseismology.tasks.grid_refinement import _library
    edges = [float(v) for v in strata.split(",")]
    toks, _, _ = draw_stars(n_draw, stream_rng(seed, "validation", 0), library=_library(), split="validation",
                            prior=TemplatePrior())
    obs = observables(toks)
    snr = np.array([t.theta[0] / np.median(t.values[:, 1]) for t in toks])
    ok = in_domain(obs, T1)
    counts = [int(np.sum(ok & (snr >= a) & (snr < b))) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    props = []
    for r in rows:
        k, j = int(r["stratum"]), int(r["position"])
        q = np.flatnonzero(ok & (snr >= edges[k]) & (snr < edges[k + 1]))[j]
        props.append({"ell": float(np.log10(obs["L"][q])), "tau": float(np.log10(obs["Teff"][q]))})
    return props, np.array(counts) / sum(counts)


def t1_shares():
    """T1's S/N mix (study 71, from DR3's giants) if it has been computed, else None."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    f = support.DATA / "snr_mix" / "shares.json"
    return np.asarray(json.loads(f.read_text())["shares"], float) if f.exists() else None


def score(deltas, se_arm, se_gold, offsets, strata, props, shares, f_bar, random: bool, n_stars: float = 1e6,
          epsilon: float = 0.1) -> dict:
    """One arm against the gold references, as studies 55 and 59 score it, in units of the budget's per-exponent
    tolerance at ``n_stars``: the random part (the stars' gradients' spread, each stratum weighted by its share); the
    systematic bias measured (the gradients' population mean, its 2-standard-error bound from the stars); for a random
    arm also the −½ se² bias's gradient (study 59's bound); and the honesty of the stated errors, the pulls
    (δ − ⟨δ⟩) / √(se² + se_gold²) over stars and densities. ``deltas``: per star, the arm's term less the gold one (a
    random arm's corrected by +½ se²)."""
    from gaia_asteroseismology.validation import method_error as me
    from gaia_asteroseismology.validation.population_budget import EXPONENTS, budget
    tol = budget(f_bar, n_stars, epsilon)
    ell, tau = np.array([p["ell"] for p in props]), np.array([p["tau"] for p in props])
    w = np.asarray(shares, float) / np.sum(shares)
    g = np.array([me.centre_gradient(offsets, d - d.mean()) for d in deltas])
    grads = me.exponent_gradients(g[:, 0], g[:, 1], ell, tau)
    if random:
        b = np.array([me.centre_gradient(offsets, 0.5 * s**2) for s in se_arm])
        bias = me.exponent_gradients(b[:, 0], b[:, 1], ell, tau)
    pulls = np.concatenate([(d - d.mean()) / np.sqrt(sa**2 + sg**2 + 1e-12)
                            for d, sa, sg in zip(deltas, se_arm, se_gold, strict=True)])
    res = {"pull_sd": float(np.std(pulls)), "pull_within_3": float(np.mean(np.abs(pulls) < 3))}
    for k in EXPONENTS:
        t = tol[k]["tolerance"]
        sd = float(np.sqrt(sum(w[s] * np.var(grads[k][strata == s], ddof=1) for s in range(len(w))
                               if np.sum(strata == s) > 1)))
        m, e = me.stratum_mean(grads[k], strata, shares)
        res[k] = {"random": epsilon * sd / (t * np.sqrt(n_stars)), "measured": epsilon * m / t,
                  "bound": epsilon * (abs(m) + 2 * e) / t}
        if random:
            res[k]["se_bias"] = epsilon * abs(me.stratum_mean(bias[k], strata, shares)[0]) / t
    res["worst_random"] = max(res[k]["random"] for k in EXPONENTS)
    res["worst_bound"] = max(res[k]["bound"] for k in EXPONENTS)
    res["worst_measured"] = max(abs(res[k]["measured"]) for k in EXPONENTS)
    return res


def arm_deltas(z, rows, arm, gold_terms, gold_index):
    """Per star of ``rows``: (δ, the arm's stated se) against the gold terms; ``gold_index`` maps a row to its gold
    star. A random arm's term is corrected by +½ se² (the log's bias); the grid's have no se."""
    deltas, ses = [], []
    for i, r in enumerate(rows):
        t = np.asarray(z[f"{i}/{arm}/terms"], float)
        se = np.asarray(z[f"{i}/{arm}/se"], float) if f"{i}/{arm}/se" in z else np.zeros_like(t)
        deltas.append(t + 0.5 * se**2 - gold_terms[gold_index(r)])
        ses.append(se)
    return deltas, ses


def add_route(z, rows, s1: str = ROUTE_S1, t: str = ROUTE_T, khat: float = ROUTE_KHAT) -> str:
    """The routed estimator as one more arm, ``route``: S1's terms where its k̂ ≤ ``khat``, T's elsewhere; its cost S1's
    on every star plus T's on the flagged ones. Returns its name ("" if either arm is missing)."""
    if not rows or s1 not in rows[0] or t not in rows[0]:
        return ""
    for i, r in enumerate(rows):
        flagged = not (r[s1]["k_hat"] <= khat)                                  # a NaN k̂ is flagged
        src = t if flagged else s1
        z[f"{i}/route/terms"], z[f"{i}/route/se"] = z[f"{i}/{src}/terms"], z[f"{i}/{src}/se"]
        r["route"] = {"seconds": r[s1]["seconds"] + (r[t]["seconds"] if flagged else 0.0), "flagged": flagged,
                      "k_hat": r[s1]["k_hat"], "head_seconds": 0.0}
    return "route"


def arm_seconds(rows, arm) -> np.ndarray:
    """Each star's compiled A100-seconds for an arm: its own time (the arms job warms every shape up first), plus the
    head's sampling for the kernel arms, which share it."""
    return np.array([r[arm]["seconds"] for r in rows], float)


def flag_table(deltas, ses, se_gold, khats, strata, n_strata: int) -> dict:
    """Does S1's k̂ flag its own failures? A failure: the star's error over the densities spreads beyond ``FAIL_PULL``
    of its stated errors. Per stratum and in all: failures, flags, failures flagged, flags that were failures."""
    fail = np.array([np.max(np.abs(d - d.mean()) / np.sqrt(s**2 + g**2 + 1e-12)) > FAIL_PULL
                     for d, s, g in zip(deltas, ses, se_gold, strict=True)])
    flag = ~(np.asarray(khats, float) <= ROUTE_KHAT)
    out = {"all": {"failures": int(fail.sum()), "flags": int(flag.sum()), "caught": int((fail & flag).sum()),
                   "stars": int(len(fail))}}
    for s in range(n_strata):
        m = np.asarray(strata) == s
        out[s] = {"failures": int(fail[m].sum()), "flags": int(flag[m].sum()), "caught": int((fail & flag)[m].sum()),
                  "stars": int(m.sum())}
    return out


def analysis(arms_dir, gold_dir, old_arms_dir=None, old_ref_dir=None, f_bar=None, props=None, shares=None,
             n_stars: float = 1e6, old_map=None) -> dict:
    """Everything the run decides (module docstring), as one dict:

    * ``gold``: the reference's own checks (runs' agreement, convergence, ESS);
    * ``old_reference``: study 55's grid references against the gold ones on the 60 shared stars, scored as an arm
      (how much of studies 55 and 59's measured errors was the reference's);
    * ``rescored``: studies 55 and 59's arms on their 60 stars, against the grid references and against the gold ones;
    * ``arms``: every arm of this run on all 128 stars against the gold references, with the routed estimator;
    * ``flags``: S1's k̂ against its failures.

    ``old_map``: studies 55 and 59's star number to its gold index, or None where gold has no such star (default
    ``old_to_gold``, by identity in the pool)."""
    old_to_gold_ = old_map or old_to_gold
    import json
    from pathlib import Path
    gold_terms, gold_se, gold_rows = load_gold(gold_dir)
    if props is None:
        props, cell_shares = gold_properties(gold_rows)
        shares = cell_shares if shares is None else shares
    strata_gold = np.array([r["stratum"] for r in gold_rows])
    offsets = np.asarray(gold_rows[0]["offsets"], float)
    out = {"shares": np.asarray(shares, float).tolist()}
    spread = np.array([r["spread_max"] for r in gold_rows], float)
    out["gold"] = {"stars": len(gold_rows), "converged": int(sum(all(p["converged"] for p in r["runs"])
                                                                for r in gold_rows)),
                   "spread_median": float(np.nanmedian(spread)), "spread_max": float(np.nanmax(spread)),
                   "se_median": float(np.median(gold_se)),
                   "ess_median": float(np.median([p["ess"] for r in gold_rows for p in r["runs"]])),
                   "evaluations_median": float(np.median([p["evaluations"] for r in gold_rows for p in r["runs"]])),
                   "seconds_median": float(np.median([r["seconds"] for r in gold_rows]))}
    # this run's arms on all the gold stars
    rows = json.loads((Path(arms_dir) / "summary.json").read_text())
    z = dict(np.load(Path(arms_dir) / "grids.npz"))
    route = add_route(z, rows)
    strata = np.array([r["stratum"] for r in rows])
    arm_props = [props[int(r["star"])] for r in rows]
    se_gold_rows = [gold_se[int(r["star"])] for r in rows]
    out["arms"] = {}
    for arm in arms_of(rows[0]) + ([route] if route else []):
        d, se = arm_deltas(z, rows, arm, gold_terms, lambda r: int(r["star"]))
        res = score(d, se, se_gold_rows, offsets, strata, arm_props, shares, f_bar, arm not in GRID_ARMS, n_stars)
        from gaia_asteroseismology.validation import method_error as me
        res["seconds"] = me.stratum_mean(arm_seconds(rows, arm), strata, shares)[0]
        res["gpu_hours"] = res["seconds"] * n_stars / 3600.0
        if arm not in GRID_ARMS:
            res["evaluations"] = float(np.median([r[arm].get("evaluations", np.nan) for r in rows]))
            res["k_hat_bad"] = int(sum(not (r[arm].get("k_hat", np.nan) <= 0.7) for r in rows)) \
                if arm != "route" else int(sum(r["route"]["flagged"] for r in rows))
        out["arms"][arm] = res
    if ROUTE_S1 in rows[0]:
        d, se = arm_deltas(z, rows, ROUTE_S1, gold_terms, lambda r: int(r["star"]))
        out["flags"] = flag_table(d, se, se_gold_rows, [r[ROUTE_S1]["k_hat"] for r in rows], strata, len(shares))
    # the 60 shared stars: the old references and the old arms
    if old_ref_dir is not None and Path(old_ref_dir).exists():
        rows_ref = json.loads((Path(old_ref_dir) / "summary.json").read_text())
        z_ref = dict(np.load(Path(old_ref_dir) / "grids.npz"))
        z_ref = {f"{n}/{k.split('/', 1)[1]}": v for n, (i, r) in enumerate(
            (i, r) for i, r in enumerate(rows_ref) if old_to_gold_(r["star"]) is not None)
            for k, v in z_ref.items() if k.split("/", 1)[0] == str(i)}             # v2 keeps only some of the 60
        rows_ref = [r for r in rows_ref if old_to_gold_(r["star"]) is not None]
        gi = [old_to_gold_(r["star"]) for r in rows_ref]
        strata_old = strata_gold[gi]
        props_old = [props[g] for g in gi]
        se0 = [gold_se[g] for g in gi]
        ref_terms = {r_i: np.asarray(z_ref[f"{r_i}/reference/terms"], float) for r_i in range(len(rows_ref))}
        d = [ref_terms[r_i] - gold_terms[g] for r_i, g in enumerate(gi)]
        out["old_reference"] = score(d, [np.zeros_like(x) for x in d], se0, offsets, strata_old, props_old, shares,
                                     f_bar, False, n_stars)
        out["old_reference"]["offset_by_stratum"] = [float(np.median([np.median(d[i]) for i in np.flatnonzero(
            strata_old == s)])) for s in range(len(shares))]
        from gaia_asteroseismology.validation import method_error as me
        out["old_reference"]["per_star"] = [
            {"stratum": int(strata_old[i]), "offset": float(np.median(d[i])),
             "g_x": me.centre_gradient(offsets, d[i] - d[i].mean())[0]} for i in range(len(d))]
        old = {}
        for arm in GRID_ARMS:
            if f"0/{arm}/terms" not in z_ref:
                continue
            dg = [np.asarray(z_ref[f"{r_i}/{arm}/terms"], float) - gold_terms[g] for r_i, g in enumerate(gi)]
            dr = [np.asarray(z_ref[f"{r_i}/{arm}/terms"], float) - ref_terms[r_i] for r_i in range(len(rows_ref))]
            zeros = [np.zeros_like(x) for x in dg]
            old[arm] = {"gold": score(dg, zeros, se0, offsets, strata_old, props_old, shares, f_bar, False, n_stars),
                        "grid_reference": score(dr, zeros, [np.zeros_like(x) for x in dr], offsets, strata_old,
                                                props_old, shares, f_bar, False, n_stars)}
        if old_arms_dir is not None and Path(old_arms_dir).exists():
            rows_a = json.loads((Path(old_arms_dir) / "summary.json").read_text())
            z_a = dict(np.load(Path(old_arms_dir) / "grids.npz"))
            keep = [i for i, r in enumerate(rows_a) if old_to_gold_(r["star"]) is not None]
            z_a = {f"{keep.index(int(k.split('/', 1)[0]))}/{k.split('/', 1)[1]}": v for k, v in z_a.items()
                   if k.split("/", 1)[0].isdigit() and int(k.split("/", 1)[0]) in keep}
            rows_a = [rows_a[i] for i in keep]
            by_star = {int(r["star"]): r_i for r_i, r in enumerate(rows_ref)}
            ga = [old_to_gold_(r["star"]) for r in rows_a]
            st_a, pr_a, se_a0 = strata_gold[ga], [props[g] for g in ga], [gold_se[g] for g in ga]
            for arm in arms_of(rows_a[0]):
                dg, se = arm_deltas(z_a, rows_a, arm, gold_terms, lambda r: old_to_gold_(r["star"]))
                dr, _ = arm_deltas(z_a, rows_a, arm, {g: ref_terms[by_star[int(r["star"])]]
                                                      for r, g in zip(rows_a, ga, strict=True)},
                                   lambda r: old_to_gold_(r["star"]))
                old[arm] = {"gold": score(dg, se, se_a0, offsets, st_a, pr_a, shares, f_bar, True, n_stars),
                            "grid_reference": score(dr, se, [np.zeros_like(x) for x in dr], offsets, st_a, pr_a,
                                                    shares, f_bar, True, n_stars)}
        out["rescored"] = old
    return out


def macro(arm: str) -> str:
    """An arm's name in a LaTeX macro (no digits): tmpd16384 → TmpdD, hybrid300 → HybridSmall, temper1024 → Temper."""
    fam = arm_family(arm)
    if arm in GRID_ARMS:
        return {"grid": "GridDefault", "cap5k": "GridCap", "settled": "GridSettled"}[arm]
    if fam in ("route", "temper"):
        return fam.capitalize()
    n = int(arm[len(fam):])
    knob = {300: "Small", 1000: "Mid", 3000: "Large"} if fam == "hybrid" else {256: "A", 1024: "B", 4096: "C",
                                                                              16384: "D"}
    return fam.capitalize() + knob.get(n, str(n).translate(str.maketrans("0123456789", "abcdefghij")))


def numbers_of(res) -> dict:
    from gaia_asteroseismology.validation.population_budget import EXPONENTS  # noqa: F401  (the scores' keys)
    g = res["gold"]
    out = {"gldStars": str(g["stars"]), "gldConverged": str(g["converged"]),
           "gldSpreadMedian": f"{g['spread_median']:.3f}", "gldSpreadMax": f"{g['spread_max']:.2f}",
           "gldSeMedian": f"{g['se_median']:.3f}", "gldEss": f"{g['ess_median']:.0f}",
           "gldEvaluations": support_sci(g["evaluations_median"]), "gldMinutes": f"{g['seconds_median'] / 60:.0f}"}
    for arm, r in res.get("arms", {}).items():
        w = f"gld{macro(arm)}"
        out[f"{w}Random"] = f"{r['worst_random']:.2g}"
        out[f"{w}Bound"] = f"{r['worst_bound']:.2g}"
        out[f"{w}Measured"] = f"{r['worst_measured']:.2g}"
        out[f"{w}PullSd"] = f"{r['pull_sd']:.2g}"
        out[f"{w}Hours"] = support_sci(r["gpu_hours"])
        if "k_hat_bad" in r:
            out[f"{w}Flagged"] = str(r["k_hat_bad"])
    if "old_reference" in res:
        o = res["old_reference"]
        out["gldOldRefRandom"] = f"{o['worst_random']:.2g}"
        out["gldOldRefBound"] = f"{o['worst_bound']:.2g}"
        for s, v in enumerate(o["offset_by_stratum"]):
            out[f"gldOldRefOffset{'ABCDE'[s]}"] = f"{v:+.2f}"
    for arm, r in res.get("rescored", {}).items():
        w = f"gldOld{macro(arm)}"
        for ref, tag in (("gold", "Gold"), ("grid_reference", "Grid")):
            out[f"{w}Random{tag}"] = f"{r[ref]['worst_random']:.2g}"
            out[f"{w}Bound{tag}"] = f"{r[ref]['worst_bound']:.2g}"
    for key, f in res.get("flags", {}).items():
        tag = "All" if key == "all" else "ABCDE"[int(key)]
        out[f"gldFlags{tag}"] = f"{f['caught']}/{f['failures']}"
        out[f"gldFlagCount{tag}"] = str(f["flags"])
    return out


def support_sci(x: float) -> str:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    return support.sci(x, 1) if np.isfinite(x) and x > 0 else "--"


def figures(res, figures_dir=None):
    """bd01: study 55's grid references against the gold ones on the 60 shared stars (each star's offset and the
    gradient of the difference in x, by S/N stratum); bd02: the Pareto plot rebuilt on the gold sample (each method's
    random part and the bound on its systematic bias at 10⁶ stars against A100-hours for 10⁶ stars, its knob labelled;
    the routed estimator a star); bd03: studies 55 and 59's arms scored against the grid references and against the
    gold ones (the conclusions' robustness)."""
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    from misspecification_figures import style
    out_dir = Path(figures_dir or support.FIGURES)
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    big = {"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
           "axes.titlesize": 15}
    names = ["$<0.1$", "0.1–0.3", "0.3–1", "1–3", "$>3$"]
    with style(), plt.rc_context(big):
        if "old_reference" in res:
            per = res["old_reference"]["per_star"]
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
            rng = np.random.default_rng(0)
            for p in per:
                x = p["stratum"] + rng.uniform(-0.15, 0.15)
                a1.plot(x, p["offset"], "o", color="tab:blue", ms=7)
                a2.plot(x, p["g_x"], "o", color="tab:blue", ms=7)
            for a, lab in ((a1, "grid reference − gold [nat]"), (a2, r"its gradient in $\log\nu_c$ [nat/dex]")):
                a.axhline(0, color="k", lw=1)
                a.set_xticks(range(len(names)), names)
                a.set(xlabel="S/N stratum", ylabel=lab)
            fig.tight_layout()
            fig.savefig(out_dir / "bd01_gold_vs_grid.pdf", bbox_inches="tight")
            plt.close(fig)
        if res.get("arms"):
            arms = res["arms"]
            fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), sharex=True, sharey=True)
            for a, key, title in zip(axes, ("worst_random", "worst_bound"),
                                     ("Random part", "Systematic bias (bound)"), strict=True):
                a.axhspan(1e-4, 0.1, color="tab:green", alpha=0.12, lw=0)
                a.axhline(0.1, color="tab:green", lw=1.5)
                for fam, (label, colour) in FAMILY.items():
                    ks = [k for k in arms if arm_family(k) == fam]
                    if not ks:
                        continue
                    xs = [max(arms[k]["gpu_hours"], 1e-3) for k in ks]
                    ys = [max(arms[k][key], 1e-4) for k in ks]
                    marker = "*" if fam == "route" else ("s" if fam == "grid" else "o")
                    a.plot(xs, ys, marker + ("" if fam in ("route", "grid") else "-"), color=colour,
                           ms=14 if fam == "route" else 9, lw=2, label=label if a is axes[0] else None)
                    for k, x, y in zip(ks, xs, ys, strict=True):
                        knob = k if fam == "grid" else k[len(fam):]
                        if knob:
                            a.annotate(knob, (x, y), xytext=(4, 5), textcoords="offset points", color=colour,
                                       fontsize=11, rotation=40, rotation_mode="anchor")
                a.set(xscale="log", yscale="log", title=title, xlabel="A100-hours for $10^6$ stars")
                a.xaxis.set_major_formatter(plain)
                a.yaxis.set_major_formatter(plain)
            axes[0].set_ylabel(r"error at $10^6$ stars [$\sigma$]")
            axes[0].legend(frameon=False, loc="lower left")
            fig.tight_layout()
            fig.savefig(out_dir / "bd02_gold_pareto.pdf", bbox_inches="tight")
            plt.close(fig)
        if res.get("rescored"):
            old = res["rescored"]
            fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2))
            for a, key, title in zip(axes, ("worst_random", "worst_bound"), ("Random part", "Systematic bias (bound)"),
                                     strict=True):
                vals = []
                for k, r in old.items():
                    fam = arm_family(k)
                    x, y = max(r["grid_reference"][key], 1e-4), max(r["gold"][key], 1e-4)
                    vals += [x, y]
                    a.plot(x, y, "s" if fam == "grid" else "o", color=FAMILY.get(fam, ("", "k"))[1], ms=8)
                lo, hi = min(vals) / 2, max(vals) * 2
                a.plot([lo, hi], [lo, hi], color="k", lw=1)
                a.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), title=title,
                      xlabel="against the grid reference [$\\sigma$]", ylabel="against the gold [$\\sigma$]")
                a.xaxis.set_major_formatter(plain)
                a.yaxis.set_major_formatter(plain)
            fig.tight_layout()
            fig.savefig(out_dir / "bd03_rescored.pdf", bbox_inches="tight")
            plt.close(fig)


def main():
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    runs = support.DATA / "runs"
    f_bar = np.load(support.DATA / "population_budget" / "stars.npz")["F"].mean(axis=0)
    res = analysis(runs / NAME / "summary", runs / NAME / "gold", runs / OLD_ARMS_RUN / "summary",
                   runs / OLD_REFERENCE_RUN / "summary", f_bar)
    (support.DATA / "gold_analysis.json").write_text(json.dumps(res, indent=1, default=float))
    figures(res)
    support.replace_numbers("gld", numbers_of(res))
    print(json.dumps({k: res[k] for k in ("gold", "shares")}, indent=1))


def design(write_numbers: bool = True) -> dict:
    """bd04: gold-v2's selection (lab notebook A54, "v2: stratified by the number of epochs"): the pool's T1 stars in
    (number of G epochs, S/N), the fifteen cells, v1's and v2's stars; the share of each epoch stratum in the pool, in v1
    and in v2; numbers gdv…: the pool and the picks per cell."""
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support

    from gaia_asteroseismology.tasks.grid_refinement import selection_index, selection_pool
    snr_edges = [float(x) for x in STRATA.split(",")]
    ep_edges = [float(x) for x in EPOCHS.split(",")]
    v1_counts = [int(x) for x in COUNTS.split(",")]
    v2_counts = [int(x) for x in CELL_COUNTS.split(",")]
    _, _, snr, ok, g = selection_pool(6000, 55, prior="t1-v1")
    v1 = np.array([selection_index(i, snr_edges, v1_counts, prior="t1-v1")[0] for i in range(sum(v1_counts))])
    v2 = np.array([selection_index(i, snr_edges, v2_counts, epoch_edges=ep_edges, prior="t1-v1")[0] for i in range(sum(v2_counts))])
    e_of = np.digitize(g, ep_edges[1:-1])                        # 0 sparse, 1 typical, 2 rich
    s_of = np.digitize(snr, snr_edges[1:-1])
    epoch_names, snr_names = ("Sparse", "Typical", "Rich"), ("Faint", "Low", "Mid", "High", "Bright")
    shares = {"pool": [np.mean(e_of[ok] == e) for e in range(3)], "v1": [np.mean(e_of[v1] == e) for e in range(3)],
              "v2": [np.mean(e_of[v2] == e) for e in range(3)]}
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 13}
    with plt.rc_context(big):
        fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [2.2, 1]})
        a0.scatter(g[ok], snr[ok], s=4, color="0.8", lw=0, rasterized=True, label="pool (T1's domain)")
        a0.scatter(g[v1], snr[v1], s=40, facecolor="none", edgecolor="tab:orange", lw=1.3, label="v1 (by S/N)")
        a0.scatter(g[v2], snr[v2], s=14, color="tab:blue", label="v2 (by epochs and S/N)")
        for x in ep_edges[1:-1]:
            a0.axvline(x, color="k", lw=1.2)
        for y in snr_edges[1:-1]:
            a0.axhline(y, color="k", lw=0.8, ls=":")
        for e, name in enumerate(("sparse", "typical", "rich")):
            lo, hi = max(ep_edges[e], g[ok].min()), min(ep_edges[e + 1], g[ok].max())
            a0.text((lo + hi) / 2, 60, name, ha="center", fontsize=15)
        a0.set(xlabel="number of G epochs", ylabel="S/N", yscale="log", ylim=(0.01, 100))
        a0.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, markerscale=1.5,
                  columnspacing=1.0, handletextpad=0.3)
        x = np.arange(3)
        for k, (key, col, lab) in enumerate((("pool", "0.6", "pool"), ("v1", "tab:orange", "v1"),
                                             ("v2", "tab:blue", "v2"))):
            a1.bar(x + (k - 1) * 0.27, 100 * np.array(shares[key]), width=0.27, color=col, label=lab)
        a1.set(xticks=x, xticklabels=["sparse", "typical", "rich"], ylabel="share of stars [%]")
        a1.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bd04_gold_v2_design.pdf", bbox_inches="tight")
        plt.close(fig)
    out = {"gdvPool": str(int(ok.sum())), "gdvVOne": str(v1.size), "gdvVTwo": str(v2.size)}
    for e, en in enumerate(epoch_names):
        out[f"gdv{en}Pool"] = str(int(np.sum(ok & (e_of == e))))
        out[f"gdv{en}VOne"] = str(int(np.sum(e_of[v1] == e)))
        out[f"gdv{en}VTwo"] = str(int(np.sum(e_of[v2] == e)))
        out[f"gdv{en}Share"] = f"{100 * shares['pool'][e]:.0f}"
        out[f"gdv{en}ShareVOne"] = f"{100 * shares['v1'][e]:.0f}"
        out[f"gdv{en}ShareVTwo"] = f"{100 * shares['v2'][e]:.0f}"
        for k, sn in enumerate(snr_names):
            out[f"gdv{en}{sn}Pool"] = str(int(np.sum(ok & (e_of == e) & (s_of == k))))
            out[f"gdv{en}{sn}Pick"] = str(int(np.sum((e_of[v2] == e) & (s_of[v2] == k))))
    out["gdvShared"] = str(len(set(v1.tolist()) & set(v2.tolist())))
    if write_numbers:
        support.replace_numbers("gdv", out)
    print(out)
    return out


def kept_references(write_numbers: bool = True) -> dict:
    """gold-v2's references kept when the run was cancelled (2026-11-28; A54, "What was kept"): the finished stars in
    ``data/runs/gold-v2/reference``, their v2 cells (from their index: a copied star's meta keeps v1's stratum), the two
    runs' agreement (pulls centred per star, since a constant per star cancels in the scoring) and the runs' cost."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    return _kept(support, json, write_numbers)


def _kept(support, json, write_numbers: bool = True) -> dict:
    counts = [int(x) for x in CELL_COUNTS.split(",")]
    starts = np.cumsum([0] + counts)
    folder = support.DATA / "runs" / NAME / "reference"
    rows = []
    for f in sorted(folder.glob("star_[0-9][0-9][0-9].npz")):
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            runs = np.asarray(z["terms_runs"], float)
            sd = np.array([np.asarray(z[f"run{k}/terms_sd"], float) for k in range(len(runs))])
        i = int(meta["index"])
        pull = (runs[0] - runs[1]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2)
        pull -= pull.mean()
        rows.append({"cell": int(np.searchsorted(starts, i, side="right") - 1), "copied": bool(meta.get("copied_from")),
                     "pull_sd": float(np.std(pull)), "pull_max": float(np.max(np.abs(pull))),
                     "minutes": float(np.mean([p.get("seconds", np.nan) for p in meta["runs"]])) / 60})
    cell = np.array([r["cell"] for r in rows])
    ep = cell // 5
    new = np.array([not r["copied"] for r in rows])
    minutes = np.array([r["minutes"] for r in rows])
    out = {"gdkStars": str(len(rows)), "gdkCopied": str(int((~new).sum())), "gdkNew": str(int(new.sum())),
           "gdkPullSd": f"{np.median([r['pull_sd'] for r in rows]):.2f}",
           "gdkPullSdHigh": f"{np.percentile([r['pull_sd'] for r in rows], 90):.2f}",
           "gdkOverFour": str(sum(r["pull_max"] > 4 for r in rows))}
    for e, name in enumerate(("Sparse", "Typical", "Rich")):
        out[f"gdk{name}"] = str(int(np.sum(ep == e)))
        m = minutes[new & (ep == e)]
        out[f"gdk{name}Minutes"] = f"{np.median(m):.0f}" if m.size else "--"
    if write_numbers:
        support.replace_numbers("gdk", out)
    print(out)
    return out


if __name__ == "__main__" and "--kept" in __import__("sys").argv:
    kept_references()
if __name__ == "__main__" and "--analyse" in __import__("sys").argv:
    main()
if __name__ == "__main__" and "--design" in __import__("sys").argv:
    design()
