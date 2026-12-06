"""
Study 59: T1.15 (c)'s random arms on study 55's stars, against study 55's references, each traced along its own knob
(lab notebook A44; PLAN T1.15).

Study 55 found the grid's error deterministic and unboundable by averaging (A44, "The grid's arms against the budget").
The arms here are random by construction: each star's term is an importance-sampling estimate of the same integral the
reference computes (``amortized.importance_terms``: the grid's own pointwise likelihood, the amplitude by Laplace), so
its error has no systematic bias beyond the log's −½ se² bias, which each star's draws measure and the analysis removes.
The proposal comes from study 58's template head (``template-head-v0``) at ``HEAD_STEP`` = 10⁶ steps, exported while
its training goes on to 4 × 10⁶ (the checkpoint must exist: about 18 h into the training).

The stars: study 55's 60 (12 in each S/N stratum, the same light curves and seeds), no reference rerun (study 55's
``method-reference-v0`` summary is read for it). Per star (``grid-refine``, no grid arm, no reference):

  head       512 draws from the NPE, the template head (Heun, 32 steps), shared by every arm of the star;
  is<K>      NPE-IS: the NPE's kernels in (ν_c, Δν, Q, s) as proposal, K = 256, 1024, 4096, 16 384 draws;
  pop<K>     tilted NPE-IS: the same kernels tilted by a pilot population density (your request, 2026-11-24, after Essick & Farr 2022,
             arXiv:2204.00461: the precision these sums need grows with how far the population is from the interim
             prior): each Gaussian kernel times the population's Gaussian in (log ν_c, log Δν), with the untilted
             kernels (30 %) and the box (10 %) as defence, the same K; the pilot is the simulated population's centre
             (o_x = o_d = 0: a pilot fit's best case; the other densities, up to 0.3 dex off, show what a wrong pilot
             costs, from the same draws);
  hybrid<C>  NPE-seeded grid IS: a grid of at most C = 300, 1000, 3000 cells seeded by the head, its cells the proposal in (ν_c, Δν),
             4096 draws;
  w<σ>       NPE (EMA σ): the averaging width swept (your request, 2026-11-24; study 39 swept it for the one-mode head, A32: 0.02–0.07
             equivalent there): the head's post-hoc average of relative width σ = 0.02, 0.03, 0.05, 0.07, 0.10, 0.15 at
             10⁶ steps, its own 512 draws, importance sampling with 4096: the efficiency and the random part against σ.

  head     one task (``export-head``): template-head-v0's checkpoint at 10⁶ steps as head/model.eqx, and its post-hoc
           averages of the six widths as head/model_<σ>.eqx (~23 MB each; each width's profile error recorded).
           1 CPU, 8 GB, 15 min.
  grid     60 tasks, after head, one A100 80 GB, 1 CPU, 32 GB, 1 h (≈ 10 minutes expected: the 16 384-draw arm a few seconds, the
           3000-cell hybrid a few minutes); star_<i>.npz (≲ 1 MB each).
  summary  one task (``grid-summary --terms-only``): terms, standard errors, ESS, k̂ per arm: fetched.

What it decides, with study 54's budget (ε = 0.1, N = 10⁶): for each arm and knob, (1) whether its stated errors are
honest (δ/se against N(0, 1) over the stars and densities, δ the arm's term less the reference's); (2) its random part
at 10⁶ stars, which 60 stars measure; (3) the bound on the systematic bias, from the −½ se² bias left after correction; (4) its
cost. Each method becomes a curve on the Pareto plot (bias against A100-hours for 10⁶ stars), with study 55's grid
arms beside them; and the averaging width that makes the head the best proposal. Figures bb01 (the Pareto plot), bb02
(calibration), bb03 (efficiency against the averaging width); numbers ``mar…``.

Usage (Alexandre submits once template-head-v0 has passed 10⁶ steps; plan on the machine that submits):

    gaia-seismo-jobs plan studies/59_method_arms.py --machine rusty
    gaia-seismo-jobs submit method-arms-v0 --context --resources
"""
from __future__ import annotations

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "method-arms-v0"
REFERENCE_RUN = "method-reference-v0"
HEAD_RUN, HEAD_STEP = "template-head-v0/train/model_00", 1_000_000
HEAD = f"{NAME}/head/model.eqx"
WIDTHS = "0.02,0.03,0.05,0.07,0.1,0.15"
IS_DRAWS, HYBRID_CELLS, HYBRID_DRAWS = "256,1024,4096,16384", "300,1000,3000", 4096
POP_DRAWS = IS_DRAWS
N_STARS = 60
OPTIONS = {"prior": "t1-v1", "strata": "0,0.1,0.3,1,3,1e9", "per_stratum": 12, "n_draw": 6000, "seed": 55, "arms": "",
           "no_reference": True, "max_cells": 20_000, "grid_minutes": 10.0, "chunk": 16384, "head": HEAD,
           "head_draws": 512, "head_steps": 32, "is_draws": IS_DRAWS, "pop_draws": POP_DRAWS, "pop_pilot": "0,0",
           "hybrid_cells": HYBRID_CELLS, "hybrid_draws": HYBRID_DRAWS, "head_widths": WIDTHS, "width_draws": 4096}
LOCAL = {"prior": "t1-v1", "strata": "0,0.1,0.3,1,3,1e9", "per_stratum": 1, "stars": "4", "n_draw": 600, "seed": 55, "arms": "",
         "no_reference": True, "n_q": 3, "n_s": 3, "refits": 0, "max_cells": 600, "offsets_x": "0", "offsets_d": "0",
         "chunk": 1024, "head": "", "head_draws": 64, "head_steps": 8, "is_draws": "256", "pop_draws": "256",
         "hybrid_cells": "100", "hybrid_draws": 256, "guided_draws": "256", "flow_draws": "64",
         "flow_forms": "none,tmpd"}
GPU = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
       "time": "01:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
SUMMARY = {"cpus_per_task": 1, "mem": "8G", "time": "00:20:00"}
EXPORT = {"cpus_per_task": 1, "mem": "8G", "time": "00:15:00"}
ARM_GROUPS = (("is", "importance sampling", "tab:purple"), ("pop", "population-informed", "tab:green"),
              ("guided", "guided", "tab:red"), ("tmpd", "Tweedie", "tab:orange"), ("flow", "flow", "tab:gray"),
              ("hybrid", "hybrid", "tab:brown"))


def run(local: bool = False, head: str = "") -> Run:
    """``head``: a local template head for ``local`` (the tests train a tiny one)."""
    n = 1 if local else N_STARS
    opts = {**LOCAL, "head": head} if local else OPTIONS
    stages = () if local else (Stage("head", "export-head", {"model_dir": HEAD_RUN, "step": HEAD_STEP,
                                                                  "sigma_rels": WIDTHS},
                                     resources=EXPORT),)
    stages += (Stage("grid", "grid-refine", opts, count=n, resources={} if local else GPU,
                     depends_on=() if local else ("head",)),
              Stage("summary", "grid-summary", {"from_stage": "grid", "from_count": n, "terms_only": True},
                    resources={} if local else SUMMARY, depends_on=("grid",)))
    return Run(NAME, stages, description="Study 59: T1.15 (c)'s random arms (importance sampling, hybrid) on study 55's "
               "stars")


def arm_names(row) -> list[str]:
    """The random arms a summary row holds, in knob order within each group."""
    import re
    names = [k for k in row if re.fullmatch(r"(is|pop|guided|hybrid|flow|tmpd|noised|dps|matched)\d+|w[\d.]+", k)]
    return sorted(names, key=lambda k: (re.match(r"[a-z]+", k).group(), float(re.search(r"[\d.]+", k).group())))


DISPLAY = {"is": "NPE-IS", "pop": "tilted NPE-IS", "guided": "guided NPE-IS (kernels)", "hybrid": "NPE-seeded grid IS",
           "flow": "NPE-IS (flow density)", "tmpd": "guided NPE-IS (Tweedie)", "noised": "guided NPE-IS (convolved)",
           "dps": "guided NPE-IS (DPS)", "matched": "guided NPE-IS (matched, control)"}


def display_name(arm: str) -> str:
    """An arm's key (``is4096``, ``pop256``, ``hybrid300``, ``w0.05``) as the method's name and knob in the figures."""
    if arm.startswith("w"):
        return f"NPE (EMA {arm[1:]})"
    prefix = arm.rstrip("0123456789")
    return f"{DISPLAY[prefix]}, {arm[len(prefix):]}" + (" cells" if prefix == "hybrid" else "")


def steady_seconds(rows, arm, strata, shares) -> float:
    """An arm's A100-seconds per star once compiled. A task's recorded times include compilation: the head's first
    sampling (``head_seconds``, ~1 min, charged to the is, pop and hybrid arms) and one compilation per new batch shape,
    which falls on the first arm of each draw count K (the is<K> arms, ~50 s each). The pop<K> arm runs later at the
    same K, compiled: its time less the head's is the steady cost of K draws (the is<K> arm's too), plus the head's
    steady sampling (the width arms' own, ~0.2 s)."""
    from gaia_asteroseismology.validation import method_error as me
    head = float(np.median([r[k]["head_seconds"] for r in rows for k in r if k.startswith("w") and isinstance(r[k], dict)]))
    if arm.startswith("w"):
        return me.stratum_mean([r[arm]["seconds"] for r in rows], strata, shares)[0]
    source = "pop" + arm[2:] if arm.startswith("is") and ("pop" + arm[2:]) in rows[0] else arm
    return me.stratum_mean([r[source]["seconds"] - r[source]["head_seconds"] + head for r in rows], strata, shares)[0]


def head_offsets(z, rows, z_ref, rows_ref):
    """Per star: the reference posterior's median and half 16–84 width in x = log₁₀ ν_c (from its coarse map), the
    head's draws' median and half width, and their offset [dex]."""
    by_star = {int(r["star"]): i for i, r in enumerate(rows_ref)}
    x_range = rows[0]["x_range"]
    out = []
    for i, r in enumerate(rows):
        c = np.asarray(z_ref[f"{by_star[int(r['star'])]}/reference/coarse"], float)
        edges = np.linspace(x_range[0], x_range[1], c.shape[0] + 1)
        m = np.logaddexp.reduce(c, axis=1)
        cdf = np.cumsum(np.exp(m - m.max()) / np.exp(m - m.max()).sum())
        rq = np.interp([0.16, 0.5, 0.84], cdf, (edges[:-1] + edges[1:]) / 2)
        hq = np.percentile(np.asarray(z[f"{i}/head/z"])[:, 0], [16, 50, 84])
        out.append({"star": int(r["star"]), "stratum": int(r["stratum"]), "snr": float(r["snr"]), "ref": rq[1],
                    "ref_sd": (rq[2] - rq[0]) / 2, "head": hq[1], "head_sd": (hq[2] - hq[0]) / 2,
                    "offset": hq[1] - rq[1]})
    return out


def analyse(z, rows, z_ref, rows_ref, props, shares, f_bar, n_stars: float = 1e6, epsilon: float = 0.1):
    """Per arm (module docstring): calibration of δ/se, the random part at ``n_stars``, the bound on the systematic bias from the
    −½ se² bias, the cost. δ uses the bias-corrected term log Î + ½ se²."""
    import numpy as np

    from gaia_asteroseismology.validation import method_error as me
    from gaia_asteroseismology.validation.population_budget import EXPONENTS, budget
    tol = budget(f_bar, n_stars, epsilon)
    by_star = {int(r["star"]): i for i, r in enumerate(rows_ref)}
    ref_index = [by_star[int(r["star"])] for r in rows]
    offsets = np.asarray(rows[0]["offsets"], float)
    strata = np.array([r["stratum"] for r in rows])
    ell = np.array([p["ell"] for p in props])
    tau = np.array([p["tau"] for p in props])
    w = np.asarray(shares, float) / np.sum(shares)
    out = {}
    for arm in arm_names(rows[0]):
        gx, gd, bx, bd, zs = (np.zeros(len(rows)) for _ in range(5))
        pulls = []
        for i, j in enumerate(ref_index):
            se = np.asarray(z[f"{i}/{arm}/se"], float)
            d = np.asarray(z[f"{i}/{arm}/terms"], float) + 0.5 * se**2 - np.asarray(z_ref[f"{j}/reference/terms"], float)
            gx[i], gd[i] = me.centre_gradient(offsets, d - d.mean())
            bx[i], bd[i] = me.centre_gradient(offsets, 0.5 * se**2)           # the uncorrected bias's gradient
            pulls.append((d - d.mean()) / np.sqrt(se**2 + np.mean(se**2) / len(se)))
            zs[i] = np.max(se)
        grads, bias = me.exponent_gradients(gx, gd, ell, tau), me.exponent_gradients(bx, bd, ell, tau)
        res = {"seconds": me.stratum_mean([r[arm]["seconds"] for r in rows], strata, shares)[0],
               "ess": float(np.median([r[arm]["ess"] for r in rows])),
               "k_hat": float(np.median([r[arm]["k_hat"] for r in rows])),
               "k_hat_bad": int(sum(r[arm]["k_hat"] > 0.7 for r in rows)), "se_max": float(np.median(zs))}
        pull = np.concatenate(pulls)
        res["pull_sd"] = float(np.std(pull))
        res["pull_within_3"] = float(np.mean(np.abs(pull) < 3))
        for k in EXPONENTS:
            sd = float(np.sqrt(sum(w[s] * np.var(grads[k][strata == s], ddof=1) for s in range(len(shares))
                                   if np.sum(strata == s) > 1)))
            t = tol[k]["tolerance"]
            m_bias = abs(me.stratum_mean(bias[k], strata, shares)[0])
            res[k] = {"random_over_sigma": epsilon * sd / (t * np.sqrt(n_stars)),
                      "bias_bound_over_sigma": epsilon * m_bias / t, "tolerance": t}
        res["gpu_hours"] = res["seconds"] * n_stars / 3600.0
        res["steady_seconds"] = steady_seconds(rows, arm, strata, shares)
        res["steady_gpu_hours"] = res["steady_seconds"] * n_stars / 3600.0
        res["worst_random_over_sigma"] = max(res[k]["random_over_sigma"] for k in EXPONENTS)
        res["worst_bias_bound_over_sigma"] = max(res[k]["bias_bound_over_sigma"] for k in EXPONENTS)
        out[arm] = res
    return out


GRID_ROUTES = ("cap5k", "settled")      # study 55's fair grid arms (the defaults' arm ran first and paid the compilation)


def stratum_parts(z, rows, z_ref, rows_ref, props, shares, f_bar, n_stars: float = 1e6, epsilon: float = 0.1):
    """Each method's error and cost per S/N stratum s, so that strata can be combined (``routes``). Per method, stratum
    and exponent k: the random part's share r[s, k] = ε √(w_s var_s(∂δ/∂k)) / (t_k √N) (they add in quadrature to the
    method's random part), the systematic part as a mean m[s, k] and a standard error e[s, k] in units of the budget's
    tolerance (ε/t_k): for the NPE-IS methods m_s = w_s ⟨∂(½se²)/∂k⟩_s, the −½se² bias, their only systematic error by
    construction, e_s = 0; for the grid m_s = w_s ⟨∂δ/∂k⟩_s and e_s = w_s sd_s/√n_s, its 2σ bound from the stars. A
    combination's bound is |Σ_s m_s| + 2 √(Σ_s e_s²): for one method alone, the same as ``analyse`` and study 55. And
    the cost c[s]: A100-seconds a star, compiled. Returns {method key: {"r", "m", "e", "c"}}, w the strata's shares."""
    from gaia_asteroseismology.validation import method_error as me
    from gaia_asteroseismology.validation.population_budget import EXPONENTS, budget
    tol = budget(f_bar, n_stars, epsilon)
    scale = np.array([epsilon / tol[k]["tolerance"] for k in EXPONENTS])
    w = np.asarray(shares, float) / np.sum(shares)
    by_star = {int(r["star"]): i for i, r in enumerate(rows_ref)}
    ref = [by_star[int(r["star"])] for r in rows]
    offsets = np.asarray(rows[0]["offsets"], float)
    strata = np.array([r["stratum"] for r in rows])
    ell, tau = np.array([p["ell"] for p in props]), np.array([p["tau"] for p in props])
    head = float(np.median([r[k]["head_seconds"] for r in rows for k in r if k.startswith("w") and isinstance(r[k], dict)]))
    n_s = len(shares)

    def gradients(deltas):
        g = np.array([me.centre_gradient(offsets, d - d.mean()) for d in deltas])
        grads = me.exponent_gradients(g[:, 0], g[:, 1], ell, tau)
        return np.stack([grads[k] for k in EXPONENTS], axis=-1)               # (stars, 4)

    def parts(err_grads, sys_grads, sys_is_bound, seconds):
        r, m, e, c = (np.zeros((n_s, 4)), np.zeros((n_s, 4)), np.zeros((n_s, 4)), np.zeros(n_s))
        for k in range(n_s):
            sel = strata == k
            r[k] = scale * np.sqrt(w[k] * np.var(err_grads[sel], axis=0, ddof=1)) / np.sqrt(n_stars)
            m[k] = scale * w[k] * sys_grads[sel].mean(axis=0)
            if sys_is_bound:
                e[k] = scale * w[k] * np.std(sys_grads[sel], axis=0, ddof=1) / np.sqrt(sel.sum())
            c[k] = np.mean(np.asarray(seconds)[sel])
        return {"r": r, "m": m, "e": e, "c": c}

    out = {}
    for arm in arm_names(rows[0]):
        se = [np.asarray(z[f"{i}/{arm}/se"], float) for i in range(len(rows))]
        d = [np.asarray(z[f"{i}/{arm}/terms"], float) + 0.5 * se[i] ** 2 - np.asarray(z_ref[f"{j}/reference/terms"], float)
             for i, j in enumerate(ref)]
        if arm.startswith("w"):
            seconds = [r[arm]["seconds"] for r in rows]
        else:
            src = "pop" + arm[2:] if arm.startswith("is") and ("pop" + arm[2:]) in rows[0] else arm
            seconds = [r[src]["seconds"] - r[src]["head_seconds"] + head for r in rows]
        out[arm] = parts(gradients(d), gradients([0.5 * v**2 for v in se]), False, seconds)
    for arm in GRID_ROUTES:
        d = [np.asarray(z_ref[f"{j}/{arm}/terms"], float) - np.asarray(z_ref[f"{j}/reference/terms"], float) for j in ref]
        g = gradients(d)
        out[f"grid:{arm}"] = parts(g, g, True, [rows_ref[j][arm]["seconds"] for j in ref])
    return out, w


def route_totals(parts, w, choice, n_stars: float = 1e6) -> dict:
    """A route (``choice``: a method key per stratum, faint to bright): its worst exponent's random part and bound on
    the systematic bias at ``n_stars`` (``stratum_parts``) and its A100-hours for ``n_stars``."""
    r = np.sqrt(sum(parts[c]["r"][s] ** 2 for s, c in enumerate(choice)))
    m = sum(parts[c]["m"][s] for s, c in enumerate(choice))
    e = np.sqrt(sum(parts[c]["e"][s] ** 2 for s, c in enumerate(choice)))
    cost = sum(w[s] * parts[c]["c"][s] for s, c in enumerate(choice))
    return {"random": float(np.max(r)), "systematic": float(np.max(np.abs(m) + 2 * e)),
            "hours": float(cost * n_stars / 3600.0), "choice": tuple(choice)}


ROUTE_METHODS = ("pop16384", "hybrid1000", "grid:cap5k")     # one fixed knob per family: no choosing on noise


def threshold_routes(parts, w, methods=ROUTE_METHODS, n_stars: float = 1e6) -> list[dict]:
    """The routes by S/N: one method below a stratum edge and another above it, for each pair of ``methods`` and each
    of the four edges, and each method alone. Picking a method per stratum freely, among all knobs, would select on the
    12 stars' noise; these few routes, fixed in advance, do not. Each with its totals (``route_totals``), ``total`` the
    worst exponent's random part plus bound, and ``on_front`` whether no cheaper route has a smaller total."""
    n_s = len(w)
    out = [{**route_totals(parts, w, [a] * n_s, n_stars), "edge": None} for a in methods]
    for a in methods:
        for b in methods:
            if a != b:
                for edge in range(1, n_s):
                    out.append({**route_totals(parts, w, [a] * edge + [b] * (n_s - edge), n_stars), "edge": edge})
    for o in out:
        o["total"] = o["random"] + o["systematic"]
    best = np.inf
    for o in sorted(out, key=lambda o: o["hours"]):
        o["on_front"] = o["total"] < best
        best = min(best, o["total"])
    return out


def accuracy_tracking(z, rows, z_ref, rows_ref, parts, w, family: str = "pop", ks=(256, 1024, 4096, 16384)) -> dict:
    """The accuracy a family of IS methods (``family``: "pop" tilted NPE-IS, "is" NPE-IS) tracks from its own draws, per
    S/N stratum s and draw count K, as the Monte Carlo literature measures it (A51, "Tracking the accuracy"): the
    population-weighted effective sample size at the true population, ESS_Λ = 1/(se² + 1/K) (exactly the weights
    w p_Λ's (Σ)²/Σ(·)²; the interim ESS, of the weights alone, ignores p_Λ), its median and its efficiency ESS_Λ/K, the
    share of stars with k̂ > 0.7 (the weights' variance effectively infinite: se, and so ESS_Λ, not to be trusted), and
    the calibration sd(δ/se) against the reference at the true population (1: the stated errors honest)."""
    off = np.asarray(rows[0]["offsets"], float)
    i0 = int(np.argmin(np.abs(off).sum(axis=1)))                                     # the true population's density
    by_star = {int(r["star"]): i for i, r in enumerate(rows_ref)}
    strata = np.array([r["stratum"] for r in rows])
    out = {"ks": list(ks), "ess": np.zeros((len(w), len(ks))), "efficiency": np.zeros((len(w), len(ks))),
           "khat_bad": np.zeros((len(w), len(ks))), "calibration": np.zeros((len(w), len(ks)))}
    for a, k in enumerate(ks):
        arm = f"{family}{k}"
        for s in range(len(w)):
            sel = np.flatnonzero(strata == s)
            se = np.array([z[f"{i}/{arm}/se"][i0] for i in sel])
            ess = 1.0 / (se**2 + 1.0 / k)
            d = np.array([z[f"{i}/{arm}/terms"][i0] + 0.5 * z[f"{i}/{arm}/se"][i0] ** 2
                          - z_ref[f"{by_star[int(rows[i]['star'])]}/reference/terms"][i0] for i in sel])
            out["ess"][s, a] = np.median(ess)
            out["efficiency"][s, a] = np.median(ess) / k
            out["khat_bad"][s, a] = np.mean([rows[i][arm]["k_hat"] > 0.7 for i in sel])
            out["calibration"][s, a] = np.std(d / se)
    return out


def draws_needed(parts, w, family: str = "pop", k_ref: int = 16384, n_stars: float = 1e6, target: float = 0.1,
                 target_random: float | None = None, strata=None) -> dict:
    """The draws per star each stratum needs for the budget at ``n_stars`` (A51, "Tracking the accuracy"), from the
    family's measurement at ``k_ref`` draws and the Monte Carlo law se² ∝ 1/K (valid where k̂ < 0.7): the random part's
    share R_s² = α_s/K_s (independent of N: Talbot & Golomb's ⟨Δln L⟩ = 2R²) and the systematic share from −½se²,
    B_s = β_s √(N/10⁶)/K_s (growing as √N). Each constraint, Σ_s α_s/K_s ≤ target² and Σ_s B_s ≤ target, met at the
    least cost Σ_s N w_s c_s K_s (c_s: A100-seconds a draw in stratum s): K_s ∝ √(α_s/(w_s c_s)) (Lagrange); each
    stratum takes the larger of the two. Returns K_s, the A100-hours for N stars, and the random and systematic shares
    measured at k_ref, the worst exponent in each stratum. ``target_random``: the random part's own target (default
    ``target``; Talbot & Golomb's ⟨Δln L⟩ ≲ 1 is R ≲ 1/√2); ``strata``: the strata this family serves (the others
    excluded from its sums and costs: another method's)."""
    arm, small = f"{family}{k_ref}", f"{family}256"
    target_random = target if target_random is None else target_random
    serve = np.ones(len(w), bool) if strata is None else np.isin(np.arange(len(w)), list(strata))
    alpha = np.array([parts[arm]["r"][s].max() ** 2 * k_ref for s in range(len(w))])
    beta = np.array([np.abs(parts[arm]["m"][s]).max() * k_ref for s in range(len(w))]) * np.sqrt(n_stars / 1e6)
    c = np.maximum((parts[arm]["c"] - parts[small]["c"]) / (k_ref - 256), 1e-9)       # A100-seconds a draw
    c0 = np.maximum(parts[small]["c"] - 256 * c, 0.0)                                 # and the rest of a star

    def allocate(a, rhs):
        cost = w * c
        return np.where(serve, np.sqrt(a / cost) * np.sum(np.sqrt(a * cost)[serve]) / rhs, 0.0)
    k = np.maximum(allocate(alpha, target_random**2), allocate(beta, target))
    hours = n_stars * np.sum((w * (c0 + c * k))[serve]) / 3600.0
    return {"k": k, "hours": float(hours), "alpha": alpha, "beta": beta, "per_draw": c,
            "random_ref": np.sqrt(alpha / k_ref), "systematic_ref": beta / k_ref}


def figures(summary_dir, write_numbers: bool = False, reference_dir=None, props=None, shares=None, f_bar=None):
    """bb01: every method's curve along its knob, the random part at 10⁶ stars against A100-hours for 10⁶ stars, study
    55's grid arms beside them (the bound on their systematic bias); bb02: δ/se over the stars and densities, per arm."""
    import importlib.util
    import json
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    sys.path.insert(0, str(Path(__file__).parent))
    import study_support as support
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from misspecification_figures import style
    spec = importlib.util.spec_from_file_location("s55", Path(__file__).with_name("55_method_reference.py"))
    s55 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s55)
    reference_dir = Path(reference_dir or support.DATA / "runs" / REFERENCE_RUN / "summary")
    rows = json.loads((Path(summary_dir) / "summary.json").read_text())
    z = dict(np.load(Path(summary_dir) / "grids.npz"))
    rows_ref = json.loads((reference_dir / "summary.json").read_text())
    z_ref = dict(np.load(reference_dir / "grids.npz"))
    if props is None:
        props, shares = s55.star_properties(rows)
    if f_bar is None:
        f_bar = np.load(support.DATA / "population_budget" / "stars.npz")["F"].mean(axis=0)
    res = analyse(z, rows, z_ref, rows_ref, props, shares, f_bar)
    parts, w_strata = stratum_parts(z, rows, z_ref, rows_ref, props, shares, f_bar)
    routes = threshold_routes(parts, w_strata)
    grid = s55.analyse(z_ref, rows_ref, *s55.star_properties(rows_ref), f_bar)
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    big = {"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 11}
    with style(), plt.rc_context(big):
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), sharex=True, sharey=True)
        panels = (("worst_random_over_sigma", "worst_random_over_sigma", "Random part"),
                  ("worst_bias_bound_over_sigma", "worst_bound_over_sigma", "Systematic bias (upper bound)"))
        names = DISPLAY
        # the knob labels: NPE-IS's above its points and tilted NPE-IS's below, slanted; the hybrid's and the grid's
        # points crowd together, so each has its own place (offset in points, alignment), per panel
        up, down = ((4, 6), "left", "bottom", 45), ((-4, -6), "right", "top", 45)
        right, left, above, below = ((9, 0), "left", "center"), ((-9, 0), "right", "center"), \
            ((0, 9), "center", "bottom"), ((0, -9), "center", "top")
        by_hand = ({"hybrid300": left, "hybrid1000": left, "hybrid3000": below, "cap5k": ((-5, -7), "right", "top"),
                    "settled": ((5, -7), "left", "top"), "grid": right},
                   {"hybrid300": ((-9, 4), "right", "bottom"), "hybrid1000": ((-9, -4), "right", "top"),
                    "hybrid3000": below, "cap5k": left, "settled": above, "grid": right})
        grid_arms = ("cap5k", "settled", "grid")
        for a, (key, grid_key, title), hand in zip(axes, panels, by_hand, strict=True):
            a.axhspan(1e-3, 0.1, color="tab:green", alpha=0.12, lw=0)
            a.axhline(0.1, color="tab:green", lw=1.5)
            a.text(0.97, 0.085, "within budget", transform=a.get_yaxis_transform(), ha="right", va="top",
                   fontsize=13, color="tab:green")
            for prefix, _, colour in ARM_GROUPS:
                arms = [k for k in res if k.rstrip("0123456789") == prefix]
                if not arms:
                    continue
                xs, ys = [res[k]["steady_gpu_hours"] for k in arms], [res[k][key] for k in arms]
                a.plot(xs, ys, "o-", color=colour, ms=9, lw=2, label=names[prefix] if a is axes[0] else None)
                for k, x, y in zip(arms, xs, ys, strict=True):
                    n = int(k[len(prefix):])
                    if prefix in ("is", "pop"):                  # of the pair at this K, the higher one labelled above
                        other = ("pop" if prefix == "is" else "is") + str(n)
                        higher = other not in res or y >= res[other][key]
                        offset, ha, va, rot = up if higher else down
                        text = f"{n}"
                    else:
                        (offset, ha, va), rot, text = hand[k], 0, f"{n} cells"
                    a.annotate(text, (x, y), xytext=offset, textcoords="offset points", color=colour, fontsize=12,
                               ha=ha, va=va, rotation=rot, rotation_mode="anchor")
            # the 20k-cell arm ran first in each of study 55's tasks: it paid the compilation (~80 s of its 10 minutes;
            # its first round 144 s against 61 s for the same work in the other arms) and hit the clock in 56 of 60
            # stars, so its cost is inflated and its refinement cut short: drawn hollow, labelled so
            pts = [(k, grid[k]) for k in grid_arms if k in grid]
            for k, g in pts:
                first = k == "grid"
                a.plot(g["gpu_hours"], g[grid_key], "s", ms=10, mec="k", mew=1.8, mfc="white" if first else "k",
                       label=("adaptive grid" if not first and k == "cap5k" else
                              "adaptive grid, ran first (compilation)" if first else None) if a is axes[0] else None)
                offset, ha, va = hand[k]
                a.annotate(f"{int(round(g['cells'], -2))} cells" + (",\nran first" if first else ""),
                           (g["gpu_hours"], g[grid_key]), xytext=offset, textcoords="offset points", fontsize=12,
                           ha=ha, va=va)
            a.set_title(title, fontsize=16)
            a.set(xscale="log", yscale="log", ylim=(0.05, 5000), xlim=(80, 5e5), xlabel=r"A100-hours for $10^6$ stars")
            for ax in (a.xaxis, a.yaxis):
                ax.set_major_formatter(plain)
                ax.set_minor_formatter(NullFormatter())
        axes[0].set_ylabel(r"Bias in an exponent, $|\Delta b|/\sigma_b$")
        fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=14, bbox_to_anchor=(0.5, 1.12))
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bb01_method_pareto.pdf", bbox_inches="tight")
        plt.close(fig)
        edges = [float(v) for v in OPTIONS["strata"].split(",")]
        fig, grid_ax = plt.subplots(2, len(w_strata), figsize=(16.0, 7.0), sharex=True, sharey=True)
        for col in range(len(w_strata)):
            hi = "" if edges[col + 1] > 1e3 else f"{edges[col + 1]:g}"
            name = f"S/N {edges[col]:g}–{hi}" if hi else f"S/N $>${edges[col]:g}"
            grid_ax[0, col].set_title(f"{name}\n{100 * w_strata[col]:.0f}\\% of stars", fontsize=14)
            for row, part in enumerate(("random", "systematic")):
                a = grid_ax[row, col]
                a.axhspan(1e-3, 0.1, color="tab:green", alpha=0.12, lw=0)
                a.axhline(0.1, color="tab:green", lw=1.2)
                for prefix, _, colour in ARM_GROUPS:
                    arms = [k for k in parts if k.rstrip("0123456789") == prefix]
                    xs = [parts[k]["c"][col] for k in arms]
                    ys = [(parts[k]["r"][col] if part == "random" else np.abs(parts[k]["m"][col]) + 2 * parts[k]["e"][col]).max()
                          for k in arms]
                    a.plot(xs, ys, "-", color=colour, lw=1.8)
                    a.scatter(xs, ys, s=[18 + 22 * i for i in range(len(arms))], color=colour, zorder=3,
                              label=DISPLAY[prefix] if (row, col) == (0, 0) else None)
                for k in GRID_ROUTES:
                    g = parts[f"grid:{k}"]
                    y = (g["r"][col] if part == "random" else np.abs(g["m"][col]) + 2 * g["e"][col]).max()
                    a.plot(g["c"][col], y, "s", color="k", ms=8,
                           label="adaptive grid" if (row, col, k) == (0, 0, GRID_ROUTES[0]) else None)
                a.set(xscale="log", yscale="log", ylim=(0.02, 300))
                for ax in (a.xaxis, a.yaxis):
                    ax.set_major_formatter(plain)
                    ax.set_minor_formatter(NullFormatter())
            grid_ax[1, col].set_xlabel("A100-seconds a star", fontsize=13)
        grid_ax[0, 0].set_ylabel("Random part", fontsize=14)
        grid_ax[1, 0].set_ylabel("Systematic bias\n(upper bound)", fontsize=14)
        fig.legend(loc="upper center", ncol=4, frameon=False, fontsize=14, bbox_to_anchor=(0.5, 1.06))
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bb05_method_strata.pdf", bbox_inches="tight")
        plt.close(fig)
        # bb06: the routes by S/N, the three methods they combine alone, the best route named
        label = {"pop16384": "tilted NPE-IS (16384)", "hybrid1000": "NPE-seeded grid IS (1000 cells)",
                 "grid:cap5k": "adaptive grid (5000 cells)"}
        colour = {"pop16384": "tab:green", "hybrid1000": "tab:brown", "grid:cap5k": "k"}
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharex=True, sharey=True)
        for a, key, title in zip(axes, ("random", "systematic"), ("Random part", "Systematic bias (upper bound)"),
                                 strict=True):
            a.axhspan(1e-3, 0.1, color="tab:green", alpha=0.12, lw=0)
            a.axhline(0.1, color="tab:green", lw=1.5)
            mixed = [o for o in routes if o["edge"] is not None]
            a.plot([o["hours"] for o in mixed], [o[key] for o in mixed], "D", color="0.65", ms=7,
                   label="one method below an S/N edge, another above" if a is axes[0] else None)
            for o in routes:
                if o["edge"] is None:
                    k = o["choice"][0]
                    a.plot(o["hours"], o[key], "s" if k.startswith("grid") else "o", color=colour[k], ms=11,
                           label=label[k] if a is axes[0] else None)
            for o in mixed:
                if o["on_front"]:
                    a.plot(o["hours"], o[key], "D", color="tab:orange", mec="k", ms=11, zorder=3,
                           label=(f"best: {label[o['choice'][0]].split(' (')[0]} below S/N {edges[o['edge']]:g}, "
                                  f"{label[o['choice'][-1]].split(' (')[0]} above") if a is axes[0] else None)
            a.set_title(title, fontsize=16)
            a.set(xscale="log", yscale="log", ylim=(0.05, 500), xlabel=r"A100-hours for $10^6$ stars")
            for ax in (a.xaxis, a.yaxis):
                ax.set_major_formatter(plain)
                ax.set_minor_formatter(NullFormatter())
        axes[0].set_ylabel(r"Bias in an exponent, $|\Delta b|/\sigma_b$")
        fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 1.16))
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bb06_method_routes.pdf", bbox_inches="tight")
        plt.close(fig)
        # bb07: tracking the accuracy (A51): the population-weighted ESS, the calibration, the cost against N
        track = {fam: accuracy_tracking(z, rows, z_ref, rows_ref, parts, w_strata, fam) for fam in ("pop", "is")}
        shades = plt.cm.viridis(np.linspace(0.1, 0.85, len(w_strata)))
        sn = [f"S/N {edges[i]:g}–{edges[i + 1]:g}" if edges[i + 1] < 1e3 else f"S/N $>${edges[i]:g}"
              for i in range(len(w_strata))]
        fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17.0, 5.2))
        ks = track["pop"]["ks"]
        for s_i in range(len(w_strata)):
            a1.plot(ks, track["pop"]["ess"][s_i], "o-", color=shades[s_i], lw=2, ms=7, label=sn[s_i])
            a1.plot(ks, track["is"]["ess"][s_i], "o--", color=shades[s_i], lw=1.2, ms=4)
        a1.plot(ks, np.array(ks) / 300, ":", color="0.5", lw=1.5)
        a1.text(ks[-1], ks[-1] / 300 * 0.6, r"$\propto K$", ha="right", va="top", fontsize=13, color="0.4")
        a1.set(xscale="log", yscale="log", xlabel="Draws a star, $K$", ylabel=r"Population-weighted ESS, median")
        a1.set_title("Solid: tilted NPE-IS; dashed: NPE-IS", fontsize=13)
        a1.legend(frameon=False, fontsize=11, loc="upper left")
        x = np.arange(len(w_strata))
        cal = track["pop"]["calibration"][:, -1]
        bad = track["pop"]["khat_bad"][:, -1]
        a2.bar(x, cal, color=shades)
        a2.axhline(1.0, color="k", lw=1.2)
        for xi, c_i, b_i in zip(x, cal, bad, strict=True):
            a2.text(xi, c_i * 1.08, f"{100 * b_i:.0f}\\%", ha="center", va="bottom", fontsize=12)
        a2.set_xticks(x, [t.replace("S/N ", "") for t in sn])
        a2.set(yscale="log", ylim=(0.3, 60), xlabel="S/N", ylabel=r"Spread of $\delta/{\rm se}$ (1: honest)")
        a2.set_title(r"Tilted NPE-IS, 16384 draws; above: share with $\hat k>0.7$", fontsize=13)
        n_grid = np.logspace(4, 8, 17)
        grid_s = parts["grid:cap5k"]["c"]
        bright = len(w_strata) - 1
        curves = ((1 / np.sqrt(2), 1e9, "-", r"$\langle\Delta\ln L\rangle<1$ (Talbot \& Golomb)"),
                  (1 / np.sqrt(2), 0.1, "--", r"$\langle\Delta\ln L\rangle<1$, with the bias bound"),
                  (0.1, 1e9, "-", r"random part $<0.1$ ($\langle\Delta\ln L\rangle<0.02$)"),
                  (0.1, 0.1, "--", r"random part $<0.1$, with the bias bound"))
        for (tr, ts, style, lab), colour in zip(curves, ("tab:green", "tab:green", "tab:purple", "tab:purple"),
                                                strict=True):
            h = [draws_needed(parts, w_strata, "pop", n_stars=n, target=ts, target_random=tr,
                              strata=range(bright))["hours"] + n * w_strata[bright] * grid_s[bright] / 3600
                 for n in n_grid]
            a3.plot(n_grid, h, style, color=colour, lw=2, label=lab)
        a3.plot(n_grid, n_grid * np.sum(w_strata * grid_s) / 3600, "-", color="k", lw=2, label="adaptive grid, every star")
        a3.set(xscale="log", yscale="log", xlabel="Stars in the survey, $N$", ylabel="A100-hours for the budget")
        a3.set_title(r"Tilted NPE-IS below S/N 3, grid above", fontsize=13)
        a3.legend(frameon=False, fontsize=10.5, loc="upper left")
        for ax in (a1.xaxis, a1.yaxis, a2.yaxis):
            ax.set_major_formatter(plain)
            ax.set_minor_formatter(NullFormatter())
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bb07_method_tracking.pdf", bbox_inches="tight")
        plt.close(fig)
        fig, a = plt.subplots(figsize=(9.0, 4.6))
        names = list(res)
        colour_of = {prefix: colour for prefix, _, colour in ARM_GROUPS}
        a.bar(range(len(names)), [res[k]["pull_sd"] for k in names],
              color=[colour_of.get(k.rstrip("0123456789"), "0.5") for k in names])
        a.axhline(1.0, color="k", lw=1.2)
        a.set_xticks(range(len(names)), [display_name(k) for k in names], rotation=45, ha="right")
        a.set(ylabel=r"spread of $\delta/\mathrm{se}$", title="Are the stated errors honest? (1 = yes)")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bb02_method_calibration.pdf", bbox_inches="tight")
        plt.close(fig)
        widths = [k for k in res if k.startswith("w")]
        if widths:
            sig = [float(k[1:]) for k in widths]
            eff = [np.median([r[k]["ess"] for r in rows]) / OPTIONS["width_draws"] for k in widths]
            fig, (b1, b2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
            b1.plot(sig, eff, "o-", color="tab:purple", ms=8)
            b1.set(xlabel=r"Averaging width $\sigma_{\rm rel}$", ylabel="Median importance efficiency")
            b2.plot(sig, [res[k]["worst_random_over_sigma"] for k in widths], "o-", color="tab:purple", ms=8)
            b2.axhline(0.1, color="k", lw=1.2)
            b2.set(xlabel=r"Averaging width $\sigma_{\rm rel}$", ylabel=r"Random part, $|\Delta b|/\sigma_b$")
            fig.tight_layout()
            fig.savefig(support.FIGURES / "bb03_head_width.pdf", bbox_inches="tight")
            plt.close(fig)
        from gaia_asteroseismology.conventions import per_day_to_microhertz
        heads = head_offsets(z, rows, z_ref, rows_ref)
        fig, a = plt.subplots(figsize=(7.5, 4.5))
        for bright, colour, label in ((False, "0.6", r"S/N $<$ 1"), (True, "tab:red", r"S/N $>$ 1")):
            h = [d for d in heads if (d["snr"] > 1) == bright]
            a.errorbar(per_day_to_microhertz(10 ** np.array([d["ref"] for d in h])), [d["offset"] for d in h],
                       yerr=[d["head_sd"] for d in h], fmt="o", color=colour, ms=7, capsize=0, label=label)
        a.axhline(0.0, color="k", lw=1.0)
        a.set(xscale="log", xlabel=r"$\nu_c$ of the reference posterior [$\mu$Hz]",
              ylabel="NPE minus reference [dex]")
        a.xaxis.set_major_formatter(plain)
        a.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bb04_head_offset.pdf", bbox_inches="tight")
        plt.close(fig)
    numbers = {"marStars": str(len(rows))}
    bright = [d for d in heads if d["snr"] > 1]
    pulls = np.array([abs(d["offset"]) / max(d["head_sd"], d["ref_sd"]) for d in bright])
    low = [d["offset"] for d in bright if d["ref"] < -2.0]
    high = [d["offset"] for d in bright if d["ref"] > -1.0]
    by_star = {int(r["star"]): i for i, r in enumerate(rows_ref)}
    miss = {i: float(np.mean(np.asarray(z[f"{i}/is16384/terms"])
                             - np.asarray(z_ref[f"{by_star[int(r['star'])]}/reference/terms"]))) for i, r in enumerate(rows)}
    worst = min(miss, key=miss.get)
    strata = np.array([r["stratum"] for r in rows])
    ess4 = [r["is16384"]["ess"] for r in rows if r["stratum"] == 4]
    ess0 = [r["is16384"]["ess"] for r in rows if r["stratum"] == 0]
    numbers.update({
        "marBright": str(len(bright)), "marHeadOffBright": str(int(np.sum(pulls > 3))),
        "marHeadPullMax": f"{pulls.max():.0f}",
        "marHeadLowN": str(len(low)), "marHeadLowMin": f"{min(low):+.2f}", "marHeadLowMax": f"{max(low):+.2f}",
        "marHeadHighN": str(len(high)), "marHeadHighMin": f"{min(high):+.2f}", "marHeadHighMax": f"{max(high):+.2f}",
        "marWorstMiss": f"{miss[worst]:.0f}", "marWorstStar": str(rows[worst]["star"]),
        "marWorstSnr": f"{rows[worst]['snr']:.0f}",
        "marEssBright": f"{np.median(ess4):.0f}", "marEssFaint": f"{np.median(ess0):.0f}",
        "marKhatBad": str(sum(r["is16384"]["k_hat"] > 0.7 for r in rows)),
        "marKhatBadBright": str(sum(r["is16384"]["k_hat"] > 0.7 for r in rows if r["stratum"] == 4)),
        "marPerStratum": str(int(np.sum(strata == 4))),
        "marHeadCompile": f"{np.median([r['is256']['head_seconds'] for r in rows]):.0f}",
        "marHeadSteady": f"{np.median([r['w0.05']['head_seconds'] for r in rows]):.1f}",
        "marShapeCompile": f"{np.median([r['is1024']['seconds'] - r['pop1024']['seconds'] for r in rows]):.0f}"})
    mixed = [o for o in routes if o["edge"] is not None]
    best = [o for o in mixed if o["on_front"]]
    edges_sn = [float(v) for v in OPTIONS["strata"].split(",")]
    numbers.update({"marRoutes": str(len(mixed)), "marRoutesBetter": str(len(best))})
    if best:
        b = min(best, key=lambda o: o["total"])
        numbers.update({"marRouteEdge": f"{edges_sn[b['edge']]:g}", "marRouteRandom": f"{b['random']:.1f}",
                        "marRouteSystematic": f"{b['systematic']:.0f}", "marRouteHours": support.sci(b["hours"], 1),
                        "marRouteTotal": f"{b['total']:.0f}"})
    alone = {o["choice"][0]: o for o in routes if o["edge"] is None}
    numbers["marTiltTotal"] = f"{alone['pop16384']['total']:.0f}"
    numbers["marGridBrightRandom"] = f"{parts['grid:cap5k']['r'][-1].max():.2f}"
    numbers["marGridSysMin"] = f"{min((np.abs(parts[k]['m']) + 2 * parts[k]['e']).max(axis=1).min() for k in ('grid:cap5k', 'grid:settled')):.0f}"
    numbers["marTiltFaintSys"] = f"{(np.abs(parts['pop16384']['m'][0]) + 2 * parts['pop16384']['e'][0]).max():.1f}"
    numbers["marTiltFaintRandom"] = f"{parts['pop16384']['r'][0].max():.2f}"
    # tracking the accuracy (A51): population-weighted ESS, calibration, draws and cost for the budget
    tr_pop = accuracy_tracking(z, rows, z_ref, rows_ref, parts, w_strata, "pop")
    tr_is = accuracy_tracking(z, rows, z_ref, rows_ref, parts, w_strata, "is")
    bright = len(w_strata) - 1
    interim_faint = np.median([r["is16384"]["ess"] for r in rows if r["stratum"] == 0])
    grid_s = parts["grid:cap5k"]["c"]
    bright_hours = 1e6 * w_strata[bright] * grid_s[bright] / 3600

    def total(target_random, target_sys):
        return draws_needed(parts, w_strata, "pop", n_stars=1e6, target=target_sys, target_random=target_random,
                            strata=range(bright))
    loose, strict = total(1 / np.sqrt(2), 1e9), total(0.1, 1e9)
    numbers.update({
        "marEssPopFaint": f"{tr_pop['ess'][0, -1]:.0f}", "marEssPopBright": f"{tr_pop['ess'][bright, -1]:.0f}",
        "marEssIsFaint": f"{tr_is['ess'][0, -1]:.0f}", "marEssInterimFaint": f"{interim_faint:.0f}",
        "marEffPopFaint": f"{100 * tr_pop['efficiency'][0, -1]:.0f}",
        "marEffPopBright": f"{100 * tr_pop['efficiency'][bright, -1]:.1f}",
        "marCalPopLo": f"{tr_pop['calibration'][:bright, -1].min():.1f}",
        "marCalPopHi": f"{tr_pop['calibration'][:bright, -1].max():.1f}",
        "marCalPopBright": f"{tr_pop['calibration'][bright, -1]:.0f}",
        "marKhatPopBright": f"{100 * tr_pop['khat_bad'][bright, -1]:.0f}",
        "marKLooseLo": support.sci(loose["k"][:bright].min(), 0), "marKLooseHi": support.sci(loose["k"][:bright].max(), 0),
        "marKStrictLo": support.sci(strict["k"][:bright].min(), 0), "marKStrictHi": support.sci(strict["k"][:bright].max(), 0),
        "marHoursLoose": support.sci(loose["hours"] + bright_hours, 1),
        "marHoursStrict": support.sci(strict["hours"] + bright_hours, 1),
        "marHoursBrightGrid": support.sci(bright_hours, 1),
        "marHoursGridAll": support.sci(1e6 * np.sum(w_strata * grid_s) / 3600, 1),
        "marBrightStars": support.sci(1e6 * w_strata[bright], 1),
        "marShareFaint": f"{100 * w_strata[0]:.0f}", "marShareBright": f"{100 * w_strata[bright]:.0f}"})
    for arm, r in res.items():
        word = (arm.replace("is", "Is").replace("pop", "Pop").replace("hybrid", "Hybrid").replace("w", "Width")
                .replace(".", ""))
        word = "".join(ch if not ch.isdigit() else "ABCDEFGHIJ"[int(ch)] for ch in word)
        numbers[f"mar{word}Hours"] = support.sci(r["steady_gpu_hours"], 1)
        numbers[f"mar{word}Bound"] = f"{r['worst_bias_bound_over_sigma']:.2g}"
        numbers[f"mar{word}Random"] = f"{r['worst_random_over_sigma']:.2g}"
        numbers[f"mar{word}Pull"] = f"{r['pull_sd']:.2f}"
        numbers[f"mar{word}Ess"] = f"{r['ess']:.0f}"
    if write_numbers:
        support.replace_numbers("mar", numbers)
    print(json.dumps({a: {k: v for k, v in r.items() if not isinstance(v, dict)} for a, r in res.items()}, indent=1))
    return res
