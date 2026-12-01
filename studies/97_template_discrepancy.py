"""
Study 97: the template's model error, measured on the Kepler giants (lab notebook A54, "Can we trust the likelihood?").

The instrument's jitter is a measurement (study 63's quiet stars), not a knob; what can widen a star's likelihood where
the template is wrong is a model-error term, and its form must come from the template's actual mismatch. We have the
richer model N fitted to each of the 199 Kepler giants' power spectra (study 72's fits, study 77's input): a
description of each star's oscillation and background at Kepler's precision. For each, the template that best
describes model N's process is found and the residual spectrum read off:

  * the stars: those whose model N fit found the oscillation, a comb holding at least a fifth of the power at a centre
    within 0.15 dex of Yu et al.'s ν_max (the others put all the power in broad background terms, which the template's
    own granulation term reproduces exactly: no information on its mismatch);
  * the projection: the template's (ν_c, Γ, A, s, c) minimizing the Kullback–Leibler divergence from N's Gaussian
    process to the template's, which for stationary processes is the Whittle sum over frequency,

        KL ∝ Σ_f [ P_N(f) / P_T(f) − log(P_N(f) / P_T(f)) − 1 ],

    with both spectra as Gaia resolves them (every oscillator's linewidth widened by 1/T, T = 2 000 d, DR4's baseline,
    its power kept: a mode narrower than the baseline's resolution is seen at that resolution, and the projection cannot
    hide spikes between frequencies) plus a common floor of 10⁻³ of N's peak (the frequencies where both are negligible
    against any noise say nothing), on a linear grid from ν_N / 20 to 3 ν_N, three points per 1/T at least (ν_N model N's centre, the comb's); also with s = c = 1
    fixed (the adopted template's shape, A60);
  * the discrepancy D(f) = P_N(f) − P_T(f) and its size: η² = ∫ |D| df / ∫ P_N df (the share of the power the template
    gets wrong), η₊² = ∫ max(D, 0) df / ∫ P_N df (the share it misses: what an added model-error component would carry),
    and where it sits: the share of ∫ |D| below ν_N / 2 (the background, the LSP's side), within 0.5–2 ν_N (the
    oscillation) and above;
  * the template's centre against model N's: log₁₀(ν_c / ν_N), its median and its trend with ν_max (the projection's
    offset: at infinite resolution, not at Gaia's sampling, where A58 and A60 found ν_c ≈ ν_max);
  * the stacked shape: D(f) / max P_N against f / ν_N, its median and quartiles over the stars, the form a model-error
    component would take.

Numbers ``tdi…``, figure bs01. Laptop, numpy and scipy (minutes).

**The extended template** (``--extended``; figure bs03, numbers ``tdx``): the template's tied granulation term replaced
by free background terms, oscillators of quality 1/√2 at κ_k ν_c with rms β_k A, as model N's own background (every
usable fit has three: slow at ~0.05 ν_max, granulation at ~0.3, an envelope at ~1.3): "gran+env" (κ at the Kepler
medians, β free), "all three" (with the slow term), "gran+env, kappa free"; each projected from the plain template's
solution, and compared with it on the same stars.

Usage:

    python studies/97_template_discrepancy.py
    python studies/97_template_discrepancy.py --extended      # after the first: it starts from its solutions
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

FLOOR = 1e-3          # of N's peak: added to both spectra
GRID = (1 / 20, 3.0)  # × ν_N
N_GRID = 3000
SHAPE_BINS = np.linspace(0.05, 3.0, 60)


BASELINE = 2000.0      # d: DR4's baseline; no mode is resolved narrower than 1/T


def psd_of_terms(terms, f, baseline: float = BASELINE) -> np.ndarray:
    """The one-sided PSD of a sum of SHO terms (σ, f₀, Q) at f [d⁻¹], as Gaia resolves it: each term's linewidth
    Γ = f₀/Q widened by 1/T (its power kept), so a mode narrower than the baseline's resolution is seen at that
    resolution (module docstring)."""
    from gaia_asteroseismology.conventions import one_sided_psd
    from gaia_asteroseismology.stars.star_model import SHOMode, kernel_from_modes
    modes = []
    for s, f0, q in terms:
        if s > 0:
            q_eff = float(f0) / (float(f0) / float(q) + 1.0 / baseline) if float(q) > 0.5 else float(q)
            modes.append(SHOMode(float(s), 1.0 / float(f0), max(q_eff, 0.5)))
    return one_sided_psd(kernel_from_modes(modes), f)


def frequency_grid(nu_n: float, grid=None) -> np.ndarray:
    """The linear grid from grid[0] ν_N to grid[1] ν_N, at least ``N_GRID`` points and three per 1/T."""
    lo, hi = (grid or GRID)[0] * nu_n, (grid or GRID)[1] * nu_n
    return np.linspace(lo, hi, max(N_GRID, int(np.ceil((hi - lo) * 3 * BASELINE))))


def template_psd(params, f, fixed_shape: bool) -> np.ndarray:
    """The nested template's PSD at log-parameters (log ν_c, log Γ, log A[, s, log c])."""
    from gaia_asteroseismology.stars.solar_like import nested_template_modes
    if not np.all(np.isfinite(params)) or not (np.log(0.5) < params[0] - params[1] < np.log(1e4)):
        return None                                    # Q = ν_c / Γ outside 0.5–10⁴: outside the family
    nu_c, gam, amp = np.exp(params[:3])
    s, c = (1.0, 1.0) if fixed_shape else (float(np.clip(params[3], 0.0, 1.0)), float(np.exp(params[4])))
    sig, nu0, q = nested_template_modes(nu_c, gam, amp, s, c)
    if min(nu0) <= 0:                                  # a side mode below zero: outside the template's family
        return None
    return psd_of_terms(list(zip(sig, nu0, q, strict=True)), f)


def project(p_n, f, nu_n, amp_n, fixed_shape: bool, floor_share: float = FLOOR):
    """The template nearest model N's process (module docstring): (params, P_T, KL per frequency)."""
    from scipy.optimize import minimize
    floor = floor_share * p_n.max()
    target = p_n + floor

    def kl(params):
        pt = template_psd(params, f, fixed_shape)
        if pt is None:
            return 1e9
        r = target / (pt + floor)
        return float(np.mean(r - np.log(r) - 1.0))
    best = None
    for dlog in (-0.15, 0.0, 0.15):
        for q in (5.0, 20.0, 60.0):
            for s in ((0.5,) if not fixed_shape else (None,)):
                x0 = [np.log(nu_n) + dlog, np.log(nu_n / q), np.log(amp_n)]
                if not fixed_shape:
                    x0 += [s, 0.0]
                r = minimize(kl, x0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-9})
                if best is None or r.fun < best.fun:
                    best = r
    pt = template_psd(best.x, f, fixed_shape)
    return best.x, pt, best.fun


COMB_SHARE = 0.2      # a model N fit counts if its modes (Q > 1) hold this share of its power,
CENTRE_DEX = 0.15     # and its centre lies within this of Yu et al.'s ν_max


def comb_share(terms) -> float:
    t = np.asarray(terms, float)
    return float(np.sum(t[t[:, 2] > 1, 0] ** 2) / max(np.sum(t[:, 0] ** 2), 1e-300))


def usable(inp: dict) -> np.ndarray:
    """The stars whose model N fit found the oscillation (module docstring): a comb holding ``COMB_SHARE`` of the power
    at a centre within ``CENTRE_DEX`` of Yu et al.'s ν_max. The others' fits put all the power in broad background
    terms, which the template's own granulation term reproduces exactly: they say nothing of its mismatch."""
    from gaia_asteroseismology.tasks.template_injection import MICROHERTZ_PER_DAY
    ok = []
    for i in np.flatnonzero(np.asarray(inp["has_N"], bool) & np.isfinite(inp["nu_N"])):
        a, n = int(inp["start_N"][i]), int(inp["count_N"][i])
        centre = abs(np.log10(float(inp["nu_N"][i]) * MICROHERTZ_PER_DAY / float(inp["numax_yu"][i])))
        if comb_share(inp["terms_N"][a:a + n]) >= COMB_SHARE and centre < CENTRE_DEX:
            ok.append(int(i))
    return np.array(ok, int)


def measure(inp: dict, fixed_shape: bool = False, limit: int = 0, floor_share: float = FLOOR, grid=GRID,
            verbose: bool = True) -> dict:
    """Every usable Kepler giant (``usable``): the projection and the discrepancy's size, place and shape; ``floor_share``
    and ``grid`` the sensitivity runs' settings."""
    rows = []
    stars = usable(inp)
    stars = stars[:limit] if limit else stars
    for i in stars:
        a, n = int(inp["start_N"][i]), int(inp["count_N"][i])
        terms = np.asarray(inp["terms_N"][a:a + n], float)
        nu_n = float(inp["nu_N"][i])
        f = frequency_grid(nu_n, grid)
        p_n = psd_of_terms(terms, f)
        amp_n = float(np.sqrt(np.sum(terms[:, 0] ** 2)))
        params, p_t, kl = project(p_n, f, nu_n, amp_n, fixed_shape, floor_share)
        d = p_n - p_t
        total = np.trapezoid(p_n, f)
        absd = np.abs(d)
        x = f / nu_n
        band = [np.trapezoid(absd * m, f) for m in (x < 0.5, (x >= 0.5) & (x <= 2.0), x > 2.0)]
        prof = np.interp(SHAPE_BINS, x, d / p_n.max())
        rows.append({"star": int(i), "nu_n": nu_n, "numax_yu": float(inp["numax_yu"][i]), "kl": kl,
                     "eta2": float(np.trapezoid(absd, f) / total), "eta2_plus": float(np.trapezoid(np.maximum(d, 0), f)
                                                                                     / total),
                     "low": band[0] / max(sum(band), 1e-300), "mid": band[1] / max(sum(band), 1e-300),
                     "high": band[2] / max(sum(band), 1e-300), "nu_c_ratio": float(np.exp(params[0]) / nu_n),
                     "profile": prof, "params": np.pad(np.asarray(params, float), (0, 5 - len(params)),
                                                       constant_values=np.nan)})
        if verbose:
            print(f"star {i}: η² {rows[-1]['eta2']:.2f} (missing {rows[-1]['eta2_plus']:.2f}), KL {kl:.3f}, "
                  f"ν_c/ν_N {rows[-1]['nu_c_ratio']:.3f}", flush=True)
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def self_test(n: int = 40, seed: int = 97) -> dict:
    """The method on spectra it should describe exactly: model N replaced by a template of random (ν_c, Γ, A, s, c)
    over the giants' range; the projection must recover it, η² ≈ 0 and the centre exact."""
    rng = np.random.default_rng(seed)
    eta, offset = [], []
    for _ in range(n):
        nu = 10 ** rng.uniform(-2.2, -0.7)
        truth = np.array([np.log(nu), np.log(nu / 10 ** rng.uniform(0.7, 1.8)), np.log(10 ** rng.uniform(-3, -1.5)),
                          rng.uniform(0.2, 1.0), np.log(10 ** rng.uniform(-0.05, 0.05))])
        f = frequency_grid(nu)
        p = template_psd(truth, f, False)
        params, pt, _ = project(p, f, nu, float(np.exp(truth[2])), False)
        eta.append(float(np.trapezoid(np.abs(p - pt), f) / np.trapezoid(p, f)))
        offset.append(float((params[0] - truth[0]) / np.log(10)))
    return {"eta2": np.array(eta), "offset": np.array(offset)}


def examples_figure(res: dict, inp: dict, path):
    """bs02: model N's spectrum and the nearest template, with the template's terms, for the four stars of largest
    η², a median one and the smallest: the template as it fits where it fits worst."""
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.stars.solar_like import nested_template_modes
    order = np.argsort(res["eta2"])
    picks = list(order[::-1][:4]) + [order[order.size // 2], order[0]]
    big = {"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
           "legend.fontsize": 12}
    with plt.rc_context(big):
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        for a, k in zip(axes.ravel(), picks, strict=True):
            i = int(res["star"][k])
            st, cnt = int(inp["start_N"][i]), int(inp["count_N"][i])
            terms = np.asarray(inp["terms_N"][st:st + cnt], float)
            nu_n = float(res["nu_n"][k])
            f = frequency_grid(nu_n)
            p_n = psd_of_terms(terms, f)
            params = res["params"][k]
            p_t = template_psd(params, f, False)
            x = f / nu_n
            a.semilogy(x, p_n, color="k", lw=2.2, label="model N (the star)")
            a.semilogy(x, p_t, color="tab:orange", lw=2.2, label="nearest template")
            nu_c, gam, amp = np.exp(params[:3])
            sig, nu0, q = nested_template_modes(nu_c, gam, amp, float(np.clip(params[3], 0, 1)), float(np.exp(params[4])))
            for sg, f0, qq in zip(sig, nu0, q, strict=True):
                if sg > 0:
                    a.semilogy(x, psd_of_terms([(sg, f0, qq)], f), color="tab:orange", lw=1, ls=":")
            a.set_ylim(p_n.max() * 1e-3, p_n.max() * 3)
            a.set(title=rf"KIC {int(inp['kic'][i])}: $\eta^2$ = {res['eta2'][k]:.2f}",
                  xlabel=r"$f/\nu_N$")
        axes[0, 0].set_ylabel("power")
        axes[1, 0].set_ylabel("power")
        axes[0, 0].legend(loc="upper left", frameon=False)
        axes[1, 1].text(0.97, 0.95, "median", transform=axes[1, 1].transAxes, ha="right", va="top", fontsize=13)
        axes[1, 2].text(0.97, 0.95, "smallest", transform=axes[1, 2].transAxes, ha="right", va="top", fontsize=13)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    return [int(res["star"][k]) for k in picks]


def read(write: bool = True) -> dict:
    """bs01 and numbers ``tdi`` (module docstring): both template forms."""
    import matplotlib.pyplot as plt
    import study_support as support
    inp = dict(np.load(support.DATA / "template_injection" / "mocks.npz"))
    free = measure(inp, fixed_shape=False)
    fixed = measure(inp, fixed_shape=True)
    nums = {"tdiStars": str(free["star"].size), "tdiFits": str(int(np.sum(np.asarray(inp["has_N"], bool))))}
    for tag, res in (("Free", free), ("Fixed", fixed)):
        for k, w in (("eta2", "Eta"), ("eta2_plus", "Missing")):
            q = np.quantile(res[k], [0.25, 0.5, 0.75])
            nums[f"tdi{tag}{w}Median"], nums[f"tdi{tag}{w}Low"], nums[f"tdi{tag}{w}High"] = (f"{v:.2f}" for v in
                                                                                         (q[1], q[0], q[2]))
        for k, w in (("low", "Low"), ("mid", "Mid"), ("high", "High")):
            nums[f"tdi{tag}Band{w}"] = f"{100 * np.median(res[k]):.0f}"
        nums[f"tdi{tag}NuRatio"] = f"{np.median(res['nu_c_ratio']):.3f}"
        r, x = np.log10(res["nu_c_ratio"]), np.log10(res["numax_yu"])
        b = np.polyfit(x, r, 1)
        nums[f"tdi{tag}Offset"] = f"{np.median(r):+.3f}"
        nums[f"tdi{tag}OffsetLow"], nums[f"tdi{tag}OffsetHigh"] = (f"{v:+.3f}" for v in np.quantile(r, [0.25, 0.75]))
        nums[f"tdi{tag}OffsetSlope"] = f"{b[0]:+.3f}"
        nums[f"tdi{tag}OffsetSlopeErr"] = f"{np.std(r - np.polyval(b, x)) / np.std(x) / np.sqrt(x.size):.3f}"
        nums[f"tdi{tag}Kl"] = f"{np.median(res['kl']):.3f}"
    test = self_test()
    nums["tdiTestEta"] = f"{np.max(test['eta2']):.3f}"
    nums["tdiTestOffset"] = f"{np.max(np.abs(test['offset'])):.3f}"
    nums["tdiTestN"] = str(test["eta2"].size)
    for word, kw in (("FloorLow", {"floor_share": 1e-4}), ("FloorHigh", {"floor_share": 1e-2}),
                     ("Narrow", {"grid": (1 / 10, 2.0)})):
        r = measure(inp, fixed_shape=False, verbose=False, **kw)
        nums[f"tdi{word}Eta"] = f"{np.median(r['eta2']):.2f}"
        nums[f"tdi{word}Missing"] = f"{np.median(r['eta2_plus']):.2f}"
        nums[f"tdi{word}Offset"] = f"{np.median(np.log10(r['nu_c_ratio'])):+.3f}"
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 13}
    if write:
        picks = examples_figure(free, inp, support.FIGURES / "bs02_template_examples.pdf")
        nums["tdiLargestEta"] = f"{np.max(free['eta2']):.2f}"
        nums["tdiExamples"] = ", ".join(str(int(inp["kic"][i])) for i in picks[:4])
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        a = axes[0]
        for res, colour, label in ((free, "tab:blue", "template, s and c free"),
                                   (fixed, "tab:orange", "template, s = c = 1")):
            q = np.quantile(res["profile"], [0.25, 0.5, 0.75], axis=0)
            a.fill_between(SHAPE_BINS, q[0], q[2], color=colour, alpha=0.25, lw=0)
            a.plot(SHAPE_BINS, q[1], color=colour, lw=2.4, label=label)
        a.axhline(0, color="0.5", lw=1)
        a.set(xlabel=r"$f/\nu_N$", ylabel="model N − template (of N's peak)", title="where the template is wrong")
        a.legend(frameon=False)
        a = axes[1]
        bins = np.linspace(0, 1.5, 31)
        a.hist(free["eta2"], bins, color="tab:blue", alpha=0.6, label="s and c free")
        a.hist(fixed["eta2"], bins, color="tab:orange", alpha=0.6, label="s = c = 1")
        a.set(xlabel=r"$\eta^2$: share of the power wrong", ylabel="Kepler giants", title="how much")
        a.legend(frameon=False)
        fig.tight_layout()
        if write:
            fig.savefig(support.FIGURES / "bs01_template_discrepancy.pdf", bbox_inches="tight")
        plt.close(fig)
    if write:
        support.replace_numbers("tdi", nums)
        np.savez(support.DATA / "template_discrepancy.npz", **{f"free_{k}": v for k, v in free.items()},
                 **{f"fixed_{k}": v for k, v in fixed.items()}, shape_bins=SHAPE_BINS)
    return {"free": free, "fixed": fixed, "numbers": nums}


# ---- the extended template: free background terms (A66, "An extended background") ---------------------------------
KAPPA = {"gran": 0.295, "env": 1.30, "slow": 0.054}       # model N's background terms' f / ν_max, Kepler medians
BETA0 = {"gran": 0.73, "env": 0.60, "slow": 0.21}          # their rms over the comb's, medians: the starts
FORMS = {"gran+env": (("gran", "env"), False), "all three": (("gran", "env", "slow"), False),
         "gran+env, kappa free": (("gran", "env"), True)}


def extended_psd(params, f, terms, free_kappa: bool):
    """The extended template's PSD: the template's modes (central and side, its tied granulation term removed) plus a
    background term per name in ``terms``, an SHO of quality 1/√2 at κ_k ν_c with rms β_k A. ``params``: the template's
    five (log ν_c, log Γ, log A, s, log c), then log β_k per term, then (``free_kappa``) log κ_k per term."""
    from gaia_asteroseismology.stars.solar_like import nested_template_modes
    from gaia_asteroseismology.stars.star_model import GRANULATION_Q
    if not np.all(np.isfinite(params)) or not (np.log(0.5) < params[0] - params[1] < np.log(1e4)):
        return None
    nu_c, gam, amp = np.exp(params[:3])
    s, c = float(np.clip(params[3], 0.0, 1.0)), float(np.exp(params[4]))
    sig, nu0, q = nested_template_modes(nu_c, gam, amp, s, c, gran_amp=0.0)
    out = [(a, b, d) for a, b, d in zip(sig, nu0, q, strict=True)]
    k = len(terms)
    beta = np.exp(params[5:5 + k])
    kappa = np.exp(params[5 + k:5 + 2 * k]) if free_kappa else np.array([KAPPA[t] for t in terms])
    if np.any(kappa > 20) or np.any(beta > 30):
        return None
    out += [(b * amp, kp * nu_c, GRANULATION_Q) for b, kp in zip(beta, kappa, strict=True)]
    if min(x[1] for x in out) <= 0:
        return None
    return psd_of_terms(out, f)


def project_extended(p_n, f, start, terms, free_kappa: bool, floor_share: float = FLOOR):
    """The extended template nearest model N's process, from the plain template's solution ``start`` (its five
    parameters) and the Kepler medians for the background: (params, P_T, KL)."""
    from scipy.optimize import minimize
    floor = floor_share * p_n.max()
    target = p_n + floor

    def kl(params):
        pt = extended_psd(params, f, terms, free_kappa)
        if pt is None:
            return 1e9
        r = target / (pt + floor)
        return float(np.mean(r - np.log(r) - 1.0))
    base = list(np.asarray(start, float)[:5])
    best = None
    for scale in (1.0, 0.3):                           # the background at the Kepler medians, and weaker
        x0 = base + [np.log(BETA0[t] * scale) for t in terms] + ([np.log(KAPPA[t]) for t in terms] if free_kappa else [])
        r = minimize(kl, x0, method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-5, "fatol": 1e-9,
                                                            "adaptive": True})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, extended_psd(best.x, f, terms, free_kappa), best.fun


def extended(write: bool = True) -> dict:
    """The extended template's forms (``FORMS``) on the same stars, against the plain template: η², η₊², the centre's
    offset, the divergence; figure bs03 and numbers ``tdx``."""
    import matplotlib.pyplot as plt
    import study_support as support
    inp = dict(np.load(support.DATA / "template_injection" / "mocks.npz"))
    saved = np.load(support.DATA / "template_discrepancy.npz")
    res = {"plain": {k: saved[f"free_{k}"] for k in ("eta2", "eta2_plus", "nu_c_ratio", "kl", "profile")}}
    for name, (terms, free_kappa) in FORMS.items():
        rows = []
        for j, i in enumerate(saved["free_star"]):
            i = int(i)
            a, n = int(inp["start_N"][i]), int(inp["count_N"][i])
            terms_n = np.asarray(inp["terms_N"][a:a + n], float)
            nu_n = float(inp["nu_N"][i])
            f = frequency_grid(nu_n)
            p_n = psd_of_terms(terms_n, f)
            params, p_t, kl = project_extended(p_n, f, saved["free_params"][j], terms, free_kappa)
            d = p_n - p_t
            total = np.trapezoid(p_n, f)
            rows.append({"eta2": np.trapezoid(np.abs(d), f) / total,
                         "eta2_plus": np.trapezoid(np.maximum(d, 0), f) / total,
                         "nu_c_ratio": float(np.exp(params[0]) / nu_n), "kl": kl,
                         "profile": np.interp(SHAPE_BINS, f / nu_n, d / p_n.max()),
                         "beta": np.exp(params[5:5 + len(terms)])})
        res[name] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        print(f"{name}: η² {np.median(res[name]['eta2']):.2f}, missing {np.median(res[name]['eta2_plus']):.2f}, "
              f"offset {np.median(np.log10(res[name]['nu_c_ratio'])):+.3f}", flush=True)
    words = {"plain": "Plain", "gran+env": "GranEnv", "all three": "Three", "gran+env, kappa free": "Kappa"}
    nums = {}
    for name, r in res.items():
        w = words[name]
        nums[f"tdx{w}Eta"] = f"{np.median(r['eta2']):.2f}"
        nums[f"tdx{w}EtaLow"], nums[f"tdx{w}EtaHigh"] = (f"{v:.2f}" for v in np.quantile(r["eta2"], [0.25, 0.75]))
        nums[f"tdx{w}Missing"] = f"{np.median(r['eta2_plus']):.2f}"
        nums[f"tdx{w}Offset"] = f"{np.median(np.log10(r['nu_c_ratio'])):+.3f}"
        nums[f"tdx{w}Kl"] = f"{np.median(r['kl']):.3f}"
        nums[f"tdx{w}Over"] = str(int(np.sum(r["eta2"] > 1)))
        if "beta" in r:
            for t, b in zip(FORMS[name][0], r["beta"].T, strict=True):
                nums[f"tdx{w}Beta{t.capitalize()}"] = f"{np.median(b):.2f}"
    big = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
           "legend.fontsize": 12}
    colours = {"plain": "tab:orange", "gran+env": "tab:blue", "all three": "tab:green",
               "gran+env, kappa free": "tab:purple"}
    with plt.rc_context(big):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for name, r in res.items():
            q = np.quantile(r["profile"], [0.25, 0.5, 0.75], axis=0)
            axes[0].fill_between(SHAPE_BINS, q[0], q[2], color=colours[name], alpha=0.15, lw=0)
            axes[0].plot(SHAPE_BINS, q[1], color=colours[name], lw=2.2, label=name)
            axes[1].hist(r["eta2"], np.linspace(0, 1.2, 37), histtype="step", lw=2.2, color=colours[name])
        axes[0].axhline(0, color="0.5", lw=1)
        axes[0].set(xlabel=r"$f/\nu_N$", ylabel="model N − template (of N's peak)", title="where it is wrong")
        axes[0].legend(frameon=False)
        axes[1].set(xlabel=r"$\eta^2$: power placed wrong", ylabel="Kepler giants", title="how much")
        fig.tight_layout()
        if write:
            fig.savefig(support.FIGURES / "bs03_extended_template.pdf", bbox_inches="tight")
        plt.close(fig)
    if write:
        support.replace_numbers("tdx", nums)
    return {"res": res, "numbers": nums}


def tail_numbers() -> dict:
    """Numbers ``tdt``: how many stars the projection overshoots (η² > 1: the template placing more power than the
    star has), from the saved results (``read``'s ``template_discrepancy.npz``)."""
    import study_support as support
    z = np.load(support.DATA / "template_discrepancy.npz")
    nums = {f"tdt{t.capitalize()}Over": str(int(np.sum(z[f"{t}_eta2"] > 1))) for t in ("free", "fixed")}
    support.replace_numbers("tdt", nums)
    return nums


if __name__ == "__main__" and "--extended" in sys.argv[1:]:
    print(extended()["numbers"])
elif __name__ == "__main__":
    out = read()
    print(out["numbers"], tail_numbers())
