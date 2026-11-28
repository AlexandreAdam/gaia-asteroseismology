"""
Study 79: can Gaia resolve Δν? Its sampling across the sky, the window function's argument, and what a prior recovers
(lab notebook A62; the question behind G1 of design/T1_model_simplification.md).

Before the Δν relation is dropped from T1's law (A59), the question is asked from first principles, without fits:

* **Gaia's sampling across the sky** (``--sampling``): the nominal DR4 scanning law at positions uniform on the sky
  (the epoch library, ``simulation.epoch_library``, DR3's gaps and the random transit loss included): each position's
  number of epochs and time span against ecliptic latitude, from the sparsest to the rare richest.
* **The window function** (``--windows``): W(f) = |Σ_n e^{2πi f t_n}|² / N² for a sparse, a typical and a rich position,
  with Δν_SR(ν_max) beside it; the frequency resolution 1/T, the modes' linewidth ν_max/Q, and the window's main alias
  (Gaia's 63-day precession) against Δν.
* **An information argument from the window** (``--information``): the expected periodogram of a star on its epochs is
  the window convolved with its spectrum, exactly, E P(f) = (1/N) Σ_nm K(t_n − t_m) cos 2πf(t_n − t_m) + noise; treating
  the periodogram's ordinates at f_k = k/T as independent exponentials (Whittle's approximation), the information on the
  template's parameters θ = (log ν_c, log Γ, log c, log A) is

      I_ij = Σ_k ∂_i ln E P(f_k) ∂_j ln E P(f_k),

  and σ(log c) = (I⁻¹)_cc^{1/2}, marginal over the others, as a function of ν_max, the sampling and the signal-to-noise
  ratio A/σ. Checked against the exact Fisher matrix of the time series (``validation.misspecification``) at a few
  points: the periodogram argument, which throws the phases away, should give no more information than the time series.

Laptop only. Usage:

    python studies/79_dnu_resolution.py --sampling --windows --information    # bm01–bm04, data/dnu_resolution.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

OUT = support.DATA / "dnu_resolution.json"
RECOVERY_OUT = support.DATA / "dnu_resolution_recovery.json"
MICROHERTZ_PER_DAY = 1e6 / 86400.0
N_POSITIONS = 3000
SEED = 79
PRECESSION = 63.0                     # d: Gaia's spin-axis precession period, the window's main alias
Q_MODES = (3.0, 18.0, 70.0)           # the richer model N's mode quality on Kepler's giants: 10th, 50th, 90th percentile
SNR = (1.0, 3.0, 10.0)                # A / σ
NUMAX = np.geomspace(0.05, 5.0, 14)   # µHz
SIGMA = 4e-3                          # T1's epoch error [relative flux]


def library_epochs():
    """The epoch library's positions, each drawn once with the transit loss: (ecliptic latitude, epochs list)."""
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    rng = np.random.default_rng(SEED)
    lib = build_epoch_library(N_POSITIONS, rng, split_seed=2026)
    lat = np.asarray(lib.lat)
    ts = [np.sort(np.asarray(lib.epochs(i, rng).t, float)) for i in range(len(lib))]
    return lat, ts


def sampling(res: dict) -> dict:
    lat, ts = library_epochs()
    n = np.array([t.size for t in ts])
    span = np.array([t.max() - t.min() if t.size > 1 else 0.0 for t in ts])
    gap = np.array([np.median(np.diff(t)) if t.size > 2 else np.nan for t in ts])
    pick = {}
    for name, q in (("sparse", 5), ("typical", 50), ("rich", 99)):
        target = np.percentile(n, q)
        pick[name] = int(np.argmin(np.abs(n - target)))
    res["sampling"] = {"lat": lat.tolist(), "n": n.tolist(), "span": span.tolist(), "gap": gap.tolist(),
                       "pick": pick, "percentiles": {str(q): float(np.percentile(n, q)) for q in (1, 5, 25, 50, 75, 95, 99)},
                       "max": int(n.max()), "min": int(n.min())}
    res["epochs"] = {k: ts[i].tolist() for k, i in pick.items()}
    return res


def window(t, f):
    """W(f) = |Σ e^{2πi f t}|² / N² on f [d⁻¹]."""
    ph = 2 * np.pi * f[:, None] * t[None, :]
    return (np.cos(ph).sum(1) ** 2 + np.sin(ph).sum(1) ** 2) / t.size**2


def windows(res: dict) -> dict:
    """Each picked position's window on 0–3 µHz, and per position on the sky the frequency of its highest window peak
    beyond the main lobe (the strongest alias) and that peak's height."""
    f = np.linspace(0.0005, 3.0, 6000) / MICROHERTZ_PER_DAY
    res["windows"] = {"f_uhz": (f * MICROHERTZ_PER_DAY).tolist(),
                      **{k: window(np.asarray(t), f).tolist() for k, t in res["epochs"].items()}}
    lat, ts = library_epochs()
    fa, ha = [], []
    g = np.linspace(0.02, 3.0, 3000) / MICROHERTZ_PER_DAY
    for t in ts[::5]:
        w = window(t, g)
        ok = g > 2.0 / (t.max() - t.min())                          # beyond the main lobe
        j = np.argmax(np.where(ok, w, 0))
        fa.append(float(g[j] * MICROHERTZ_PER_DAY))
        ha.append(float(w[j]))
    res["aliases"] = {"f_uhz": fa, "height": ha, "lat": lat[::5].tolist()}
    return res


def template_k(t, x) -> np.ndarray:
    """The nested template's covariance at x on the epochs t, in numpy (celerite2's SHO terms of the same modes;
    equal to ``validation.misspecification.template_covariance`` to 1e-12, without JAX's per-call overhead)."""
    from gaia_asteroseismology.stars.solar_like import nested_template_modes
    from gaia_asteroseismology.stars.star_model import SHOMode, kernel_from_modes
    nu_c, gamma, s, c, a = 10 ** x[0], 10 ** x[1], x[2], 10 ** x[3], 10 ** x[4]
    sig, nu0, q = nested_template_modes(nu_c, gamma, a, s, c)
    modes = [SHOMode(si, 1.0 / f, qq) for si, f, qq in zip(sig, nu0, q, strict=True) if si > 0]
    return kernel_from_modes(modes).get_value(np.abs(t[:, None] - t[None, :]))


def _ep(t, K, f):
    """E|Σ (y − ȳ) e^{−2πi f t}|² / N for y ~ N(0, K) (the mean removed)."""
    n = t.size
    c = np.eye(n) - 1.0 / n
    Kc = c @ K @ c
    ph = 2 * np.pi * f[:, None] * t[None, :]
    cs, sn = np.cos(ph), np.sin(ph)
    return (np.einsum("fi,ij,fj->f", cs, Kc, cs) + np.einsum("fi,ij,fj->f", sn, Kc, sn)) / n


def whittle_sigma_c(t, numax_uhz: float, q: float, snr: float, sigma: float = SIGMA, h: float = 1e-3) -> float:
    """σ(log₁₀ c) from the window argument (module docstring), the template at c = 1, s = 1."""
    nu = numax_uhz / MICROHERTZ_PER_DAY
    x0 = np.array([np.log10(nu), np.log10(nu / q), 1.0, 0.0, np.log10(snr * sigma)])
    span = t.max() - t.min()
    f = np.arange(1, int(min(3 * nu, 6.0 / MICROHERTZ_PER_DAY) * span) + 1) / span
    noise = np.eye(t.size) * sigma**2
    free = (0, 1, 3, 4)
    grads = []
    for i in free:
        lo, hi = x0.copy(), x0.copy()
        lo[i] -= h
        hi[i] += h
        p_lo = _ep(t, template_k(t, lo) + noise, f)
        p_hi = _ep(t, template_k(t, hi) + noise, f)
        grads.append((np.log(p_hi) - np.log(p_lo)) / (2 * h))
    G = np.array(grads)
    info = G @ G.T
    try:
        return float(np.sqrt(np.linalg.inv(info)[2, 2]))
    except np.linalg.LinAlgError:
        return np.inf


def fisher_sigma_c(t, numax_uhz: float, q: float, snr: float, sigma: float = SIGMA) -> float:
    """σ(log₁₀ c) from the exact Fisher matrix of the time series, same parameters free."""
    from gaia_asteroseismology.validation import misspecification as ms
    nu = numax_uhz / MICROHERTZ_PER_DAY
    x0 = np.array([np.log10(nu), np.log10(nu / q), 1.0, 0.0, np.log10(snr * sigma)])
    fit = ms.TemplateFit(t, np.full(t.size, sigma), free=("log_nu_c", "log_linewidth", "log_dnu_factor",
                                                          "log_amplitude"))
    hold = dict(zip(ms.PARAMETERS, x0, strict=True))
    F = fit.fisher(x0[[0, 1, 3, 4]], hold)
    try:
        return float(np.sqrt(np.linalg.inv(F)[2, 2]))
    except np.linalg.LinAlgError:
        return np.inf


def information(res: dict) -> dict:
    out = {}
    for name, t in res["epochs"].items():
        t = np.asarray(t)
        for q in Q_MODES:
            for snr in SNR:
                out[f"{name}/{q:g}/{snr:g}"] = [whittle_sigma_c(t, nm, q, snr) for nm in NUMAX]
        print(name, "done", flush=True)
    check = {}
    for name in res["epochs"]:
        t = np.asarray(res["epochs"][name])
        for nm in (0.1, 0.3, 1.0):
            check[f"{name}/{nm:g}"] = {"whittle": whittle_sigma_c(t, nm, 18.0, 3.0),
                                       "fisher": fisher_sigma_c(t, nm, 18.0, 3.0)}
    res["information"] = {"numax": NUMAX.tolist(), "sigma_c": out, "check": check}
    return res


PRIOR_SD = 0.1                        # dex: ν_max predicted from L, T_eff and the law (mass ~0.08, luminosity ~0.08 dex)
RECOVERY_NUMAX = (0.1, 0.3, 0.6, 1.0, 2.0, 3.0)
DRAWS = 40
GRID_NU = np.linspace(-1.0, 1.0, 401)          # log₁₀ ν_c offsets from the truth [dex]
GRID_C = np.linspace(-0.4, 0.4, 161)           # log₁₀ c [dex]


def _loglike_grid(t, y, sigma, x0, axis: int, grid):
    """The exact Gaussian log-likelihood of y on a grid of one template coordinate (the others at x0; mean removed)."""
    out = np.empty(grid.size)
    yc = y - y.mean()
    for k, v in enumerate(grid):
        x = x0.copy()
        x[axis] = v
        try:                        # a side mode below zero frequency: outside the template, no likelihood
            K = template_k(t, x) + sigma**2 * np.eye(t.size)
            L = np.linalg.cholesky(K)
        except (ValueError, np.linalg.LinAlgError):
            out[k] = -np.inf
            continue
        a = np.linalg.solve(L, yc)
        out[k] = -0.5 * a @ a - np.log(np.diag(L)).sum()
    return out


def alias_recovery(res: dict) -> dict:
    """For template draws (c = 1, s = 1, Q = 18) on the typical and the rich sampling, at ``RECOVERY_NUMAX`` and S/N 3
    and 10: the likelihood over log ν_c (Γ, A, c at the truth) and over log c (ν_c at the truth); how often its highest
    peak is the truth's (within 0.02 dex), with a flat prior and with the population-like prior (``PRIOR_SD``); and the
    information the likelihood adds to that prior on c (KL of the posterior from the prior, nats)."""
    rng = np.random.default_rng(SEED + 1)
    out = {}
    for name in ("typical", "rich"):
        t = np.asarray(res["epochs"][name])
        for nm in RECOVERY_NUMAX:
            for snr in (3.0, 10.0):
                nu = np.log10(nm / MICROHERTZ_PER_DAY)
                x0 = np.array([nu, nu - np.log10(18.0), 1.0, 0.0, np.log10(snr * SIGMA)])
                K = template_k(t, x0) + SIGMA**2 * np.eye(t.size)
                L = np.linalg.cholesky(K)
                flat, prior, flat_c, gain_c, examples = [], [], [], [], []
                for d in range(DRAWS):
                    y = L @ rng.standard_normal(t.size)
                    off = rng.normal(0, PRIOR_SD)                       # the prior's centre: the truth, scattered
                    ll = _loglike_grid(t, y, SIGMA, x0, 0, nu + GRID_NU)
                    lp = ll - 0.5 * ((GRID_NU - off) / PRIOR_SD) ** 2
                    flat.append(abs(GRID_NU[np.argmax(ll)]) < 0.02)
                    prior.append(abs(GRID_NU[np.argmax(lp)]) < 0.02)
                    lc = _loglike_grid(t, y, SIGMA, x0, 3, GRID_C)
                    flat_c.append(abs(GRID_C[np.argmax(lc)]) < 0.02)
                    pc = np.exp(lc - lc.max())
                    pc /= pc.sum()
                    gain_c.append(float(np.sum(pc * np.log(np.maximum(pc * GRID_C.size, 1e-300)))))
                    if d < 2:
                        examples.append({"ll": ll.tolist(), "lp": lp.tolist(), "lc": lc.tolist()})
                out[f"{name}/{nm:g}/{snr:g}"] = {"flat": float(np.mean(flat)), "prior": float(np.mean(prior)),
                                                 "flat_c": float(np.mean(flat_c)),
                                                 "gain_c": float(np.median(gain_c)), "examples": examples}
                print(name, nm, snr, round(np.mean(flat), 2), round(np.mean(prior), 2), round(np.mean(flat_c), 2),
                      round(float(np.median(gain_c)), 2), flush=True)
    res["recovery"] = {"numax": list(RECOVERY_NUMAX), "grid_nu": GRID_NU.tolist(), "grid_c": GRID_C.tolist(),
                       "cases": out}
    return res


def numbers(res: dict) -> dict:
    """The chapter's numbers, prefix ``dnr``."""
    from gaia_asteroseismology.stars.solar_like import large_separation
    smp, inf = res["sampling"], res["information"]
    nm = np.asarray(inf["numax"])
    out = {"dnrPositions": str(len(smp["n"])), "dnrEpochsMin": str(smp["min"]), "dnrEpochsMax": str(smp["max"]),
           **{f"dnrEpochs{w}": f"{smp['percentiles'][q]:.0f}" for q, w in (("5", "Five"), ("50", "Median"),
                                                                            ("95", "NinetyFive"), ("99", "NinetyNine"))},
           **{f"dnrPick{k.capitalize()}": str(smp["n"][i]) for k, i in smp["pick"].items()},
           "dnrPrecessionUhz": f"{MICROHERTZ_PER_DAY / PRECESSION:.3f}",
           "dnrResolutionUhz": f"{MICROHERTZ_PER_DAY / np.median(smp['span']):.4f}"}
    d = {v: large_separation(v / MICROHERTZ_PER_DAY) * MICROHERTZ_PER_DAY for v in (0.1, 0.3, 1.0)}
    out.update({"dnrDnuLow": f"{d[0.1]:.3f}", "dnrDnuMid": f"{d[0.3]:.3f}", "dnrDnuOne": f"{d[1.0]:.2f}"})
    nm_eq = float(np.interp(MICROHERTZ_PER_DAY / PRECESSION, [large_separation(v / MICROHERTZ_PER_DAY) * MICROHERTZ_PER_DAY
                                                             for v in nm], nm))
    out["dnrNumaxAtPrecession"] = f"{nm_eq:.1f}"
    for k in ("sparse", "typical", "rich"):
        for snr, w in ((3.0, "Three"), (10.0, "Ten")):
            v = np.asarray(inf["sigma_c"][f"{k}/18/{snr:g}"])
            for x, tag in ((0.3, "Low"), (1.0, "One"), (3.0, "High")):
                out[f"dnrSigC{k.capitalize()}{tag}{w}"] = f"{float(np.interp(np.log(x), np.log(nm), v)):.3f}"
    for key, c in inf["check"].items():
        name, x = key.split("/")
        tag = {"0.1": "Lowest", "0.3": "Low", "1": "One"}[x]
        out[f"dnrCheck{name.capitalize()}{tag}Whittle"] = f"{c['whittle']:.3f}"
        out[f"dnrCheck{name.capitalize()}{tag}Fisher"] = f"{c['fisher']:.3f}"
    if "recovery" in res:
        rec = res["recovery"]["cases"]
        for name in ("typical", "rich"):
            for x, tag in ((0.1, "Lowest"), (0.3, "Low"), (1.0, "One"), (3.0, "High")):
                for snr, w in ((3.0, "Three"), (10.0, "Ten")):
                    c = rec[f"{name}/{x:g}/{snr:g}"]
                    base = f"dnr{name.capitalize()}{tag}{w}"
                    out[base + "Flat"] = f"{100 * c['flat']:.0f}"
                    out[base + "Prior"] = f"{100 * c['prior']:.0f}"
                    out[base + "FlatC"] = f"{100 * c['flat_c']:.0f}"
                    out[base + "GainC"] = f"{c['gain_c']:.1f}"
        out["dnrAliasOffsetOne"] = f"{np.log10(1 + MICROHERTZ_PER_DAY / PRECESSION / 1.0):.2f}"
        out["dnrAliasOffsetLow"] = f"{np.log10(1 + MICROHERTZ_PER_DAY / PRECESSION / 0.3):.2f}"
        out["dnrPriorSd"] = f"{PRIOR_SD:g}"
    return out


def figures(res: dict):
    if RECOVERY_OUT.exists():
        res = {**res, **json.loads(RECOVERY_OUT.read_text())}
    """bm01: the epochs against ecliptic latitude and their distribution; bm02: three positions' windows with Δν_SR
    marked at several ν_max, and the strongest alias over the sky; bm03: σ(log c) from the window argument against
    ν_max, for the three samplings and three S/N (mode Q 18), with the exact Fisher's check."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from misspecification_figures import style

    from gaia_asteroseismology.stars.solar_like import large_separation
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    big = {"axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
           "axes.titlesize": 15}
    smp = res["sampling"]
    colours = {"sparse": "tab:orange", "typical": "k", "rich": "tab:blue"}
    with style(), plt.rc_context(big):
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        ax[0].plot(np.abs(smp["lat"]), smp["n"], ".", color="0.4", ms=3)
        for k, i in smp["pick"].items():
            ax[0].plot(abs(smp["lat"][i]), smp["n"][i], "o", ms=12, color=colours[k], label=f"{k}: {smp['n'][i]}")
        ax[0].set(xlabel=r"$|\beta|$, ecliptic latitude [deg]", ylabel="epochs (G, DR4)", title="(a) epochs over the sky")
        ax[0].legend(frameon=False, loc="upper left")
        ax[1].hist(smp["n"], bins=40, color="0.5")
        for q in ("5", "50", "95", "99"):
            ax[1].axvline(smp["percentiles"][q], color="k", ls=":")
            ax[1].text(smp["percentiles"][q], ax[1].get_ylim()[1] * 0.92, f" {q}%", fontsize=12)
        ax[1].set(xlabel="epochs", ylabel="positions", title=f"(b) {len(smp['n'])} positions, uniform on the sky")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bm01_gaia_epochs.pdf", bbox_inches="tight")
        plt.close(fig)
        w = res["windows"]
        fu = np.asarray(w["f_uhz"])
        fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        for a, k in zip(ax, ("sparse", "typical", "rich"), strict=True):
            a.plot(fu, w[k], color=colours[k], lw=1)
            for nm, yy in ((0.1, 0.9), (0.3, 0.72), (1.0, 0.9)):
                d = large_separation(nm / MICROHERTZ_PER_DAY) * MICROHERTZ_PER_DAY
                a.axvline(d, color="tab:red", ls="--", lw=1.2)
                a.text(d, yy, rf" $\Delta\nu$ at $\nu_{{\max}}$ = {nm:g} µHz", color="tab:red", fontsize=11)
            a.axvline(MICROHERTZ_PER_DAY / PRECESSION, color="0.4", ls=":", lw=1.5)
            a.text(MICROHERTZ_PER_DAY / PRECESSION, 0.55, " 1/(63 d)", color="0.3", fontsize=11)
            a.set(ylim=(0, 1), ylabel="window $W(f)$",
                  title=f"{k}: {smp['n'][smp['pick'][k]]} epochs, "
                  + rf"$|\beta|$ = {abs(smp['lat'][smp['pick'][k]]):.0f}$^\circ$")
        ax[-1].set(xlabel="frequency [µHz]", xlim=(0, 1.5))
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bm02_windows.pdf", bbox_inches="tight")
        plt.close(fig)
        if "information" in res:
            inf = res["information"]
            nmx = np.asarray(inf["numax"])
            fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
            for a, snr in zip(ax, SNR, strict=True):
                for k in ("sparse", "typical", "rich"):
                    a.plot(nmx, inf["sigma_c"][f"{k}/18/{snr:g}"], "o-", color=colours[k], label=k)
                for key, c in inf["check"].items():
                    if snr == 3.0:
                        name, nm = key.split("/")
                        a.plot(float(nm), c["fisher"], "*", ms=16, color=colours[name], mec="w")
                a.axhline(0.05, color="0.5", ls=":")
                a.set(xscale="log", yscale="log", xlabel=r"$\nu_{\max}$ [µHz]", title=rf"$A/\sigma$ = {snr:g}",
                      ylim=(3e-3, 10))
                a.xaxis.set_major_formatter(plain)
                a.xaxis.set_minor_formatter(NullFormatter())
            ax[0].set_ylabel(r"$\sigma(\log_{10} c)$ [dex]")
            ax[0].legend(frameon=False, loc="upper left")
            fig.tight_layout()
            fig.savefig(support.FIGURES / "bm03_dnu_information.pdf", bbox_inches="tight")
            plt.close(fig)

        if "recovery" in res:
            rec = res["recovery"]
            nmx = np.asarray(rec["numax"])
            fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
            for name, ls in (("typical", "-"), ("rich", "--")):
                for snr, c in ((3.0, "tab:orange"), (10.0, "k")):
                    cs = [rec["cases"][f"{name}/{nm:g}/{snr:g}"] for nm in nmx]
                    lab = f"{name}, $A/\\sigma$ = {snr:g}"
                    ax[0].plot(nmx, [x["flat"] for x in cs], "o" + ls, color=c, label=lab)
                    ax[1].plot(nmx, [x["prior"] for x in cs], "o" + ls, color=c, label=lab)
                    ax[2].plot(nmx, [x["gain_c"] for x in cs], "o" + ls, color=c, label=lab)
            ax[0].set(ylabel="share of stars", title=r"(a) $\nu_{\max}$: the likelihood's peak is the truth's")
            ax[1].set(title=r"(b) $\nu_{\max}$: with a 0.1-dex prior")
            ax[2].set(ylabel="nats", title=r"(c) $\Delta\nu$: what the light curve adds (KL)")
            for a in ax:
                a.set(xscale="log", xlabel=r"$\nu_{\max}$ [µHz]")
                a.xaxis.set_major_formatter(plain)
                a.xaxis.set_minor_formatter(NullFormatter())
            ax[0].set_ylim(0, 1.05)
            ax[1].set_ylim(0, 1.05)
            ax[2].axhline(1.0, color="0.5", ls=":")
            ax[0].legend(frameon=False, loc="lower left", fontsize=11)
            fig.tight_layout()
            fig.savefig(support.FIGURES / "bm04_alias_recovery.pdf", bbox_inches="tight")
            plt.close(fig)
            gx = np.asarray(rec["grid_nu"])
            gc = np.asarray(rec["grid_c"])
            fig, ax = plt.subplots(2, 3, figsize=(17, 8))
            for j, nm in enumerate((0.3, 1.0, 3.0)):
                ex = rec["cases"][f"typical/{nm:g}/10"]["examples"][0]
                ll, lp, lc = (np.asarray(ex[k]) for k in ("ll", "lp", "lc"))
                ax[0, j].plot(gx, ll - ll.max(), color="0.5", lw=1.5, label="likelihood")
                ax[0, j].plot(gx, lp - lp.max(), color="tab:red", lw=2, label="with the prior")
                ax[0, j].axvline(0, color="k", ls=":")
                ax[0, j].set(ylim=(-20, 1), xlabel=r"$\log_{10}\nu_c - \log_{10}\nu_{\max}$ [dex]",
                             title=rf"$\nu_{{\max}}$ = {nm:g} µHz, typical, $A/\sigma$ = 10")
                ax[1, j].plot(gc, lc - lc.max(), color="k", lw=1.5)
                ax[1, j].axvline(0, color="k", ls=":")
                ax[1, j].set(ylim=(-10, 1), xlabel=r"$\log_{10} c$ [dex]")
            ax[0, 0].set_ylabel(r"$\ln$ (relative)")
            ax[1, 0].set_ylabel(r"$\ln L$ in $c$ (relative)")
            ax[0, 0].legend(frameon=False, loc="lower left")
            fig.tight_layout()
            fig.savefig(support.FIGURES / "bm05_alias_examples.pdf", bbox_inches="tight")
            plt.close(fig)


if __name__ == "__main__":
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    if "--sampling" in sys.argv[1:]:
        res = sampling(res)
        OUT.write_text(json.dumps(res))
        print(res["sampling"]["percentiles"], res["sampling"]["min"], res["sampling"]["max"])
    if "--windows" in sys.argv[1:]:
        res = windows(res)
        OUT.write_text(json.dumps(res))
    if "--information" in sys.argv[1:]:
        res = information(res)
        OUT.write_text(json.dumps(res))
        print(json.dumps(res["information"]["check"], indent=1))
    if "--recovery" in sys.argv[1:]:            # its own file: it runs beside --information
        rec = alias_recovery({"epochs": res["epochs"]})
        RECOVERY_OUT.write_text(json.dumps({"recovery": rec["recovery"]}))
    if "--figures" in sys.argv[1:]:
        figures(res)
        full = {**res, **(json.loads(RECOVERY_OUT.read_text()) if RECOVERY_OUT.exists() else {})}
        support.replace_numbers("dnr", numbers(full))
