"""
Study 74: what Gaia's sampling can tell of a luminous giant's spectrum (T1.6a, the Fisher study; lab notebook A56).

The nested template was chosen so that Δν could be read from the data; Kepler's luminous giants (study 72) and OGLE's
(study 73) look little like it. Whether that matters depends on what DR4's epochs can see. A light curve is Gaussian,
y ~ N(0, K), so the questions have exact answers on the epochs themselves (``validation.misspecification``), with each
Kepler star's best-fitting spectrum (study 72's T+b: the template plus a free Harvey background, fitted to four years of
Kepler) as the truth, on DR4's epochs at Kepler's field (63, ``data/dr4_sampling.npz``, ``t_b70``) with T1's epoch error:

  (A) sensitivity by band: the true spectrum S(f) cut into bands b of f/ν_max (0.5 dex, from 0.01 to 10, and one band
      below and one above, so that they sum to the whole spectrum), each band's power a free factor e^{θ_b}:

          K = Σ_b e^{θ_b} K_b + σ² I,   K_b(τ) = ∫_b S(f) cos(2π f τ) df,   F_bb' = ½ tr(K⁻¹ K_b K⁻¹ K_b'),

      at θ = 0; σ(θ_b) = √(F⁻¹)_bb is how well the epochs measure the band's power (marginal: all bands free), 1/√F_bb if
      only that band were free;
  (B) Δν: the template fitted to the truth (its pseudo-true parameters, the KL's minimum) and its Fisher matrix there:
      the marginal errors on log₁₀ c (the Δν factor) and log₁₀ ν_c;
  (C) the bias: the template's pseudo-true ν_c against Kepler's ν_max, the error a perfect fit at Gaia's cadence would
      make on these stars.

With ``--ogle``, the same with OGLE's fits as the truth (study 73: each star's best model by BIC, its LSP included where
it has one) on DR4's LMC epochs, the template fitted with its LSP term where the truth has one. Numbers ``gsn…`` (Kepler)
and ``gso…`` (OGLE), figures bi01–bi04. On the laptop, minutes each:

    python studies/74_gaia_sensitivity.py
    python studies/74_gaia_sensitivity.py --ogle
    python studies/74_gaia_sensitivity.py --figures
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

SIGMA = 4.0e-3                                    # T1's epoch error, relative flux
EDGES = 10 ** np.arange(-2.0, 1.0001, 0.5)        # bands in f/ν_max (0.5 dex: 63 epochs cannot separate finer)
N_STARS = 40
MICROHERTZ_PER_DAY = 1e6 / 86400.0
F_MAX = 5.0                                       # d⁻¹: the spectrum's top for the integrals
F_MIN = 1e-5                                      # d⁻¹


def _study72():
    spec = importlib.util.spec_from_file_location("s72", Path(__file__).with_name("72_kepler_luminous.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def epochs(field: str = "b70") -> np.ndarray:
    return np.sort(np.load(support.DATA / "dr4_sampling.npz")[f"t_{field}"].astype(float))


def _study73():
    spec = importlib.util.spec_from_file_location("s73", Path(__file__).with_name("73_ogle_lmc.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def band_covariances(modes, t, numax: float) -> tuple[np.ndarray, np.ndarray]:
    """K_b on the epochs for every band (module docstring, (A)): Gauss–Legendre on subintervals no wider than a quarter
    of the shortest cosine's period over the epochs' lags, the integrand the truth's one-sided spectrum. Returns
    (K_b (bands, n, n), the bands' edges in f/ν_max, the outer ones included)."""
    from gaia_asteroseismology.conventions import one_sided_psd
    from gaia_asteroseismology.stars.star_model import kernel_from_modes
    kern = kernel_from_modes(modes)
    tau = np.abs(t[:, None] - t[None, :])
    lags, inv = np.unique(np.round(tau, 6), return_inverse=True)
    edges = np.concatenate([[F_MIN / numax], EDGES, [F_MAX / numax]])
    width = 0.25 / max(lags.max(), 1.0)
    xg, wg = np.polynomial.legendre.leggauss(4)
    out = []
    for lo, hi in zip(edges[:-1] * numax, edges[1:] * numax, strict=True):
        n_sub = max(int(np.ceil((hi - lo) / width)), 1)
        a = np.linspace(lo, hi, n_sub + 1)
        mid, half = 0.5 * (a[1:] + a[:-1]), 0.5 * (a[1:] - a[:-1])
        f = (mid[:, None] + half[:, None] * xg[None, :]).ravel()
        w = (half[:, None] * wg[None, :]).ravel() * one_sided_psd(kern, f)
        k = np.zeros(lags.size)
        for start in range(0, f.size, 4096):
            k += np.cos(2 * np.pi * np.outer(lags, f[start:start + 4096])) @ w[start:start + 4096]
        out.append(k[inv].reshape(tau.shape))
    return np.array(out), edges


def band_sensitivity(K_b: np.ndarray, sigma: float = SIGMA) -> tuple[np.ndarray, np.ndarray]:
    """(marginal σ(θ_b), conditional 1/√F_bb) of the bands' log powers (module docstring, (A))."""
    K = K_b.sum(axis=0) + sigma**2 * np.eye(K_b.shape[1])
    A = np.array([np.linalg.solve(K, kb) for kb in K_b])
    F = 0.5 * np.einsum("aij,bji->ab", A, A)
    cond = 1.0 / np.sqrt(np.maximum(np.diag(F), 1e-300))
    marg = np.sqrt(np.maximum(np.diag(np.linalg.pinv(F, rcond=1e-12)), 0.0))
    return marg, cond


def template_at(modes, t, numax: float, rms: float, sigma: float = SIGMA, lsp=None) -> dict:
    """(B) and (C): the template's pseudo-true parameters against the truth on the epochs (three starts in ν_c: at ν_max,
    half and twice it), the KL there, and the marginal Fisher errors on log₁₀ ν_c and log₁₀ c."""
    from gaia_asteroseismology.stars.star_model import kernel_from_modes
    from gaia_asteroseismology.validation.misspecification import PARAMETERS, TemplateFit
    tau = np.abs(t[:, None] - t[None, :])
    from gaia_asteroseismology.validation.misspecification import LSP as LSP_NAMES
    K_true = kernel_from_modes(modes).get_value(tau) + sigma**2 * np.eye(t.size)
    fit = TemplateFit(t, np.full(t.size, sigma), free=PARAMETERS + (LSP_NAMES if lsp is not None else ()),
                      lsp=lsp is not None)
    best = None
    for f0 in (1.0, 0.5, 2.0):
        nu0 = np.log10(numax * f0)
        hold = {"log_nu_c": nu0, "log_linewidth": nu0 - 1.0, "shape": 0.5, "log_dnu_factor": 0.0,
                "log_amplitude": np.log10(rms), "error_scale": 1.0, "jitter": 0.0}
        bounds = [(nu0 - 1.0, nu0 + 1.0), (nu0 - 5.0, nu0 + 0.2), (0.0, 1.0), (-1.0, 1.0), (-5.0, 0.0)]
        if lsp is not None:                         # the LSP's start at the truth's, bounded by the model's prior
            hold.update({"log_lsp_amplitude": np.log10(lsp.sigma), "log_lsp_frequency": -np.log10(lsp.period),
                         "log_lsp_quality": np.log10(lsp.Q)})
            bounds += [(-4.0, 0.0), (-np.log10(4000.0), -np.log10(300.0)), (0.0, np.log10(30.0))]
        try:
            p, value = fit.pseudo_true(K_true, hold, bounds=bounds)
        except (ValueError, FloatingPointError):
            continue
        if best is None or value < best[1]:
            best = (p, value, hold)
    p, value, hold = best
    cov = np.linalg.pinv(fit.fisher(p, hold), rcond=1e-12)
    err = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return {"log_nu_c": float(p[0]), "kl": value, "sigma_log_nu_c": float(err[0]),
            "sigma_log_dnu_factor": float(err[3]), "shape": float(p[2]), "quality": float(10 ** (p[0] - p[1])),
            "p": [float(v) for v in p]}


def run(n: int = N_STARS) -> list[dict]:
    """(A)–(C) for ``n`` Kepler stars spanning ν_max (study 72's comparison, T+b as the truth)."""
    s72 = _study72()
    rows = json.loads((s72.OUT / "compare.json").read_text())
    rows = sorted(rows, key=lambda r: r["numax_kepler_uhz"])
    pick = [rows[i] for i in np.unique(np.round(np.linspace(0, len(rows) - 1, n)).astype(int))]
    t = epochs()
    out = []
    for k, r in enumerate(pick):
        p = np.asarray(r["fits"]["T+b"]["p"])
        modes = s72.model_modes("T+b", p)
        numax = r["numax_kepler_uhz"] / MICROHERTZ_PER_DAY
        K_b, edges = band_covariances(modes, t, numax)
        marg, cond = band_sensitivity(K_b)
        rms = float(np.sqrt(sum(m.sigma**2 for m in modes)))
        tmpl = template_at(modes, t, numax, rms)
        out.append({"kic": r["kic"], "numax_uhz": r["numax_kepler_uhz"], "edges": edges.tolist(),
                    "marginal": marg.tolist(), "conditional": cond.tolist(),
                    "band_power": [float(np.trace(kb) / t.size) for kb in K_b], "rms": rms, **tmpl,
                    "bias_dex": tmpl["log_nu_c"] - np.log10(numax)})
        print(f"{k + 1}/{len(pick)} KIC {r['kic']} ν_max {r['numax_kepler_uhz']:.2f}: bias {out[-1]['bias_dex']:+.2f} "
              f"dex, σ(log ν_c) {tmpl['sigma_log_nu_c']:.2f}, σ(log c) {tmpl['sigma_log_dnu_factor']:.2f}", flush=True)
        (support.DATA / "gaia_sensitivity.json").write_text(json.dumps(out))
    return out


def run_truth(model: str = "P", n: int = 60) -> list[dict]:
    """The template recovered at DR4's epochs (``template_at``: KL-nearest, Fisher errors) when the truth is study 72's
    fit of ``model`` to Kepler (a comb with Δν = ν_c / n explicit), for ``n`` stars spanning ν_max; against the truth's
    ν_c and Δν and Yu et al.'s. Saved to ``gaia_sensitivity_{model}.json``."""
    from gaia_asteroseismology.stars.solar_like import large_separation
    s72 = _study72()
    rows = sorted([r for r in json.loads((s72.OUT / "compare.json").read_text()) if "P" in r["fits"]],
                  key=lambda r: r["numax_kepler_uhz"])          # the comb's 60 stars, whichever model is the truth
    z = np.load(support.DATA / "dr3_rehearsal" / "kepler_yu20.npz")
    yu_dnu = {int(k): float(d) for k, d in zip(z["KIC"], z["Dnu"], strict=True)}
    pick = [rows[i] for i in np.unique(np.round(np.linspace(0, len(rows) - 1, n)).astype(int))]
    t = epochs()
    out_file = support.DATA / f"gaia_sensitivity_{model}.json"
    out = []
    for k, r in enumerate(pick):
        p = np.asarray(r["fits"][model]["p"])
        modes = s72.model_modes(model, p)
        nu_true = 10 ** p[0]
        dnu_true = nu_true / 10 ** p[3]
        rms = float(np.sqrt(sum(m.sigma**2 for m in modes)))
        tmpl = template_at(modes, t, nu_true, rms)
        nu_rec = 10 ** tmpl["log_nu_c"]
        dnu_rec = 10 ** tmpl["p"][3] * large_separation(nu_rec)
        out.append({"kic": r["kic"], "numax_uhz": r["numax_kepler_uhz"], "dnu_yu_uhz": yu_dnu.get(r["kic"], np.nan),
                    "nu_true_uhz": nu_true * MICROHERTZ_PER_DAY, "dnu_true_uhz": dnu_true * MICROHERTZ_PER_DAY,
                    "nu_rec_uhz": nu_rec * MICROHERTZ_PER_DAY, "dnu_rec_uhz": dnu_rec * MICROHERTZ_PER_DAY,
                    "bias_dex": float(np.log10(nu_rec / nu_true)), "dnu_ratio": float(dnu_rec / dnu_true),
                    "truth_p": p.tolist(), "rms": rms, **tmpl})
        print(f"{k + 1}/{len(pick)} KIC {r['kic']} ν_max {r['numax_kepler_uhz']:.2f}: ν_c {nu_true * MICROHERTZ_PER_DAY:.2f}"
              f" → {nu_rec * MICROHERTZ_PER_DAY:.2f} (σ {tmpl['sigma_log_nu_c']:.2f} dex); Δν {dnu_true * MICROHERTZ_PER_DAY:.3f}"
              f" → {dnu_rec * MICROHERTZ_PER_DAY:.3f} (σ(log c) {tmpl['sigma_log_dnu_factor']:.2f}); KL {tmpl['kl']:.2f}",
              flush=True)
        out_file.write_text(json.dumps(out))
    return out


TRUTH_LABEL = {"P": r"truth ($\ell$ = 0, 1, 2 comb)", "N": "truth (radial comb, N)"}


def truth_numbers(model: str = "P", prefix: str = "gtp") -> dict:
    """Chapter A57's numbers from ``run_truth``: by bin of the truth's ν_c, the share of stars whose ν_c Gaia measures
    (Fisher σ < 0.1 dex), the median |bias| and |bias|/σ among them, and for Δν the share measured (σ(log c) < 0.1) and,
    among those, within 15 % of the truth, near Δν/2 and near 2Δν; the KL."""
    rows = json.loads((support.DATA / f"gaia_sensitivity_{model}.json").read_text())
    failed = sum(r["kl"] >= 1e9 for r in rows)
    rows = [r for r in rows if r["kl"] < 1e9]
    out = {f"{prefix}Stars": str(len(rows)), f"{prefix}Failed": str(failed)}
    for k, (lo, hi) in enumerate(zip(NU_BINS[:-1], NU_BINS[1:], strict=True)):
        sel = [r for r in rows if lo <= r["nu_true_uhz"] < hi]
        w = prefix + "ABCD"[k]
        mnu = [r for r in sel if r["sigma_log_nu_c"] < 0.1]
        mdn = [r for r in sel if r["sigma_log_dnu_factor"] < 0.1]
        lr = np.log10([r["dnu_ratio"] for r in mdn]) if mdn else np.array([])
        out.update({f"{w}N": str(len(sel)), f"{w}NuMeasured": str(len(mnu)),
                    f"{w}Bias": f"{np.median([abs(r['bias_dex']) for r in mnu]):.2f}" if mnu else "--",
                    f"{w}Ratio": f"{np.median([abs(r['bias_dex']) / r['sigma_log_nu_c'] for r in mnu]):.1f}" if mnu else "--",
                    f"{w}AllBias": f"{np.median([r['bias_dex'] for r in sel]):+.2f}" if sel else "--",
                    f"{w}DnuMeasured": str(len(mdn)),
                    f"{w}DnuOne": str(int(np.sum(np.abs(lr) < 0.06))),
                    f"{w}DnuHalf": str(int(np.sum(np.abs(lr + np.log10(2)) < 0.06))),
                    f"{w}DnuDouble": str(int(np.sum(np.abs(lr - np.log10(2)) < 0.06))),
                    f"{w}Kl": f"{np.median([r['kl'] for r in sel]):.2f}" if sel else "--"})
    return out


def figure_truth_recovered(model: str = "P", n: int = 8):
    """bi05: for ``n`` stars across ν_max, the truth's spectrum (study 72's ``model`` fitted to Kepler, white floor
    apart) and the template recovered at DR4's epochs, over Kepler's spectrum (averaged), with Gaia's white level
    (2σ²T/N for N epochs over T days); the truth's ν_c and its comb of radial orders, and the recovered ν_c and side
    modes. bi06: the recovered ν_c and Δν against the truth's, star by star, with their Fisher errors."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from misspecification_figures import style

    from gaia_asteroseismology.conventions import one_sided_psd
    from gaia_asteroseismology.stars.solar_like import nested_template_modes
    from gaia_asteroseismology.stars.star_model import SHOMode, kernel_from_modes
    s72 = _study72()
    rows = [r for r in json.loads((support.DATA / f"gaia_sensitivity_{model}.json").read_text()) if r["kl"] < 1e9]
    pick = [rows[i] for i in np.unique(np.round(np.linspace(0.03, 0.97, n) * (len(rows) - 1)).astype(int))]
    t = epochs()
    gaia_white = 2 * SIGMA**2 * (t.max() - t.min()) / t.size
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    to = 1e12 / MICROHERTZ_PER_DAY
    with style(), plt.rc_context({"axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                                  "axes.titlesize": 12, "legend.fontsize": 11}):
        cols = 4
        nrow = int(np.ceil(len(pick) / cols))
        fig, axes = plt.subplots(nrow, cols, figsize=(4.4 * cols, 3.9 * nrow), squeeze=False)
        for j, r in enumerate(pick):
            a = axes[j // cols, j % cols]
            lc = s72.load(r["kic"])
            m = (lc["f"] > 0) & (lc["f"] * MICROHERTZ_PER_DAY < 30)
            f, power = lc["f"][m], lc["psd"][m]
            k = 20
            nb = f.size // k
            a.loglog(f[: nb * k].reshape(nb, k).mean(1) * MICROHERTZ_PER_DAY,
                     power[: nb * k].reshape(nb, k).mean(1) * to, color="0.8", lw=1.5, label="Kepler (averaged)")
            truth = one_sided_psd(kernel_from_modes(s72.model_modes(model, np.asarray(r["truth_p"]))), f)
            a.loglog(f * MICROHERTZ_PER_DAY, truth * to, color="k", lw=1.8, label=TRUTH_LABEL[model])
            p = r["p"]
            sg, f0, qq = nested_template_modes(10 ** p[0], 10 ** p[1], 10 ** p[4], p[2], 10 ** p[3])
            rec = one_sided_psd(kernel_from_modes([SHOMode(x, 1 / y, q) for x, y, q in zip(sg, f0, qq, strict=True)
                                                   if x > 0]), f)
            a.loglog(f * MICROHERTZ_PER_DAY, rec * to, color="tab:red", lw=1.8, label="template recovered at Gaia")
            a.axhline(gaia_white * to, color="tab:blue", ls="--", lw=1.2, label="Gaia's noise level")
            a.axvline(r["nu_true_uhz"], color="k", ls=":", lw=1.3)
            a.axvline(r["nu_rec_uhz"], color="tab:red", ls=":", lw=1.3)
            for sgn in (-1, 1):
                a.axvline(r["nu_rec_uhz"] + sgn * r["dnu_rec_uhz"], color="tab:red", ls=":", lw=0.8, alpha=0.6)
            band = (f * MICROHERTZ_PER_DAY > 0.05) & (f * MICROHERTZ_PER_DAY < 3 * r["nu_true_uhz"])
            low = min(np.percentile(truth[band], 5), gaia_white) * to / 10
            a.set(xlim=(0.05, 30), ylim=(low, max(truth[band].max(), gaia_white) * to * 5))
            a.xaxis.set_major_formatter(plain)
            a.xaxis.set_minor_formatter(NullFormatter())
            a.set_title(f"$\\nu_c$ {r['nu_true_uhz']:.2g}→{r['nu_rec_uhz']:.2g}, $\\Delta\\nu$ {r['dnu_true_uhz']:.2g}"
                        f"→{r['dnu_rec_uhz']:.2g} µHz")
            if j % cols == 0:
                a.set_ylabel(r"PSD [ppm$^2$/µHz]")
            if j // cols == nrow - 1:
                a.set_xlabel("frequency [µHz]")
        axes[0, 0].legend(frameon=False, loc="lower left", fontsize=9)
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bi05_truth_vs_recovered{'' if model == 'P' else '_' + model}.pdf", bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        nu = np.array([r["nu_true_uhz"] for r in rows])
        snu = np.array([r["sigma_log_nu_c"] for r in rows])
        sc = np.array([r["sigma_log_dnu_factor"] for r in rows])
        bias = np.array([r["bias_dex"] for r in rows])
        good = snu < 0.1
        ax[0].errorbar(nu[good], bias[good], yerr=snu[good], fmt="o", color="k", ms=5, elinewidth=1.2,
                       label=r"measured ($\sigma<0.1$ dex)")
        ax[0].plot(nu[~good], bias[~good], "o", mfc="none", mec="0.5", ms=5, label="not measured")
        ax[0].legend(frameon=False, loc="lower left", fontsize=12)
        ax[0].axhline(0, color="0.5", ls=":")
        ax[0].set(xscale="log", xlabel=r"truth's $\nu_c$ [µHz]", ylabel=r"$\log_{10}(\nu_c^{\rm rec}/\nu_c^{\rm true})$",
                  title=r"(a) $\nu_c$", ylim=(-1, 1))
        dr = np.log10([r["dnu_ratio"] for r in rows])
        good = sc < 0.1
        ax[1].errorbar(nu[good], dr[good], yerr=sc[good], fmt="o", color="k", ms=5, elinewidth=1.2)
        ax[1].plot(nu[~good], dr[~good], "o", mfc="none", mec="0.5", ms=5)
        for v, lab in ((0.0, ""), (np.log10(0.5), r"$\Delta\nu/2$"), (np.log10(2.0), r"$2\Delta\nu$")):
            ax[1].axhline(v, color="tab:red" if v else "0.5", ls=":")
            if lab:
                ax[1].text(nu.max() * 1.1, v, lab, va="center", fontsize=12, color="tab:red")
        ax[1].set(xscale="log", xlabel=r"truth's $\nu_c$ [µHz]", ylabel=r"$\log_{10}(\Delta\nu^{\rm rec}/\Delta\nu^{\rm true})$",
                  title=r"(b) $\Delta\nu$", ylim=(-1, 1))
        for a in ax:
            a.set_xticks([0.3, 0.5, 1, 2, 5])
            a.xaxis.set_major_formatter(plain)
            a.xaxis.set_minor_formatter(NullFormatter())
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bi06_recovered_vs_truth{'' if model == 'P' else '_' + model}.pdf", bbox_inches="tight")
        plt.close(fig)


NU_BINS = (0.0, 0.5, 1.0, 2.0, 100.0)
BIN_LABELS = ("$\\nu_{\\max}<0.5$ µHz", "0.5–1 µHz", "1–2 µHz", "$>2$ µHz")
BIN_COLOURS = ("tab:red", "tab:orange", "tab:green", "tab:blue")


def summary(rows: list[dict], key: str = "numax_uhz") -> list[dict]:
    """By bin of ν_max (or ν_c): the median |bias|, the Fisher errors on log₁₀ ν_c and log₁₀ c, |bias|/σ, the share of
    stars with σ(log₁₀ c) < 0.1, the KL, and the bands' median conditional and marginal errors."""
    out = []
    for lo, hi in zip(NU_BINS[:-1], NU_BINS[1:], strict=True):
        sel = [r for r in rows if lo <= r[key] < hi and np.isfinite(r["kl"])]
        if not sel:
            out.append({"n": 0})
            continue
        b = np.abs([r["bias_dex"] for r in sel])
        snu = np.array([r["sigma_log_nu_c"] for r in sel])
        sc = np.array([r["sigma_log_dnu_factor"] for r in sel])
        out.append({"n": len(sel), "bias": float(np.median(b)), "bias_max": float(np.max(b)),
                    "bias_signed": float(np.median([r["bias_dex"] for r in sel])),
                    "sigma_nu": float(np.median(snu)), "ratio": float(np.median(b / snu)),
                    "sigma_c": float(np.median(sc)), "c_measured": float(np.mean(sc < 0.1)),
                    "kl": float(np.median([r["kl"] for r in sel])),
                    "conditional": np.median([r["conditional"][1:-1] for r in sel], axis=0).tolist(),
                    "marginal": np.median([r["marginal"][1:-1] for r in sel], axis=0).tolist()})
    return out


def figures(rows: list[dict], tag: str = "kepler", key: str = "numax_uhz"):
    """bi01 (bi03 for OGLE): Gaia's sensitivity by band, the median conditional error on each band's log power against
    f/ν_max, one line per ν_max bin; bi02 (bi04): the template's pseudo-true bias on ν_c with its Fisher error (left),
    and the Fisher errors on log₁₀ ν_c and on the Δν factor (right), each star against its ν_max."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from misspecification_figures import style
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    summ = summary(rows, key)
    e = np.asarray(rows[0]["edges"])[1:-1]
    mids = np.sqrt(e[:-1] * e[1:])
    names = ("bi01", "bi02") if tag == "kepler" else ("bi03", "bi04")
    with style(), plt.rc_context({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
                                  "legend.fontsize": 12, "axes.titlesize": 14}):
        fig, a = plt.subplots(figsize=(7.5, 5.0))
        for b, lab, col in zip(summ, BIN_LABELS, BIN_COLOURS, strict=True):
            if b["n"]:
                a.plot(mids, b["conditional"], "o-", color=col, ms=8, lw=2, label=f"{lab} ({b['n']})")
        a.axhline(1.0, color="k", lw=1, ls="--")
        a.axhspan(1e-3, 0.3, color="tab:green", alpha=0.1, lw=0)
        a.set(xscale="log", yscale="log", xlabel=r"$f/\nu_{\max}$", ylabel=r"error on the band's $\ln P$",
              title="what DR4's epochs measure of the spectrum", ylim=(0.1, 300))
        a.xaxis.set_major_formatter(plain)
        a.yaxis.set_major_formatter(plain)
        a.legend(frameon=False, loc="upper center")
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"{names[0]}_band_sensitivity_{tag}.pdf", bbox_inches="tight")
        plt.close(fig)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
        nu = np.array([r[key] for r in rows])
        bias = np.array([r["bias_dex"] for r in rows])
        snu = np.array([r["sigma_log_nu_c"] for r in rows])
        sc = np.array([r["sigma_log_dnu_factor"] for r in rows])
        a1.errorbar(nu, bias, np.minimum(snu, 2.0), fmt="o", ms=6, color="k", ecolor="0.6", capsize=2)
        a1.axhline(0, color="k", lw=1)
        a1.set(xscale="log", xlabel=r"$\nu_{\max}$ [µHz]" if key == "numax_uhz" else r"$\nu_c$ [µHz]",
               ylabel=r"template's $\log_{10}\nu_c$ − truth's [dex]", title="the template's bias, ± its Fisher error",
               ylim=(-1, 1))
        a2.plot(nu, snu, "o", ms=7, color="tab:blue", label=r"$\sigma(\log_{10}\nu_c)$")
        a2.plot(nu, sc, "s", ms=7, color="tab:orange", label=r"$\sigma(\log_{10}c)$, the $\Delta\nu$ factor")
        a2.axhline(0.1, color="k", lw=1, ls="--")
        a2.set(xscale="log", yscale="log", xlabel=a1.get_xlabel(), ylabel="Fisher error [dex]",
               title="what a star's light curve measures", ylim=(1e-3, 100))
        for ax in (a1, a2):
            ax.xaxis.set_major_formatter(plain)
            ax.xaxis.set_minor_formatter(NullFormatter())
        a2.yaxis.set_major_formatter(plain)
        a2.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"{names[1]}_template_bias_{tag}.pdf", bbox_inches="tight")
        plt.close(fig)


def numbers(rows: list[dict], prefix: str, key: str = "numax_uhz") -> dict:
    jump = np.array([abs(r["bias_dex"]) > 3 * r["sigma_log_nu_c"] for r in rows])
    kl = np.array([r["kl"] for r in rows])
    rest = [r for r, j in zip(rows, jump, strict=True) if not j]
    out = {f"{prefix}Stars": str(len(rows)), f"{prefix}Jumps": str(int(jump.sum())),
           f"{prefix}JumpShare": f"{100 * jump.mean():.0f}",
           f"{prefix}JumpLow": f"{min(abs(r['bias_dex']) for r, j in zip(rows, jump, strict=True) if j):.2f}" if jump.any() else "--",
           f"{prefix}JumpHigh": f"{max(abs(r['bias_dex']) for r, j in zip(rows, jump, strict=True) if j):.2f}" if jump.any() else "--",
           f"{prefix}JumpKl": f"{np.median(kl[jump]):.1f}" if jump.any() else "--",
           f"{prefix}JumpFlagged": str(int((kl[jump] > 1).sum())),
           f"{prefix}RestKl": f"{np.median(kl[~jump]):.1f}",
           f"{prefix}RestBias": f"{np.median([abs(r['bias_dex']) for r in rest]):.4f}",
           f"{prefix}RestRatio": f"{np.median([abs(r['bias_dex']) / r['sigma_log_nu_c'] for r in rest]):.2f}",
           f"{prefix}Epochs": str(int(np.load(
        support.DATA / "dr4_sampling.npz")["t_b70" if prefix == "gsn" else "t_lmc"].size))}
    for k, b in enumerate(summary(rows, key)):
        w = f"{prefix}Bin{'ABCD'[k]}"
        out[f"{w}N"] = str(b["n"])
        if not b["n"]:
            continue
        out.update({f"{w}Bias": f"{b['bias']:.3f}", f"{w}BiasMax": f"{b['bias_max']:.2f}",
                    f"{w}BiasSigned": f"{b['bias_signed']:+.3f}", f"{w}SigmaNu": f"{b['sigma_nu']:.2f}",
                    f"{w}Ratio": f"{b['ratio']:.2f}", f"{w}SigmaC": f"{b['sigma_c']:.2f}",
                    f"{w}CMeasured": f"{100 * b['c_measured']:.0f}", f"{w}Kl": f"{b['kl']:.3f}"})
        for j, (c, m) in enumerate(zip(b["conditional"], b["marginal"], strict=True)):
            out[f"{w}Cond{'ABCDEF'[j]}"] = f"{c:.2g}"
            out[f"{w}Marg{'ABCDEF'[j]}"] = f"{m:.2g}"
    return out


def run_ogle() -> list[dict]:
    """(A)–(C) with OGLE's fits as the truth (study 73's comparison: each star's best model by BIC, its LSP included
    where it has one), on DR4's LMC epochs (``t_lmc``) with T1's epoch error; the template fitted with the LSP term
    whenever the truth has one; the reference the truth's own ν_c. OGLE's amplitudes are in I (G's somewhat larger)."""
    from types import SimpleNamespace

    from gaia_asteroseismology.stars.star_model import SHOMode
    s72, s73 = _study72(), _study73()
    here = SimpleNamespace(model_bounds=s72.model_bounds, model_modes=s72.model_modes)
    rows = json.loads((s73.OUT / "compare.json").read_text())
    t = epochs("lmc")
    out_file = support.DATA / "gaia_sensitivity_ogle.json"
    out = []
    for k, r in enumerate(rows):
        name = min(s73.GP_MODELS, key=lambda n, r=r: r["fits"][n]["bic"])
        p = np.asarray(r["fits"][name]["p"])
        modes, _, _ = s73.gp_parts(name, p, here)
        lsp = modes[-1] if name.endswith("+L") else None
        nu_c = 10 ** p[0]
        K_b, edges = band_covariances(modes, t, nu_c)
        marg, cond = band_sensitivity(K_b)
        rms = float(np.sqrt(sum(m.sigma**2 for m in (modes[:-1] if lsp is not None else modes))))
        try:
            tmpl = template_at(modes, t, nu_c, rms, lsp=lsp if isinstance(lsp, SHOMode) else None)
        except (TypeError, ValueError):
            continue
        out.append({"id": r["id"], "kind": r["kind"], "I": r["I"], "p1": r["p1"], "truth_model": name,
                    "nu_c_uhz": nu_c * MICROHERTZ_PER_DAY, "edges": edges.tolist(), "marginal": marg.tolist(),
                    "conditional": cond.tolist(), "rms": rms, **tmpl, "bias_dex": tmpl["log_nu_c"] - np.log10(nu_c)})
        print(f"{k + 1}/{len(rows)} {r['id']} ν_c {nu_c * MICROHERTZ_PER_DAY:.3f} µHz ({name}): bias "
              f"{out[-1]['bias_dex']:+.3f} dex, σ(log ν_c) {tmpl['sigma_log_nu_c']:.3f}, σ(log c) "
              f"{tmpl['sigma_log_dnu_factor']:.2f}", flush=True)
        out_file.write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    if "--truth" in sys.argv[1:]:
        run_truth(sys.argv[sys.argv.index("--truth") + 1])
    elif "--truth-figures" in sys.argv[1:]:
        figure_truth_recovered(sys.argv[sys.argv.index("--truth-figures") + 1])
        m_ = sys.argv[sys.argv.index("--truth-figures") + 1]
        support.replace_numbers("gt" + m_.lower(), truth_numbers(m_, "gt" + m_.lower()))
    elif "--ogle" in sys.argv[1:]:
        run_ogle()
    elif "--figures" in sys.argv[1:]:
        kep = json.loads((support.DATA / "gaia_sensitivity.json").read_text())
        figures(kep)
        support.replace_numbers("gsn", numbers(kep, "gsn"))
        ogle_file = support.DATA / "gaia_sensitivity_ogle.json"
        if ogle_file.exists():                       # the stars whose truth is not a template (T, T+L) test it
            og = [r for r in json.loads(ogle_file.read_text()) if r["truth_model"] not in ("T", "T+L")]
            figures(og, "ogle", "nu_c_uhz")
            support.replace_numbers("gso", numbers(og, "gso", "nu_c_uhz"))
    else:
        run()
