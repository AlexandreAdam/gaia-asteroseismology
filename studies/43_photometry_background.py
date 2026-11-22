"""
Study 43: how a red giant looks through the filters, from first principles (lab notebook A38).

The background T1.7's decisions need (A34): what the photometric bands are, where a red giant's light and its
molecular bands fall in them, how temperature and dust change the colours, and why some bands give the luminosity, some
the temperature, and some the extinction. Nothing here is fitted; it draws real filter curves over real model spectra
and computes colours, bolometric corrections and extinction coefficients the way synthetic photometry does.

**The inputs** (``data/background/``, downloaded 2026-11-21, not committed):
  filters/   the response curves of Gaia DR3 G, BP, RP, Kepler, 2MASS J, H, K_s and WISE W1, W2, and their Vega zero
             points (SVO Filter Profile Service; Rodrigo & Solano 2020).
  phoenix/   PHOENIX-ACES model spectra (Husser et al. 2013), solar metallicity, at five giants' (T_eff, log g):
             4800/2.5 (a Kepler red giant), 4300/1.5 and 3900/1.0 (T1's luminous giants), 3500/0.5 and 3200/0.0 (the
             coolest M giants, near the tip, where TiO dominates the optical).

**Synthetic photometry.** A band of response R(λ) records the flux density averaged over it, weighted by photons for
a photon counter (Gaia, Kepler, 2MASS) or by energy for a bolometer-like detector (WISE, as SVO defines them),

    ⟨f_λ⟩ = ∫ f_λ R λ dλ / ∫ R λ dλ   (photons),      ⟨f_λ⟩ = ∫ f_λ R dλ / ∫ R dλ   (energy),

converted to f_ν at the pivot wavelength (⟨f_ν⟩ = ⟨f_λ⟩ λ_p² / c), and a Vega magnitude is m = −2.5 log₁₀(⟨f_ν⟩/ZP).
Colours are differences of magnitudes, so they do not depend on the star's radius or distance. The bolometric correction
BC_x = M_bol − M_x follows from the surface flux F alone (the radius cancels):

    BC_x = M_bol,⊙ + 2.5 log₁₀( ⟨F_ν⟩_x L_⊙ / (4π d₁₀² σ T_eff⁴ ZP_x) ),   d₁₀ = 10 pc.

**Dust.** The extinction law A_λ/A_V of Cardelli, Clayton & Mathis (1989), R_V = 3.1, from 0.3 to 3.3 µm, and the
mid-infrared ratios A_λ/A_K of Indebetouw et al. (2005) at 3.6 and 4.5 µm. A band's extinction for a given star is
A_x = −2.5 log₁₀(⟨f 10^(−0.4 A_λ)⟩_x / ⟨f⟩_x): it depends on the star's spectrum, since a broad band's mean
wavelength moves to the red as the star cools.

Figures (``figures/``): ak01 the bands; ak02 the five spectra with the bands and their features; ak03 the optical,
where TiO sits; ak04 colours and bolometric corrections against T_eff, the models against blackbodies; ak05 the
extinction law with the bands; ak06 temperature and dust in a colour–colour diagram, with DR3's giants (study 42's
match). Numbers: prefix ``bg``.

Usage:

    python studies/43_photometry_background.py
"""
from __future__ import annotations

import json

import numpy as np
import study_support as support

ROOT = support.DATA / "background"
FILTERS = ("GAIA3.Gbp", "GAIA3.G", "GAIA3.Grp", "Kepler.K", "2MASS.J", "2MASS.H", "2MASS.Ks", "WISE.W1", "WISE.W2")
LABEL = {"GAIA3.Gbp": "BP", "GAIA3.G": "G", "GAIA3.Grp": "RP", "Kepler.K": "Kepler", "2MASS.J": "J", "2MASS.H": "H",
         "2MASS.Ks": r"$K_s$", "WISE.W1": "W1", "WISE.W2": "W2"}
MODELS = ((4800, 2.5, "Kepler giant"), (4300, 1.5, "luminous giant"), (3900, 1.0, "luminous giant"),
          (3500, 0.5, "M giant (TiO)"), (3200, 0.0, "M giant (TiO)"))
C_ANGSTROM = 2.998e18                       # c [Å s⁻¹]
SIGMA, L_SUN, PC = 5.6704e-5, 3.828e33, 3.0857e18      # cgs
M_BOL_SUN, LOGG_SUN, T_SUN, NUMAX_SUN = 4.74, 4.438, 5777.0, 3090.0
MASS = 1.2                                   # a typical giant's mass [M_⊙], for each model's log L
R_V = 3.1
INDEBETOUW = {3.6: 0.56, 4.5: 0.43}          # A_λ / A_K (Indebetouw et al. 2005)
# Where the features sit [µm] (approximate band heads and centres)
TIO = (0.4761, 0.4954, 0.5167, 0.5448, 0.5862, 0.6159, 0.6651, 0.7054, 0.7589, 0.8432)
FEATURES = (("TiO", 0.62), ("H$^-$ min.", 1.6), ("H$_2$O", 1.4), ("H$_2$O", 1.9), ("CO", 2.29), ("H$_2$O", 2.7),
            ("SiO", 4.0), ("CO", 4.6))


def filters() -> dict:
    """Each band: wavelength [Å], response (peak 1), detector type (1 photons, 0 energy), zero point [Jy], pivot [Å]."""
    meta = json.loads((ROOT / "filters" / "meta.json").read_text())
    out = {}
    for f in FILTERS:
        z = np.load(ROOT / "filters" / f"{f}.npz")
        w, r = z["wavelength_angstrom"], np.clip(z["response"], 0, None)
        out[f] = {"w": w, "r": r / r.max(), "photon": meta[f]["DetectorType"] == 1, "zp": meta[f]["ZeroPoint"],
                  "pivot": meta[f]["WavelengthPivot"]}
    return out


def spectrum(teff: int, logg: float) -> tuple[np.ndarray, np.ndarray]:
    """A PHOENIX surface flux F_λ [erg s⁻¹ cm⁻² Å⁻¹] on its wavelength grid [Å], 0.3–6 µm."""
    from astropy.io import fits
    w = fits.getdata(ROOT / "phoenix" / "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits").astype(float)
    f = fits.getdata(ROOT / "phoenix" / f"lte{teff:05d}-{logg:.2f}-0.0.fits").astype(float) * 1e-8   # per cm → per Å
    keep = (w > 3000) & (w < 60000)
    return w[keep], f[keep]


def blackbody(w, teff):
    """π B_λ(T) [erg s⁻¹ cm⁻² Å⁻¹]: a blackbody's surface flux."""
    wc = w * 1e-8
    return np.pi * 2 * 6.626e-27 * 2.998e10**2 / wc**5 / np.expm1(6.626e-27 * 2.998e10 / (wc * 1.381e-16 * teff)) * 1e-8


def band_flux(band: dict, w, f) -> float:
    """⟨f_ν⟩ in the band [erg s⁻¹ cm⁻² Hz⁻¹] (module docstring)."""
    r = np.interp(w, band["w"], band["r"], left=0, right=0)
    weight = r * w if band["photon"] else r
    mean_flam = np.trapezoid(f * weight, w) / np.trapezoid(weight, w)
    return mean_flam * band["pivot"] ** 2 / C_ANGSTROM


def magnitude(band, w, f) -> float:
    return -2.5 * np.log10(band_flux(band, w, f) / (band["zp"] * 1e-23))


def bolometric_correction(band, w, f, teff) -> float:
    return M_BOL_SUN + 2.5 * np.log10(band_flux(band, w, f) * L_SUN
                                      / (4 * np.pi * (10 * PC) ** 2 * SIGMA * teff**4 * band["zp"] * 1e-23))


def extinction_curve(w_angstrom):
    """A_λ/A_V (Cardelli et al. 1989, R_V = 3.1) for 0.3–3.3 µm; NaN outside."""
    x = 1e4 / np.asarray(w_angstrom, float)                     # µm⁻¹
    a, b = np.full_like(x, np.nan), np.full_like(x, np.nan)
    ir = (x >= 0.3) & (x < 1.1)
    a[ir], b[ir] = 0.574 * x[ir] ** 1.61, -0.527 * x[ir] ** 1.61
    op = (x >= 1.1) & (x <= 3.3)
    y = x[op] - 1.82
    a[op] = (1 + 0.17699 * y - 0.50447 * y**2 - 0.02427 * y**3 + 0.72085 * y**4 + 0.01979 * y**5 - 0.77530 * y**6
             + 0.32999 * y**7)
    b[op] = (1.41338 * y + 2.28305 * y**2 + 1.07233 * y**3 - 5.38434 * y**4 - 0.62251 * y**5 + 5.30260 * y**6
             - 2.09002 * y**7)
    return a + b / R_V


def extinction_law(w_angstrom):
    """A_λ/A_V over 0.3–6 µm: Cardelli et al. to 2.2 µm, then a smooth join through Indebetouw et al.'s mid-infrared
    ratios (scaled by the law's A_K), flat beyond 4.5 µm."""
    w = np.asarray(w_angstrom, float)
    out = extinction_curve(np.clip(w, 3031, 22000))         # the UV below 0.3 µm: held at its 0.3 µm value
    a_k = float(extinction_curve(np.array([21600.0]))[0])
    lam = np.array([2.16, 3.6, 4.5, 6.0])
    val = a_k * np.array([1.0, INDEBETOUW[3.6], INDEBETOUW[4.5], INDEBETOUW[4.5]])
    far = w > 21600
    out[far] = np.exp(np.interp(np.log(w[far] / 1e4), np.log(lam), np.log(val)))
    return out


def band_extinction(band, w, f, a_v: float = 1.0) -> float:
    """A_x for this star's spectrum behind A_V of dust (module docstring)."""
    dimmed = f * 10 ** (-0.4 * a_v * extinction_law(w))
    return -2.5 * np.log10(band_flux(band, w, dimmed) / band_flux(band, w, f))


def smooth(w, f, resolution: float = 400.0):
    """F_λ binned to a constant resolving power (for the eye)."""
    edges = np.exp(np.arange(np.log(w[0]), np.log(w[-1]), 1 / resolution))
    idx = np.digitize(w, edges)
    s = np.bincount(idx, f, minlength=len(edges) + 1)
    n = np.bincount(idx, minlength=len(edges) + 1)
    ok = n > 0
    centres = np.concatenate([[w[0]], 0.5 * (edges[1:] + edges[:-1]), [w[-1]]])
    return centres[ok[: len(centres)]], (s / np.maximum(n, 1))[ok][: ok[: len(centres)].sum()]


def numax(teff, logg):
    """ν_max [µHz] from the scaling relation."""
    return NUMAX_SUN * 10 ** (logg - LOGG_SUN) * (teff / T_SUN) ** -0.5


def log_luminosity(teff, logg, mass=MASS):
    """log₁₀ L/L_⊙ of a star of this T_eff, log g and mass: L ∝ M T_eff⁴ / g."""
    return np.log10(mass) + 4 * np.log10(teff / T_SUN) - (logg - LOGG_SUN)


BIG = {"font.size": 16, "axes.labelsize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 14}
BAND_COLOUR = {"GAIA3.Gbp": "#3B6FB6", "GAIA3.G": "#2CA02C", "GAIA3.Grp": "#D62728", "Kepler.K": "0.3",
               "2MASS.J": "#9467BD", "2MASS.H": "#8C564B", "2MASS.Ks": "#E377C2", "WISE.W1": "#FF7F0E",
               "WISE.W2": "#BCBD22"}
MODEL_COLOUR = ("#1F77B4", "#2CA02C", "#FF7F0E", "#D62728", "#7F0000")


def log_micron_axis(ax, lo=0.3, hi=5.5):
    ax.set_xscale("log")
    ticks = [t for t in (0.3, 0.4, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(lo, hi)
    ax.set_xlabel(r"wavelength [$\mu$m]")


def shade_bands(ax, bands, keys=None, alpha=0.12, labels=True, y=1.02):
    for k in keys or [k for k in FILTERS if k != "Kepler.K"]:
        b = bands[k]
        ax.fill_between(b["w"] / 1e4, 0, b["r"], color=BAND_COLOUR[k], alpha=alpha, lw=0,
                        transform=ax.get_xaxis_transform())
        if labels:
            ax.text(b["pivot"] / 1e4, y, LABEL[k], color=BAND_COLOUR[k], ha="center", va="bottom", fontsize=13,
                    transform=ax.get_xaxis_transform())


def fig_bands(bands, path):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(12, 4.2))
        for k in FILTERS:
            b = bands[k]
            if k == "Kepler.K":
                ax.plot(b["w"] / 1e4, b["r"], color="0.3", ls="--", lw=1.5)
                continue
            ax.fill_between(b["w"] / 1e4, 0, b["r"], color=BAND_COLOUR[k], alpha=0.35, lw=0)
            ax.plot(b["w"] / 1e4, b["r"], color=BAND_COLOUR[k], lw=1.5)
            ax.text(b["pivot"] / 1e4, 1.04, LABEL[k], color=BAND_COLOUR[k], ha="center", fontsize=16)
        ax.text(0.47, 0.55, "Kepler", color="0.3", fontsize=13, ha="center")
        for x, name in ((0.55, "Gaia (optical)"), (1.6, "2MASS (near-infrared)"), (4.0, "WISE (mid-infrared)")):
            ax.text(x, 1.22, name, ha="center", fontsize=15)
        log_micron_axis(ax)
        ax.set(ylim=(0, 1.32), ylabel="response (peak = 1)")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def fig_spectra(bands, spectra, path):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(len(MODELS), 1, figsize=(12, 13), sharex=True)
        for ax, (teff, logg, kind), c in zip(axes, MODELS, MODEL_COLOUR, strict=True):
            w, f = spectra[(teff, logg)]
            ws, fs = smooth(w, f)
            norm = fs.max()
            shade_bands(ax, bands, labels=ax is axes[0], alpha=0.07)
            ax.plot(ws / 1e4, fs / norm, color=c, lw=1.2)
            bb = blackbody(ws, teff) / norm             # the same surface: the same total flux, σT⁴
            ax.plot(ws / 1e4, bb, color="k", ls=":", lw=1.4)
            ax.text(0.99, 0.85, rf"{teff} K, $\log g$ {logg}: {kind}, $\nu_{{\rm max}}\approx${numax(teff, logg):.2g}"
                    r" $\mu$Hz", transform=ax.transAxes, ha="right", fontsize=14)
            ax.set(ylim=(0, max(1.15, 1.05 * bb.max())), yticks=[])
        top = axes[-1]
        for i, (name, x) in enumerate(sorted(FEATURES, key=lambda t: t[1])):
            top.annotate(name, (x, 0.0), xytext=(x, -0.3 if i % 2 == 0 else -0.55), textcoords=("data", "axes fraction"),
                         ha="center", fontsize=13, arrowprops={"arrowstyle": "-", "color": "0.4", "lw": 0.8},
                         xycoords=("data", "axes fraction"))
        log_micron_axis(axes[-1])
        axes[-1].xaxis.set_label_coords(0.5, -0.75)
        axes[len(MODELS) // 2].set_ylabel(r"flux $F_\lambda$ (model's peak = 1); dotted: blackbody, same $T_{\rm eff}$")
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.12)
        fig.savefig(path)
        plt.close(fig)


def fig_optical(bands, spectra, path):
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(12, 5))
        shade_bands(ax, bands, keys=["GAIA3.Gbp", "GAIA3.G", "GAIA3.Grp"], alpha=0.1)
        for (teff, logg, _), c in zip(MODELS, MODEL_COLOUR, strict=True):
            w, f = spectra[(teff, logg)]
            ws, fs = smooth(w, f, 800)
            sel = (ws > 3300) & (ws < 10500)
            ax.plot(ws[sel] / 1e4, fs[sel] / fs[sel].max(), color=c, lw=1.3, label=f"{teff} K")
        for x in TIO:
            ax.axvline(x, color="0.5", lw=0.7, ls="--")
        ax.text(0.6, 1.1, "TiO band heads (dashed)", ha="center", fontsize=14, color="0.3")
        ax.set(xlim=(0.33, 1.05), ylim=(0, 1.2), xlabel=r"wavelength [$\mu$m]", ylabel=r"$F_\lambda$ (peak = 1)")
        ax.legend(loc="lower right", frameon=True, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def colours_table(bands, spectra):
    """Per model and per blackbody of the same T_eff: the colours and BCs used in the chapter."""
    def mags(w, f, teff):
        m = {k: magnitude(bands[k], w, f) for k in FILTERS}
        bc = {k: bolometric_correction(bands[k], w, f, teff) for k in ("GAIA3.G", "2MASS.Ks")}
        return {"BP-RP": m["GAIA3.Gbp"] - m["GAIA3.Grp"], "G-Ks": m["GAIA3.G"] - m["2MASS.Ks"],
                "J-Ks": m["2MASS.J"] - m["2MASS.Ks"], "H-W2": m["2MASS.H"] - m["WISE.W2"],
                "BC_G": bc["GAIA3.G"], "BC_K": bc["2MASS.Ks"]}
    rows = []
    for teff, logg, _ in MODELS:
        w, f = spectra[(teff, logg)]
        rows.append({"teff": teff, "logg": logg, "model": mags(w, f, teff), "blackbody": mags(w, blackbody(w, teff), teff)})
    return rows


def fig_colours(rows, path):
    import matplotlib.pyplot as plt
    t = np.array([r["teff"] for r in rows])
    with plt.rc_context(BIG):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        for key, c in (("G-Ks", "#2CA02C"), ("BP-RP", "#3B6FB6"), ("J-Ks", "#9467BD"), ("H-W2", "#BCBD22")):
            label = {"G-Ks": r"$G-K_s$", "BP-RP": "BP$-$RP", "J-Ks": r"$J-K_s$", "H-W2": r"$H-W2$"}[key]
            axes[0].plot(t, [r["model"][key] for r in rows], "o-", color=c, lw=2, ms=7, label=label)
            axes[0].plot(t, [r["blackbody"][key] for r in rows], ":", color=c, lw=1.5)
        axes[0].set(xlabel=r"$T_{\rm eff}$ [K]", ylabel="colour [mag]", xlim=(4900, 3100))
        axes[0].legend(frameon=False, loc="upper left")
        axes[0].set_title("colours (dotted: blackbody)")
        for key, c, label in (("BC_G", "#2CA02C", r"BC$_G$"), ("BC_K", "#E377C2", r"BC$_K$")):
            axes[1].plot(t, [r["model"][key] for r in rows], "o-", color=c, lw=2, ms=7, label=label)
            axes[1].plot(t, [r["blackbody"][key] for r in rows], ":", color=c, lw=1.5)
        axes[1].axhline(0, color="0.6", lw=0.8)
        axes[1].set(xlabel=r"$T_{\rm eff}$ [K]", ylabel="bolometric correction [mag]", xlim=(4900, 3100))
        axes[1].legend(frameon=False, loc="lower left")
        axes[1].set_title(r"$M_{\rm bol} = M_x + {\rm BC}_x$")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def fig_extinction(bands, path):
    import matplotlib.pyplot as plt
    w = np.exp(np.linspace(np.log(3000), np.log(55000), 600))
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(12, 4.6))
        shade_bands(ax, bands, alpha=0.12)
        ax.plot(w / 1e4, extinction_law(w), color="k", lw=2)
        for x, r in INDEBETOUW.items():
            ax.plot(x, r * float(extinction_curve(np.array([21600.0]))[0]), "ks", ms=7)
        ax.set_yscale("log")
        log_micron_axis(ax)
        ax.set(ylim=(0.02, 2.2), ylabel=r"$A_\lambda / A_V$")
        ax.text(0.98, 0.85, "the same dust dims\nblue light far more", transform=ax.transAxes, ha="right", fontsize=15)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def fig_colour_colour(rows, coeff, path):
    """J − K_s against G − K_s: the temperature sequence and the dust arrow, with DR3's matched giants."""
    import matplotlib.pyplot as plt
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(8, 6))
        mfile = support.DATA / "infrared-match-dr3-v0" / "summary" / "match.npz"
        if mfile.exists():
            m, s = np.load(mfile), np.load(support.DATA / "dr3_rehearsal" / "sample.npz")
            gk = s["phot_g_mean_mag"] - m["wise_k_m_2mass"]
            jk = m["wise_j_m_2mass"] - m["wise_k_m_2mass"]
            hi = np.abs(s["b"]) > 30
            for sel, c, lab in ((~hi, "0.75", r"DR3 giants, $|b|<30^\circ$"), (hi, "0.35", r"$|b|>30^\circ$ (little dust)")):
                ax.scatter(gk[sel], jk[sel], s=1, color=c, lw=0, rasterized=True, label=lab)
        gk_m = [r["model"]["G-Ks"] for r in rows]
        jk_m = [r["model"]["J-Ks"] for r in rows]
        ax.plot(gk_m, jk_m, "-", color="k", lw=2)
        for (teff, _, _), x, y, c in zip(MODELS, gk_m, jk_m, MODEL_COLOUR, strict=True):
            ax.plot(x, y, "o", color=c, ms=10, zorder=5)
            ax.text(x - 0.15, y + 0.03, f"{teff} K", ha="right", fontsize=13, color=c)
        e_gk = coeff["GAIA3.G"] - coeff["2MASS.Ks"]
        e_jk = coeff["2MASS.J"] - coeff["2MASS.Ks"]
        x0, y0 = 5.0, 0.62
        ax.annotate("", xy=(x0 + 2 * e_gk, y0 + 2 * e_jk), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "->", "lw": 2.5, "color": "#8C564B"})
        ax.text(x0 + e_gk, y0 + e_jk - 0.08, r"dust, $A_V = 2$", color="#8C564B", fontsize=14, ha="left")
        ax.text(2.6, 1.42, "cooler $\\rightarrow$", fontsize=14)
        ax.set(xlim=(1.5, 8.5), ylim=(0.5, 1.6), xlabel=r"$G - K_s$ [mag]", ylabel=r"$J - K_s$ [mag]")
        ax.legend(loc="lower right", frameon=False, markerscale=8)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)


def numbers(bands, spectra, rows, coeff_hot, coeff_cool, coeff_mid) -> dict:
    fmt = lambda x, d=2: f"{x:.{d}f}"                                   # noqa: E731
    out = {}
    for tag, r in zip(("Hot", "Warm", "Mid", "Cool", "Cold"), rows, strict=True):
        m = r["model"]
        out[f"bgGK{tag}"], out[f"bgJK{tag}"], out[f"bgBR{tag}"] = fmt(m["G-Ks"]), fmt(m["J-Ks"]), fmt(m["BP-RP"])
        out[f"bgBCG{tag}"], out[f"bgBCK{tag}"] = fmt(m["BC_G"]), fmt(m["BC_K"])
        out[f"bgNumax{tag}"] = f"{numax(r['teff'], r['logg']):.2g}"
        out[f"bgLogL{tag}"] = f"{log_luminosity(r['teff'], r['logg']):.1f}"
        bb = r["blackbody"]
        out[f"bgGKbb{tag}"], out[f"bgBRbb{tag}"] = fmt(bb["G-Ks"]), fmt(bb["BP-RP"])
    for tag, c in (("Hot", coeff_hot), ("Cold", coeff_cool)):
        for k, name in (("GAIA3.G", "G"), ("GAIA3.Gbp", "BP"), ("GAIA3.Grp", "RP"), ("2MASS.J", "J"),
                        ("2MASS.H", "H"), ("2MASS.Ks", "K"), ("WISE.W2", "W")):
            out[f"bgA{name}{tag}"] = fmt(c[k])
        out[f"bgEGK{tag}"] = fmt((c["GAIA3.G"] - c["2MASS.Ks"]) / c["2MASS.Ks"], 1)
    # where the light is: the fraction of the bolometric flux at λ < 1 µm and the wavelength of the peak
    for tag, (teff, logg, _) in zip(("Hot", "Cold"), (MODELS[0], MODELS[-1]), strict=True):
        w, f = spectra[(teff, logg)]
        out[f"bgOptical{tag}"] = f"{100 * np.trapezoid(f[w < 1e4], w[w < 1e4]) / np.trapezoid(f, w):.0f}"
        ws, fs = smooth(w, f)
        out[f"bgPeak{tag}"] = f"{ws[np.argmax(fs)] / 1e4:.2f}"
    # the temperature sensitivity of G − K_s between the two luminous models [K per mag]
    r1, r2 = rows[1], rows[2]
    out["bgSlopeGK"] = f"{(r1['teff'] - r2['teff']) / (r2['model']['G-Ks'] - r1['model']['G-Ks']):.0f}"
    out["bgSlopeJK"] = f"{(r1['teff'] - r2['teff']) / (r2['model']['J-Ks'] - r1['model']['J-Ks']):.0f}"
    # in the J − K_s against G − K_s plane: the temperature track's slope between neighbouring models, and dust's
    gk = [r["model"]["G-Ks"] for r in rows]
    jk = [r["model"]["J-Ks"] for r in rows]
    for tag, i in (("Warm", 0), ("Mid", 1), ("Cool", 2), ("Cold", 3)):
        out[f"bgTrack{tag}"] = fmt((jk[i + 1] - jk[i]) / (gk[i + 1] - gk[i]))
    out["bgDustSlope"] = fmt((coeff_mid["2MASS.J"] - coeff_mid["2MASS.Ks"]) / (coeff_mid["GAIA3.G"] - coeff_mid["2MASS.Ks"]))
    out["bgEGKperAV"] = fmt(coeff_mid["GAIA3.G"] - coeff_mid["2MASS.Ks"])
    out["bgRjce"] = fmt(coeff_mid["2MASS.Ks"] / (coeff_mid["2MASS.H"] - coeff_mid["WISE.W2"]))
    out["bgAGoverAK"] = f"{coeff_mid['GAIA3.G'] / coeff_mid['2MASS.Ks']:.0f}"
    for k, name in (("GAIA3.G", "G"), ("GAIA3.Gbp", "BP"), ("GAIA3.Grp", "RP"), ("Kepler.K", "Kp"), ("2MASS.J", "J"),
                    ("2MASS.H", "H"), ("2MASS.Ks", "K"), ("WISE.W1", "WOne"), ("WISE.W2", "WTwo")):
        b = bands[k]
        on = b["w"][b["r"] > 0.1]
        out[f"bgPivot{name}"] = f"{b['pivot'] / 1e4:.2f}"
        out[f"bgRange{name}"] = f"{on.min() / 1e4:.2f}--{on.max() / 1e4:.2f}"
    return out


def main():
    import matplotlib.pyplot as plt  # noqa: F401
    support.apply_style()
    bands = filters()
    spectra = {(t, g): spectrum(t, g) for t, g, _ in MODELS}
    rows = colours_table(bands, spectra)
    coeff_hot = {k: band_extinction(bands[k], *spectra[MODELS[0][:2]]) for k in FILTERS}
    coeff_cool = {k: band_extinction(bands[k], *spectra[MODELS[-1][:2]]) for k in FILTERS}
    coeff_mid = {k: band_extinction(bands[k], *spectra[MODELS[2][:2]]) for k in FILTERS}
    fig_bands(bands, support.FIGURES / "ak01_bands.pdf")
    fig_spectra(bands, spectra, support.FIGURES / "ak02_giant_spectra.pdf")
    fig_optical(bands, spectra, support.FIGURES / "ak03_optical_tio.pdf")
    fig_colours(rows, support.FIGURES / "ak04_colours_bc.pdf")
    fig_extinction(bands, support.FIGURES / "ak05_extinction.pdf")
    fig_colour_colour(rows, coeff_mid, support.FIGURES / "ak06_colour_colour.pdf")
    out = numbers(bands, spectra, rows, coeff_hot, coeff_cool, coeff_mid)
    support.replace_numbers("bg", out)
    for r in rows:
        print(r["teff"], {k: round(v, 2) for k, v in r["model"].items()}, "| bb", {k: round(v, 2) for k, v in r["blackbody"].items()})
    print(out)


if __name__ == "__main__":
    main()
