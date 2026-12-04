"""
Study 123: the RVS and XP spectra's extinction, what error it deserves, and which luminosity the red clump prefers
(PLAN T1.24; ``stars.spectral_labels``, ``stars.label_luminosity``; thermometer v5).

Thermometer v4 took T_eff from the spectra's labels and refit A₀ from G, BP, RP, J, H, K_s at that T_eff, through
MARCS's tables with holes at low log g. The labels also give E(B − V) from the whole XP spectrum (330–1050 nm),
fitted with T_eff. Two questions, from first principles (Alexandre, 2026-12-04):

**1. The extinction's error.** Three estimates of A₀ for the same stars, independent of each other: the labels'
(3.1 E(B − V)), APOGEE DR17's A_K from H − [4.5] (``AK_WISE``, the RJCE method: 2MASS and WISE, no Gaia), and our 3D
dust map at the star's distance (``dust-prior-list-v0``). Each is first put on the labels' scale (the median ratio at
A₀ > 0.9). With V_ab the robust variance of a − b, each one's own variance is the three-cornered hat's,

    σ_a² = (V_ab + V_ac − V_bc) / 2,

valid if the three errors are independent, in bins of A₀. The scale ratios (A_K/A₀ from the infrared against MARCS's
0.118) are the extinction law's: register row H4. The correlation of the labels' T_eff and A_K errors against APOGEE
says whether their covariance matters.

**2. Which luminosity.** The red clump is a standard candle: a correct (A₀, L) gives a clump whose L does not change
with A₀ and is as narrow as the stars allow. Stars of the clump are chosen on the spectra alone (T_eff 4 550–4 950 K,
log g 2.2–2.8, so never on any version's L), and the peak of their ℓ and its faint-side half-width compared (the giant branch, whose share
grows with A₀ under the magnitude limit, lies above the peak and pulls any median up) in bins of the labels' A₀ for

    v3      colours alone (T_eff and A₀ fitted together, the dust map's prior);
    v4      the spectra's T_eff, A₀ refit from the six bands given it;
    v5      the spectra's T_eff and A₀, ℓ from K_s (``label_luminosity``), predicted here from v4's ℓ as
            ℓ₅ = ℓ₄ + 0.4 (A_K(T, g, φ, A₀,labels) − A_K(T, g, φ, A₀,v4)) + 0.4 (BC_K(T₄) − BC_K(T₅)),
            exact where v4's T_eff and the labels' agree; once the run's slim copy is here (2026-12-04), v5's own ℓ.

Found (2026-12-04): the labels' A₀ error is ~0.05 mag up to A₀ ≈ 2, as they report, and ~0.1 above (where they report
0.055): σ_A = max(3.1 σ_E,rep, 0.05 A₀) (``spectral_labels.A0_FRACTION``); the infrared's 0.17–0.26 mag and the dust
map's 0.09–0.54 (three times its stated error). The clump's half-width stays 0.075–0.08 dex at every A₀ with the
spectra's extinction (v4, v5) and grows from 0.07 to 0.11 with v3's; v5 is v4 within ~0.01 dex (K_s hardly feels A₀).
Its peak still rises with A₀ (+0.025 dex/mag) and, at A₀ < 0.5, as the parallax falls: 1.76 above 1 mas, 1.80 at
0.3–0.5, 1.93 at 0.2–0.3: the parallax's zero point or the magnitude limit, the same for every version (open). The
numbers ``rxa``; the figures ``rxa01`` (each estimate's error by
A₀), ``rxa02`` (the clump's ℓ and width against A₀ for v3, v4 and v5) and ``rxa03`` (v4's HR diagram on its own
T_eff and on the spectra's).

Reads local copies only: the labels' cut, v3's and v4's slim copies, the pre-cut, the dust prior and APOGEE DR17.

Usage: ``python studies/123_rvsxp_extinction.py``
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import plot_style as ps  # noqa: E402
import study_support as support  # noqa: E402

THERMO_V3 = support.DATA / "runs" / "dr4-thermometer-v3" / "slim" / "thermometer.npz"
THERMO_V4 = support.DATA / "runs" / "dr4-thermometer-v4" / "slim" / "thermometer.npz"
THERMO_V5 = support.DATA / "runs" / "dr4-thermometer-v5" / "slim" / "thermometer.npz"   # the run's own ℓ, once fetched
DUST = support.DATA / "runs" / "dust-prior-list-v0" / "summary" / "dust_prior.npz"
A0_BINS = ((0.0, 0.3), (0.3, 0.9), (0.9, 2.0), (2.0, 6.0))
WORDS = ("One", "Two", "Three", "Four")
SCALE_FROM = 0.9                  # A₀ above which the scale ratios are taken
CLUMP_TEFF, CLUMP_LOGG = (4550.0, 4950.0), (2.2, 2.8)
CLUMP_A0 = np.arange(0.0, 2.51, 0.25)          # above 2.5, fewer than 1 600 clump stars a bin
RV = 3.1


def mad(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else np.nan


def triplets():
    """The labels' A₀, APOGEE's A_K and the dust map's A₀ for the clean labels matched to APOGEE in T1's band (study
    121's match), with the labels' reported error and the T_eff residual."""
    from astropy.io import fits
    s121 = importlib.import_module("121_rvsxp_error_model")
    lab, apo, m = s121.matched()
    with np.load(s121.PRECUT) as z:
        pre = {k: z[k] for k in ("source_id", "dr3_source_id")}
    r = s121._by_id(lab["source_id"], pre["source_id"])
    dr3 = np.where(r >= 0, pre["dr3_source_id"][np.maximum(r, 0)], -1)
    with fits.open(s121.APOGEE, memmap=True) as f:
        d = f[1].data
        a = {k: np.asarray(d[k]) for k in ("GAIAEDR3_SOURCE_ID", "AK_WISE", "ASPCAPFLAG", "SNR", "TEFF")}
    good = (((a["ASPCAPFLAG"].astype(np.int64) & (1 << 23)) == 0) & (a["SNR"] > 70) & np.isfinite(a["TEFF"])
            & (a["TEFF"] > 0))
    ra = s121._by_id(dr3, np.where(good, a["GAIAEDR3_SOURCE_ID"].astype(np.int64), -7))
    ak = np.where(ra >= 0, a["AK_WISE"][np.maximum(ra, 0)].astype(float), np.nan)
    ak[ak < -1] = np.nan                                                    # APOGEE's −9999
    with np.load(DUST) as z:
        du = {k: z[k] for k in ("source_id", "mean", "sd")}
    rd = s121._by_id(lab["source_id"].astype(np.int64), du["source_id"].astype(np.int64))
    dm = np.where(rd >= 0, du["mean"][np.maximum(rd, 0)], np.nan)
    ds = np.where(rd >= 0, du["sd"][np.maximum(rd, 0)], np.nan)
    ebv, ee = lab["rvsxp_ebv"].astype(float), lab["rvsxp_ebv_err"].astype(float)
    keep = (m & ~lab["rvsxp_is_contaminated"].astype(bool) & ~lab["rvsxp_has_spikes"].astype(bool) & np.isfinite(ak)
            & np.isfinite(ebv) & np.isfinite(dm))
    dt = lab["rvsxp_teff"].astype(float) - apo["TEFF"]
    return {"a_lab": RV * ebv[keep], "a_lab_rep": RV * ee[keep], "ak": ak[keep], "a_map": dm[keep],
            "a_map_sd": ds[keep], "dt": dt[keep]}


def hat(t: dict) -> tuple[dict, dict]:
    """Each estimate's own error by A₀ (module docstring), and the scale ratios."""
    a = t["a_lab"]
    hi = a > SCALE_FROM
    k_ir = float(np.median(t["ak"][hi] / a[hi]))                            # A_K / A₀ on the labels' scale
    k_map = float(np.median(a[hi] / t["a_map"][hi]))
    ir, mp = t["ak"] / k_ir, t["a_map"] * k_map
    rows = {}
    for (lo, up), w in zip(A0_BINS, WORDS, strict=True):
        s = (a >= lo) & (a < up)
        vab, vac, vbc = mad(a[s] - ir[s]) ** 2, mad(a[s] - mp[s]) ** 2, mad(ir[s] - mp[s]) ** 2
        rows[w] = {"range": (lo, up), "n": int(s.sum()),
                   "labels": float(np.sqrt(max((vab + vac - vbc) / 2, 0))),
                   "infrared": float(np.sqrt(max((vab + vbc - vac) / 2, 0))),
                   "map": float(np.sqrt(max((vac + vbc - vab) / 2, 0))),
                   "labels_reported": float(np.median(t["a_lab_rep"][s])),
                   "map_stated": float(k_map * np.median(t["a_map_sd"][s]))}
    clip = lambda v, c: np.clip(v - np.median(v), -c, c)               # noqa: E731
    corr = float(np.corrcoef(clip(t["dt"], 150.0), clip(t["ak"] - k_ir * a, 0.2))[0, 1])
    return rows, {"ak_per_a0": k_ir, "map_scale": k_map, "corr_teff_ak": corr, "n": int(a.size)}


def clump(photometry=None) -> dict:
    """The clump chosen on the spectra (module docstring); per version its ℓ, and the labels' A₀."""
    from gaia_asteroseismology.stars.spectral_labels import measurements
    from gaia_asteroseismology.stars.synthetic_photometry import SyntheticPhotometry
    s121 = importlib.import_module("121_rvsxp_error_model")
    with np.load(s121.LABELS) as z:
        lab = {k: z[k] for k in z.files}
    with np.load(THERMO_V3) as z:
        v3 = {k: z[k] for k in ("source_id", "ell", "status")}
    with np.load(THERMO_V4) as z:
        v4 = {k: z[k] for k in ("source_id", "ell", "status", "teff", "a0", "teff_source")}
    if not np.array_equal(v3["source_id"], v4["source_id"]):
        raise ValueError("v3's and v4's slim copies list different stars")
    r = s121._by_id(v4["source_id"], lab["source_id"])
    meas = measurements({k: np.asarray(v)[np.maximum(r, 0)] for k, v in lab.items() if k != "source_id"})
    ok = ((r >= 0) & meas["usable_a0"] & (v3["status"] == 0) & (v4["status"] == 0) & (v4["teff_source"] == 1)
          & (meas["teff"] >= CLUMP_TEFF[0]) & (meas["teff"] < CLUMP_TEFF[1]) & (meas["logg"] >= CLUMP_LOGG[0])
          & (meas["logg"] < CLUMP_LOGG[1]))
    sp = photometry or SyntheticPhotometry()
    t5, t4, g, f = meas["teff"][ok], v4["teff"][ok], meas["logg"][ok], meas["mh"][ok]
    a5, a4 = meas["a0"][ok], v4["a0"][ok]
    ak5 = sp.extinction("Ks", t5, g, f, a5 / RV, extrapolate=True)
    ak4 = sp.extinction("Ks", t5, g, f, a4 / RV, extrapolate=True)
    dbc = sp.bc("Ks", t4, g, f, 0.0) - sp.bc("Ks", t5, g, f, 0.0)
    ell5 = v4["ell"][ok] + 0.4 * (ak5 - ak4) + 0.4 * dbc
    predicted = True
    if THERMO_V5.exists():                       # v5's own ℓ (2026-12-04): the prediction kept for the comparison
        with np.load(THERMO_V5) as z:
            v5 = {k: z[k] for k in ("source_id", "ell", "status")}
        if not np.array_equal(v5["source_id"], v4["source_id"]):
            raise ValueError("v5's slim copy lists other stars than v4's")
        own = np.where(v5["status"][ok] == 0, v5["ell"][ok], np.nan)
        print(f"v5's own ℓ less the prediction: median {np.nanmedian(own - ell5):+.4f}, robust scatter "
              f"{mad(own - ell5):.4f} dex")
        ell5, predicted = own, False
    with np.load(s121.PRECUT) as z:
        pre = {k: z[k] for k in ("source_id", "parallax", "parallax_error")}
    if not np.array_equal(pre["source_id"], v4["source_id"]):
        raise ValueError("the pre-cut and the thermometer's slim copy list different stars")
    return {"a0": a5, "v3": v3["ell"][ok], "v4": v4["ell"][ok], "v5": ell5, "v5_predicted": predicted,
            "parallax": pre["parallax"][ok],
            "parallax_snr": (pre["parallax"] / pre["parallax_error"])[ok]}


def peak(ell, lo: float = 1.4, hi: float = 2.3, step: float = 0.005, smooth: float = 0.02) -> tuple[float, float]:
    """The clump's peak in ℓ and its half-width on the faint side: a histogram of step ``step`` smoothed by a Gaussian
    of ``smooth`` dex, its maximum, and the distance to where it falls to half below (the giant branch's tail lies
    above the peak, the faint side is the clump's own; the half width at half maximum)."""
    v = np.asarray(ell, float)
    v = v[np.isfinite(v) & (v > lo) & (v < hi)]
    if v.size < 200:
        return np.nan, np.nan
    edges = np.arange(lo, hi + step, step)
    h, _ = np.histogram(v, edges)
    x = 0.5 * (edges[1:] + edges[:-1])
    k = np.exp(-0.5 * (np.arange(-4 * smooth, 4 * smooth + step, step) / smooth) ** 2)
    d = np.convolve(h, k / k.sum(), "same")
    i = int(np.argmax(d))
    below = np.flatnonzero(d[:i] < 0.5 * d[i])
    if not below.size:
        return float(x[i]), np.nan
    j = below[-1]                                   # the last bin under half the peak, then linear to the crossing
    xh = x[j] + (0.5 * d[i] - d[j]) / (d[j + 1] - d[j]) * step
    return float(x[i]), float(x[i] - xh)


def clump_profile(c: dict) -> dict:
    """The clump's peak and its faint-side half-width per A₀ bin for each version (``peak``), and the peak's slope
    against A₀ (the median is pulled up by the giant branch, whose share grows with A₀ under the magnitude limit)."""
    centres = 0.5 * (CLUMP_A0[1:] + CLUMP_A0[:-1])
    out = {"centres": centres}
    for v in ("v3", "v4", "v5"):
        pk, wid, n = [], [], []
        for lo, up in zip(CLUMP_A0[:-1], CLUMP_A0[1:], strict=True):
            s = (c["a0"] >= lo) & (c["a0"] < up)
            n.append(int(s.sum()))
            a, b = peak(c[v][s])
            pk.append(a)
            wid.append(b)
        pk, wid = np.array(pk), np.array(wid)
        good = np.isfinite(pk)
        slope = float(np.polyfit(centres[good], pk[good], 1, w=np.sqrt(np.array(n)[good]))[0])
        out[v] = {"peak": pk, "width": wid, "n": np.array(n), "slope": slope,
                  "range": float(np.nanmax(pk) - np.nanmin(pk)), "width_low": float(np.nanmedian(wid[:4])),
                  "width_high": float(np.nanmedian(wid[-4:]))}
    return out


PARALLAX_BINS = ((1.0, 10.0), (0.5, 1.0), (0.3, 0.5), (0.2, 0.3))
LOW_A0 = 0.5


def clump_by_parallax(c: dict) -> list:
    """v5's clump peak and half-width by parallax at A₀ < ``LOW_A0`` (where extinction can move nothing): a peak that
    climbs as ϖ falls is the parallax's (a zero-point error, ~2/ln 10 · δϖ/ϖ in ℓ) or the magnitude limit's (the
    brighter clump stars kept at distance), not the extinction's."""
    rows = []
    for lo, up in PARALLAX_BINS:
        s = (c["a0"] < LOW_A0) & (c["parallax"] >= lo) & (c["parallax"] < up)
        rows.append(((lo, up), int(s.sum()), *peak(c["v5"][s])))
    return rows


def figures(rows: dict, prof: dict, write: bool = True):
    import matplotlib.pyplot as plt
    labels = {"v3": "v3: colours", "v4": r"v4: spectra's $T_{\rm eff}$", "v5": r"v5: spectra's $T_{\rm eff}$, $A_0$"}
    colours = {"v3": ps.COLOURS[5], "v4": ps.COLOURS[2], "v5": ps.COLOURS[0]}
    with ps.style():
        fig, ax = plt.subplots(figsize=(ps.WIDTH, 0.62 * ps.WIDTH))
        x = [0.5 * (r["range"][0] + r["range"][1]) for r in rows.values()]
        for key, lab, c, mk in (("labels", "RVS/XP spectra", ps.COLOURS[0], "o"),
                                ("infrared", "APOGEE, $H-[4.5]$", ps.COLOURS[3], "s"),
                                ("map", "3D dust map", ps.COLOURS[1], "^")):
            ax.plot(x, [r[key] for r in rows.values()], marker=mk, color=c, lw=2, ms=8, label=lab)
        ax.plot(x, [r["labels_reported"] for r in rows.values()], ls="--", color=ps.COLOURS[0], lw=1.5,
                label="spectra, as reported")
        ax.set_xlabel(r"Extinction $A_0$ from the spectra [mag]")
        ax.set_ylabel(r"Error in $A_0$ [mag]")
        ax.legend(frameon=False)
        ps.save(fig, "rxa01_extinction_errors.pdf", write)

        fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.48 * ps.WIDTH))
        for v in ("v3", "v4", "v5"):
            axs[0].plot(prof["centres"], prof[v]["peak"], marker="o", color=colours[v], lw=2, label=labels[v])
            axs[1].plot(prof["centres"], prof[v]["width"], marker="o", color=colours[v], lw=2)
        axs[0].set_ylabel(r"Clump's peak, $\log_{10}(L/L_\odot)$")
        axs[1].set_ylabel(r"Clump's half-width [dex]")
        for ax in axs:
            ax.set_xlabel(r"Extinction $A_0$ [mag]")
        axs[0].legend(frameon=False, fontsize="small")
        ps.save(fig, "rxa02_clump_luminosity.pdf", write)


def hr_figure(write: bool = True) -> dict:
    """rxa03: thermometer v4's HR diagram on its own (T_eff, ℓ), beside the spectra's T_eff on the same ℓ; and the
    stars whose written T_eff is not the spectra's (more than 10 K apart, or no usable labels), counted."""
    import matplotlib.pyplot as plt
    with np.load(THERMO_V4) as z:
        v4 = {k: z[k] for k in ("ell", "teff", "teff_obs", "teff_source", "status")}
    ok = v4["status"] == 0
    band = ok & ps.t1_inside(v4["teff"], v4["ell"])
    moved = ok & ~((v4["teff_source"] == 1) & (np.abs(v4["teff"] - v4["teff_obs"]) <= 10.0))
    with ps.style():
        fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.55 * ps.WIDTH), sharey=True)
        for ax, t, title in ((axs[0], v4["teff"], "v4's own $T_{\\rm eff}$"),
                             (axs[1], v4["teff_obs"], "the spectra's $T_{\\rm eff}$")):
            ps.hr_axes(ax, (3000, 6000), (1.0, 4.3))
            ps.hr_density(ax, t[ok], v4["ell"][ok], bins=(200, 200), colorbar=False)
            ps.t1_outline(ax)
            ax.set_title(title)
        axs[1].set_ylabel("")
        ps.save(fig, "rxa03_hr_v4.pdf", write)
    extra = {}
    if THERMO_V5.exists():                       # rxa04: v5's own HR diagram, beside v4's
        with np.load(THERMO_V5) as z:
            v5 = {k: z[k] for k in ("ell", "teff", "status", "filled")}
        ok5 = v5["status"] == 0
        band5 = ok5 & ps.t1_inside(v5["teff"], v5["ell"])
        with ps.style():
            fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.55 * ps.WIDTH), sharey=True)
            for ax, d, m, title in ((axs[0], v4, ok, "v4"), (axs[1], v5, ok5, "v5")):
                ps.hr_axes(ax, (3000, 6000), (1.0, 4.3))
                ps.hr_density(ax, d["teff"][m], d["ell"][m], bins=(200, 200), colorbar=False)
                ps.t1_outline(ax)
                ax.set_title(title)
            axs[1].set_ylabel("")
            ps.save(fig, "rxa04_hr_v5.pdf", write)
        extra = {"rxaFiveFitted": f"{int(ok5.sum()):,}".replace(",", r"\,"),
                 "rxaFiveBand": f"{int(band5.sum()):,}".replace(",", r"\,"),
                 "rxaFiveFilled": f"{int(v5['filled'][ok5].sum()):,}".replace(",", r"\,"),
                 "rxaFiveFilledBand": f"{int(v5['filled'][band5].sum()):,}".replace(",", r"\,")}
    return {**extra, "rxaMoved": f"{int(moved.sum()):,}".replace(",", r"\,"),
            "rxaMovedBand": f"{int((moved & band).sum()):,}".replace(",", r"\,"),
            "rxaBandFour": f"{int(band.sum()):,}".replace(",", r"\,")}


def main(write: bool = True) -> dict:
    rows, scale = hat(triplets())
    print(f"{scale['n']} stars with all three: A_K/A₀ {scale['ak_per_a0']:.3f} (MARCS 0.118), the map's scale "
          f"{scale['map_scale']:.2f}, corr(T_eff, A_K) {scale['corr_teff_ak']:+.2f}")
    nums = {"rxaN": f"{scale['n']:,}".replace(",", r"\,"), "rxaAkPerAzero": f"{scale['ak_per_a0']:.3f}",
            "rxaMapScale": f"{scale['map_scale']:.2f}", "rxaCorr": f"{scale['corr_teff_ak']:.2f}"}
    for w, r in rows.items():
        print(f"  A₀ {r['range'][0]}–{r['range'][1]}: n {r['n']}, labels {r['labels']:.3f} (reported "
              f"{r['labels_reported']:.3f}), infrared {r['infrared']:.3f}, map {r['map']:.3f} (stated {r['map_stated']:.3f})")
        nums.update({f"rxaBin{w}N": f"{r['n']:,}".replace(",", r"\,"), f"rxaBin{w}Labels": f"{r['labels']:.2f}",
                     f"rxaBin{w}Reported": f"{r['labels_reported']:.2f}", f"rxaBin{w}Infrared": f"{r['infrared']:.2f}",
                     f"rxaBin{w}Map": f"{r['map']:.2f}", f"rxaBin{w}MapStated": f"{r['map_stated']:.2f}"})
    c = clump()
    prof = clump_profile(c)
    nums["rxaClumpN"] = f"{c['a0'].size:,}".replace(",", r"\,")
    for v in ("v3", "v4", "v5"):
        p = prof[v]
        print(f"clump {v}: peak slope {p['slope']:+.3f} dex/mag, range of peaks {p['range']:.3f}, half-width "
              f"{p['width_low']:.3f} at A₀ < 1, {p['width_high']:.3f} at A₀ > 2")
        V = {"v3": "Vthree", "v4": "Vfour", "v5": "Vfive"}[v]
        nums.update({f"rxaClump{V}Slope": f"{p['slope']:+.3f}", f"rxaClump{V}Range": f"{p['range']:.3f}",
                     f"rxaClump{V}WidthLow": f"{p['width_low']:.3f}", f"rxaClump{V}WidthHigh": f"{p['width_high']:.3f}"})
    for (lo, up), n, pk, hw in clump_by_parallax(c):
        print(f"clump v5, A₀ < {LOW_A0}, parallax {lo}–{up} mas: n {n}, peak {pk:.3f}, half-width {hw:.3f}")
        w = {1.0: "One", 0.5: "Two", 0.3: "Three", 0.2: "Four"}[lo]
        nums.update({f"rxaPlx{w}N": f"{n:,}".replace(",", r"\,"), f"rxaPlx{w}Peak": f"{pk:.3f}"})
    figures(rows, prof, write)
    nums.update(hr_figure(write))
    if write:
        support.replace_numbers("rxa", nums)
    return {"rows": rows, "scale": scale, "clump": prof}


if __name__ == "__main__":
    main()
