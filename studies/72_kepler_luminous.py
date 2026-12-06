"""
Study 72: is the nested template right for T1's large-amplitude giants? Kepler's luminous giants as the test (T1.6L;
lab notebook Q "The large-amplitude giants").

DR3 says at least a third of T1's stars are long-period variables at S/N ~10 (study 71). Before the network is
retrained, the template's shape is tested on real light curves of such stars. Kepler observed luminous giants
continuously for four years (Yu et al. 2020, MNRAS 493, 1388: 3213 stars, ν_max down to 0.4 µHz, their L), in a band
close to Gaia's G; its continuous data show the power spectrum directly, which Gaia's sparse sampling cannot.

  --fetch   200 of Yu et al. 2020's giants in T1's luminosities (log L ≥ 2.5; 1049 stars), 50 drawn at random (seed 72)
            in each of four bins of log L (2.5–2.7, 2.7–2.9, 2.9–3.1, ≥ 3.1; all of a bin if it holds fewer, the rest
            from the others), their KEPSEISMIC light curves and power spectra (García et al. 2011, 2014; MAST HLSP, the
            80-day filter, which keeps the long periods of these stars), into data/kepler_luminous/ (~90 MB), with
            selection.json (KIC, log L, ν_max, the catalogue's amplitude and period).

The tests (next): (a) each star's power spectrum against the template's at its ν_max and amplitude; (b) the template
fitted at Gaia's sampling (the light curves resampled to DR4's epochs) and its posterior predictive checks.

    python studies/72_kepler_luminous.py --fetch
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

OUT = support.DATA / "kepler_luminous"
SEED = 72
L_BINS = (2.5, 2.7, 2.9, 3.1, np.inf)
PER_BIN = 50
FILTER = "80d"
NAME = "kepler-luminous-v0"


def selection() -> list[dict]:
    """The 200 stars (module docstring)."""
    z = np.load(support.DATA / "dr3_rehearsal" / "kepler_yu20.npz")
    log_l = np.log10(np.where(z["L"].astype(float) > 0, z["L"].astype(float), np.nan))
    nu, amp = z["numax"].astype(float), z["Amp"].astype(float)
    ok = np.isfinite(log_l) & (log_l >= L_BINS[0]) & np.isfinite(nu) & (nu > 0) & np.isfinite(amp)
    rng = np.random.default_rng(SEED)
    chosen, spare = [], []
    for lo, hi in zip(L_BINS[:-1], L_BINS[1:], strict=True):
        pool = rng.permutation(np.flatnonzero(ok & (log_l >= lo) & (log_l < hi)))
        chosen += list(pool[:PER_BIN])
        spare += list(pool[PER_BIN:])
    short = PER_BIN * (len(L_BINS) - 1) - len(chosen)
    chosen += list(rng.permutation(spare)[:max(short, 0)])
    return [{"kic": int(z["KIC"][i]), "log_l": float(log_l[i]), "numax_uhz": float(nu[i]), "amp_ppm": float(amp[i]),
             "period_d": float(z["Period"][i]), "teff": float(z["Teff"][i])} for i in sorted(chosen)]


def fetch():
    """Each selected star's KEPSEISMIC light curve and power spectrum (the 80-day filter) from MAST."""
    from astroquery.mast import Observations
    OUT.mkdir(parents=True, exist_ok=True)
    stars = selection()
    (OUT / "selection.json").write_text(json.dumps(stars, indent=1))
    missing = []
    for k, s in enumerate(stars):
        name = f"kplr{s['kic']:09d}"
        want = [f"hlsp_kepseismic_kepler_phot_{name}-{FILTER}_kepler_v1_cor-filt-inp.fits",
                f"hlsp_kepseismic_kepler_phot_{name}-{FILTER}_kepler_v1_cor-psd-filt-inp.fits"]
        if all((OUT / f).exists() for f in want):
            continue
        obs = Observations.query_criteria(target_name=name, obs_collection="HLSP", provenance_name="KEPSEISMIC")
        if len(obs) == 0:
            missing.append(s["kic"])
            continue
        prods = Observations.get_product_list(obs)
        prods = prods[np.isin(prods["productFilename"], want)]
        if len(prods) == 0:
            missing.append(s["kic"])
            continue
        res = Observations.download_products(prods, download_dir=str(OUT / "mast"), cache=False)
        for path in res["Local Path"]:
            p = Path(str(path))
            p.replace(OUT / p.name)
        print(f"{k + 1}/{len(stars)} {name}", flush=True)
    (OUT / "missing.json").write_text(json.dumps(missing))
    print(f"done: {len(stars) - len(missing)} stars, {len(missing)} without KEPSEISMIC files", flush=True)


MICROHERTZ_PER_DAY = 1e6 / 86400.0              # 1 d⁻¹ in µHz
GAIA_SIGMA = 4.0e-3                             # T1's epoch error in relative flux (study 71: 3.7–4.2 × 10⁻³)
DR4_SET = "b70"                                 # DR4's epochs at ecliptic latitude 70°, near Kepler's field (~65°)


def load(kic: int) -> dict:
    """A star's light curve (days, relative flux) and KEPSEISMIC power spectrum (d⁻¹; one-sided, relative flux² per
    d⁻¹, so that it integrates to the variance)."""
    from astropy.io import fits
    name = f"hlsp_kepseismic_kepler_phot_kplr{kic:09d}-{FILTER}_kepler_v1"
    with fits.open(OUT / f"{name}_cor-filt-inp.fits") as h:
        t, flux = np.asarray(h[1].data["TIME"], float), 1e-6 * np.asarray(h[1].data["FLUX"], float)
    with fits.open(OUT / f"{name}_cor-psd-filt-inp.fits") as h:
        d = np.asarray(h[1].data if h[0].data is None else h[0].data)
    f_hz, power = np.asarray([r[0] for r in d], float), np.asarray([r[1] for r in d], float)
    f = f_hz * 86400.0
    psd = 1e-12 * power * MICROHERTZ_PER_DAY                    # ppm²/µHz → (relative flux)² per d⁻¹
    ok = np.isfinite(flux)
    return {"t": t[ok], "flux": flux[ok] - np.mean(flux[ok]), "f": f, "psd": psd}


def template_psd(numax_per_day: float, rms: float, f, quality: float, shape: float = 0.5, dnu_factor: float = 1.0):
    """The nested template's one-sided spectrum at ν_c = ν_max, total rms ``rms``, mode quality Q (Γ = ν_c / Q), shape
    s and Δν factor 1 (``simulation.waveforms.NestedTemplateSignal``)."""
    from gaia_asteroseismology.simulation.waveforms import NestedTemplateSignal
    return NestedTemplateSignal(amplitude=rms, frequency=numax_per_day, linewidth=numax_per_day / quality,
                                shape=shape, dnu_factor=dnu_factor).psd(np.asarray(f, float))


def gaia_sampled(lc: dict, seed: int = SEED, gaia_times: bool = False) -> tuple:
    """The light curve at DR4's epochs (``data/dr4_sampling.npz``, set ``DR4_SET``): the epochs shifted to start with
    Kepler's, those past its end dropped (DR4 spans 66 months, Kepler 48), the flux at each the nearest Kepler point,
    plus Gaussian noise of T1's epoch error. Returns (t, y, σ)."""
    t_gaia = np.sort(np.load(support.DATA / "dr4_sampling.npz")[f"t_{DR4_SET}"].astype(float))
    t = t_gaia - t_gaia.min() + lc["t"].min()
    keep = t <= lc["t"].max()
    t, t_gaia = t[keep], t_gaia[keep]
    i = np.clip(np.searchsorted(lc["t"], t), 1, lc["t"].size - 1)
    nearest = np.where(np.abs(lc["t"][i] - t) < np.abs(lc["t"][i - 1] - t), i, i - 1)
    rng = np.random.default_rng(seed)
    y = lc["flux"][nearest] + GAIA_SIGMA * rng.standard_normal(t.size)
    return (t_gaia if gaia_times else t), y, np.full(t.size, GAIA_SIGMA)


def gaia_periodogram(t, y, f):
    """Gaia's Lomb–Scargle periodogram on ``f`` [d⁻¹], scaled to integrate to the samples' variance (for display beside
    the Kepler spectrum; its window spreads the power)."""
    from astropy.timeseries import LombScargle
    p = LombScargle(t, y, fit_mean=True, center_data=True).power(f, normalization="psd")
    return p * np.var(y) / np.trapezoid(p, f)


def sample_stars(stars: list[dict], n: int) -> list[dict]:
    """``n`` of the downloaded stars spanning ν_max (its quantiles)."""
    have = [s for s in stars if (OUT / f"hlsp_kepseismic_kepler_phot_kplr{s['kic']:09d}-{FILTER}_kepler_v1_cor-filt-inp.fits").exists()]
    have = sorted(have, key=lambda s: s["numax_uhz"])
    idx = np.unique(np.round(np.linspace(0, len(have) - 1, n)).astype(int))
    return [have[i] for i in idx]


def fit_star(st: dict, lsp: bool, seconds: float = 300.0) -> dict:
    """The per-star stage (``star_inference.star_stage.analyse``, the grid) on the star's Gaia-sampled light curve, G
    only, a band offset as the nuisance, the default instrument; reduced for the laptop (``seconds`` a grid, 3 × 3
    nodes, no outlier refit, 2 LSP bands, at most 3000 cells). Its ν_c and Δν percentiles beside Kepler's ν_max."""
    import time

    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.star_inference.grid_evaluator import GridPriors
    from gaia_asteroseismology.star_inference.object_nuisance import band_offsets
    from gaia_asteroseismology.star_inference.star_likelihood import StarData
    lc = load(st["kic"])
    t, y, sig = gaia_sampled(lc)
    band = np.zeros(t.size, np.int64)
    cols = band_offsets(band)
    t0 = time.time()
    res = ss.analyse(StarData(t - t.min(), band, y, sig, cols.X, cols.prior_var), st["kic"],
                     priors=GridPriors(n_q=3, n_s=3, refits=0), lsp=lsp, lsp_bands=2, max_cells=3000,
                     max_seconds=seconds, chunk=2048)
    per_day = 1.0 / MICROHERTZ_PER_DAY
    row = {k: float(v) for k, v in res.row.items() if isinstance(v, (int, float))}
    out = {"kic": st["kic"], "lsp": lsp, "status": res.status, "seconds": time.time() - t0,
           "numax_kepler_uhz": st["numax_uhz"], "log_l": st["log_l"], "rows": int(t.size), **row}
    for q in ("16", "50", "84"):
        if f"numax_{q}" in row:
            out[f"numax_{q}_uhz"] = 10 ** row[f"numax_{q}"] / per_day
    return out


NOMINAL_G = 11.0                 # the flux scale of the exchange file (relative fluxes do not depend on it)
G_ZERO_POINT = 25.6874           # Gaia's G zero point [mag] for e⁻/s


def write_exchange(path=None) -> Path:
    """The 200 stars' Gaia-sampled light curves as an exchange file (``observations.hdf5_files``), for ``star-stage``:
    each star's DR4 epochs (``gaia_sampled``) with their own times, its flux at nominal G 11 in e⁻/s, T1's epoch error,
    the field of view and scan angle drawn at random (no information in them; the nuisance terms marginalize them), its
    KIC as source_id, its L and T_eff from Yu et al. (2020) and its position from the catalogue."""
    from gaia_asteroseismology.observations.hdf5_files import write_tables
    from gaia_asteroseismology.validation.self_challenge import exchange_attrs
    stars = [s for s in json.loads((OUT / "selection.json").read_text()) if (OUT / (
        f"hlsp_kepseismic_kepler_phot_kplr{s['kic']:09d}-{FILTER}_kepler_v1_cor-filt-inp.fits")).exists()]
    z = np.load(support.DATA / "dr3_rehearsal" / "kepler_yu20.npz")
    by_kic = {int(k): i for i, k in enumerate(z["KIC"])}
    f_ref = 10 ** (-0.4 * (NOMINAL_G - G_ZERO_POINT))
    rng = np.random.default_rng(SEED + 1)
    src = {k: [] for k in ("source_id", "ra", "dec", "G", "bp_rp", "L", "Teff")}
    rows = {k: [] for k in ("source_id", "time", "value", "error", "band", "transit_id", "fov", "psi", "flag")}
    for st in stars:
        t, y, sig = gaia_sampled(load(st["kic"]), gaia_times=True)
        i = by_kic[st["kic"]]
        for k, v in (("source_id", st["kic"]), ("ra", float(z["_RA"][i])), ("dec", float(z["_DE"][i])),
                     ("G", NOMINAL_G), ("bp_rp", np.nan), ("L", float(z["L"][i])), ("Teff", st["teff"])):
            src[k].append(v)
        n = t.size
        rows["source_id"].append(np.full(n, st["kic"], np.int64))
        rows["time"].append(t)
        rows["value"].append(f_ref * (1.0 + y))
        rows["error"].append(f_ref * sig)
        rows["band"].append(np.zeros(n, np.int8))
        rows["transit_id"].append(st["kic"] * 1000 + np.arange(n, dtype=np.int64))
        rows["fov"].append(rng.integers(1, 3, n).astype(np.int8))
        rows["psi"].append(rng.uniform(0, 2 * np.pi, n))
        rows["flag"].append(np.zeros(n, np.uint16))
    sources = {k: np.asarray(v, np.int64 if k == "source_id" else float) for k, v in src.items()}
    lc_rows = {k: np.concatenate(v) for k, v in rows.items()}
    path = Path(path or OUT / "lightcurves.h5")
    write_tables(path, {**exchange_attrs(), "producer": "study 72: Kepler's luminous giants at DR4's epochs"},
                 {"sources": sources, "lightcurves": lc_rows})
    return path


def run(local: bool = False):
    """The cluster run: the per-star stage at the rehearsal's settings on the 200 stars (the exchange file copied by
    hand to ``kepler-luminous-v0/input/lightcurves.h5`` under the project's results folder), then the merge."""
    from gaia_asteroseismology.tasks import Run, Stage
    n = 2 if local else 50
    stars = {"prior": "t1-v1", "lightcurves": "kepler-luminous-v0/input/lightcurves.h5", "lsp_bands": 8, "max_minutes": 15.0,
             "task_minutes": 230.0}
    if local:
        stars = {**stars, "lsp_bands": 1, "max_minutes": 0.5, "task_minutes": 0.0, "max_cells": 300, "n_q": 3,
                 "n_s": 3, "chunk": 512}
    gpu = {"partition": "gpu", "constraint": "a100-80gb", "gres": "gpu:1", "cpus_per_task": 1, "mem": "32G",
           "time": "04:00:00", "environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}}
    return Run(NAME, (Stage("stars", "star-stage", stars, count=n, resources={} if local else gpu),
                      Stage("merge", "star-merge", {"from_stage": "stars", "from_count": n},
                            resources={} if local else {"cpus_per_task": 1, "mem": "8G", "time": "00:30:00"},
                            depends_on=("stars",))),
               description="Study 72: Kepler's luminous giants at DR4's epochs through the per-star stage")


def figures():
    """bg01: a sample of the Kepler spectra (8 stars across ν_max) with the template's at the star's ν_max and rms, for
    two mode qualities; bg02: four of them at DR4's cadence, the light curve with Gaia's points and Gaia's periodogram
    against Kepler's spectrum."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    stars = json.loads((OUT / "selection.json").read_text())
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    big = {"axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.titlesize": 13,
           "legend.fontsize": 12}
    with style(), plt.rc_context(big):
        eight = sample_stars(stars, 8)
        fig, axes = plt.subplots(2, 4, figsize=(16.0, 7.6))
        for a, s in zip(axes.flat, eight, strict=False):
            lc = load(s["kic"])
            nu = s["numax_uhz"]
            m = (lc["f"] > 0) & (lc["f"] * MICROHERTZ_PER_DAY < 50)
            f_uhz = lc["f"][m] * MICROHERTZ_PER_DAY
            psd_uhz = lc["psd"][m] / MICROHERTZ_PER_DAY * 1e12              # back to ppm²/µHz for display
            a.loglog(f_uhz, psd_uhz, color="0.75", lw=0.5)
            k = max(int(m.sum() // 400), 1)
            a.loglog(f_uhz[: m.sum() // k * k].reshape(-1, k).mean(1), psd_uhz[: m.sum() // k * k].reshape(-1, k).mean(1),
                     color="k", lw=1.3)
            rms = float(np.std(lc["flux"]))
            for q, colour in ((5.0, "tab:orange"), (30.0, "tab:blue")):
                tp = template_psd(nu / MICROHERTZ_PER_DAY, rms, f_uhz / MICROHERTZ_PER_DAY, q)
                a.loglog(f_uhz, tp / MICROHERTZ_PER_DAY * 1e12, color=colour, lw=1.6, label=f"template, Q = {q:g}")
            a.axvline(nu, color="tab:red", lw=1, ls="--")
            a.set(title=f"$\\nu_{{\\max}}$ = {nu:.2g} µHz, log L = {s['log_l']:.2f}", xlim=(0.05, 50))
            a.set_ylim(np.percentile(psd_uhz, 1) / 3, psd_uhz.max() * 5)
            a.xaxis.set_major_formatter(plain)
        for a in axes[1]:
            a.set_xlabel("frequency [µHz]")
        for a in axes[:, 0]:
            a.set_ylabel(r"PSD [ppm$^2$/µHz]")
        axes[0, 0].legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bg01_kepler_spectra.pdf", bbox_inches="tight")
        plt.close(fig)
        four = [eight[i] for i in (1, 3, 5, 7) if i < len(eight)]
        fig, axes = plt.subplots(2, len(four), figsize=(16.0, 7.6), squeeze=False)
        for j, s in enumerate(four):
            lc = load(s["kic"])
            t, y, _ = gaia_sampled(lc)
            a = axes[0, j]
            a.plot(lc["t"] - lc["t"].min(), 1e3 * lc["flux"], color="0.6", lw=0.4)
            a.plot(t - lc["t"].min(), 1e3 * y, "o", color="tab:red", ms=4, label="DR4's epochs")
            a.set(title=f"$\\nu_{{\\max}}$ = {s['numax_uhz']:.2g} µHz", xlabel="time [d]")
            m = (lc["f"] > 0) & (lc["f"] * MICROHERTZ_PER_DAY < 50)
            f = lc["f"][m]
            b = axes[1, j]
            b.loglog(f * MICROHERTZ_PER_DAY, lc["psd"][m] / MICROHERTZ_PER_DAY * 1e12, color="0.7", lw=0.5,
                     label="Kepler")
            fg = np.geomspace(0.05, 50, 1500) / MICROHERTZ_PER_DAY
            b.loglog(fg * MICROHERTZ_PER_DAY, gaia_periodogram(t, y, fg) / MICROHERTZ_PER_DAY * 1e12, color="tab:red",
                     lw=1.3, label="Gaia's epochs")
            b.axvline(s["numax_uhz"], color="k", lw=1, ls="--")
            b.set(xlabel="frequency [µHz]", xlim=(0.05, 50))
            b.xaxis.set_major_formatter(plain)
        axes[0, 0].set_ylabel(r"flux [$10^{-3}$]")
        axes[1, 0].set_ylabel(r"PSD [ppm$^2$/µHz]")
        axes[0, 0].legend(frameon=False, loc="upper left")
        axes[1, 0].legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bg02_kepler_at_gaia.pdf", bbox_inches="tight")
        plt.close(fig)
    return eight


WHITTLE_BAND = (0.05, 30.0)        # µHz: the spectrum the Kepler fit uses


def _model_psd(p, f, background: bool):
    """The template's spectrum + white noise (+ a Harvey-type background B / (1 + (f/f_b)⁴)) at parameters ``p``:
    log₁₀ ν_c [d⁻¹], log₁₀ A, log₁₀ Q, s, log₁₀ n (orders, n = ν_c / (c Δν_SR)), log₁₀ W (, log₁₀ B, log₁₀ f_b)."""
    from gaia_asteroseismology.stars.solar_like import large_separation
    nu, amp, q, shape = 10 ** p[0], 10 ** p[1], 10 ** p[2], p[3]
    c = nu / (10 ** p[4] * large_separation(nu))
    model = template_psd(nu, amp, f, q, shape=shape, dnu_factor=c) + 10 ** p[5]
    if background:
        model = model + 10 ** p[6] / (1 + (f / 10 ** p[7]) ** 4)
    return model


def whittle_fit(lc: dict, numax_uhz: float, background: bool = False) -> dict:
    """The template fitted to Kepler's spectrum by the Whittle likelihood, −ln L = Σ [ln S(f) + P(f)/S(f)] over
    ``WHITTLE_BAND`` (a periodogram is its spectrum times χ²₂/2 at each frequency), bounded by the template's prior
    (Q 0.5–10⁴, s 0–1, orders 1.2–15) and ν_c within ±0.5 dex of the catalogue's ν_max; L-BFGS-B from 8 starts (Q 1, 5,
    30, 200; s 0.2, 0.8), the best kept; optionally with a background. Returns the parameters, −ln L, the model."""
    from scipy.optimize import minimize
    m = (lc["f"] * MICROHERTZ_PER_DAY >= WHITTLE_BAND[0]) & (lc["f"] * MICROHERTZ_PER_DAY <= WHITTLE_BAND[1])
    f, power = lc["f"][m], lc["psd"][m]
    nu0 = np.log10(numax_uhz / MICROHERTZ_PER_DAY)
    white = np.log10(np.median(power[-200:]))
    low = power[f < 10 ** nu0 / 2]
    bounds = [(nu0 - 0.5, nu0 + 0.5), (-5, 0), (np.log10(0.5), 4), (0.0, 1.0), (np.log10(1.2), np.log10(15.0)),
              (white - 3, white + 3)]
    if background:
        bounds += [(white - 2, white + 8), (nu0 - 2, nu0 + 1)]

    def cost(p):
        try:
            model = _model_psd(p, f, background)
        except ValueError:
            return 1e30
        if not np.all(np.isfinite(model)) or np.any(model <= 0):
            return 1e30
        return float(np.sum(np.log(model) + power / model))
    best = None
    for q0 in (0.0, 0.7, 1.5, 2.3):
        for s0 in (0.2, 0.8):
            p0 = [nu0, np.log10(np.std(lc["flux"])), q0, s0, np.log10(3.0), white]
            if background:
                p0 += [np.log10(np.median(low)) if low.size else white + 2, nu0 - 0.5]
            r = minimize(cost, p0, method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
    p = best.x
    from gaia_asteroseismology.stars.solar_like import large_separation
    nu = 10 ** p[0]
    return {"p": p.tolist(), "neg_log_l": float(best.fun), "numax_uhz": nu * MICROHERTZ_PER_DAY,
            "amplitude": 10 ** p[1], "quality": 10 ** p[2], "shape": float(p[3]), "orders": 10 ** p[4],
            "dnu_factor": nu / (10 ** p[4] * large_separation(nu)), "f": f, "model": _model_psd(p, f, background),
            "background": background}


def gaia_template(st: dict, seconds: float = 300.0) -> dict:
    """The template the Gaia-sampled fit prefers: the stage's best cell (ν_c, n; no LSP, ``fit_star``'s settings),
    then the best (Q, s) at its centre on a 21 × 11 grid over the box, the amplitude from the evaluator's Laplace step,
    and its noise level the epoch error (white, σ² over the Nyquist-like rate of Kepler's spectrum for display)."""
    from gaia_asteroseismology.amortized.importance_terms import theta_of_z
    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.star_inference.grid_evaluator import CellEvaluator, GridPriors
    from gaia_asteroseismology.star_inference.object_nuisance import band_offsets
    from gaia_asteroseismology.star_inference.star_likelihood import StarData
    lc = load(st["kic"])
    t, y, sig = gaia_sampled(lc)
    band = np.zeros(t.size, np.int64)
    cols = band_offsets(band)
    star = StarData(t - t.min(), band, y, sig, cols.X, cols.prior_var)
    priors = GridPriors(n_q=3, n_s=3, refits=0)
    res = ss.analyse(star, st["kic"], priors=priors, lsp=False, max_cells=3000, max_seconds=seconds, chunk=2048)
    c = res.cells
    i = int(np.argmax(c["log_mass"]))
    x, u = 0.5 * (c["x_lo"][i] + c["x_hi"][i]), 0.5 * (c["u_lo"][i] + c["u_hi"][i])
    qs = np.linspace(*np.log10(priors.q_range), 21)
    ss_ = np.linspace(0.0, 1.0, 11)
    Q, S = np.meshgrid(qs, ss_, indexing="ij")
    z = np.stack([np.full(Q.size, x), np.full(Q.size, u), Q.ravel(), S.ravel()], axis=1)
    ll, a_hat, _ = CellEvaluator(star, priors, chunk=2048).likelihoods(theta_of_z(z))
    j = int(np.nanargmax(ll))
    nu_c, gamma, shape, c_factor = theta_of_z(z[j:j + 1])[0]
    return {"numax_uhz": nu_c * MICROHERTZ_PER_DAY, "amplitude": float(a_hat[j]), "quality": nu_c / gamma,
            "shape": float(shape), "dnu_factor": float(c_factor), "nu_c": float(nu_c)}


def figure_template_fits(n: int = 4):
    """bg04: the template fitted to Kepler's spectrum (Whittle; alone, and with a background) and the template the
    Gaia-sampled fit prefers, over Kepler's spectrum, for ``n`` of the sample stars."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    stars = sample_stars(json.loads((OUT / "selection.json").read_text()), 8)
    picked = [stars[i] for i in np.unique(np.round(np.linspace(0, len(stars) - 1, n)).astype(int))]
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    table = []
    with style(), plt.rc_context({"axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                                  "axes.titlesize": 13, "legend.fontsize": 11}):
        fig, axes = plt.subplots(1, len(picked), figsize=(4.2 * len(picked), 4.6), squeeze=False)
        for a, st in zip(axes[0], picked, strict=True):
            lc = load(st["kic"])
            kep, kep_bg = whittle_fit(lc, st["numax_uhz"]), whittle_fit(lc, st["numax_uhz"], background=True)
            gaia = gaia_template(st)
            m = (lc["f"] > 0) & (lc["f"] * MICROHERTZ_PER_DAY < 50)
            f = lc["f"][m]
            to_uhz = 1e12 / MICROHERTZ_PER_DAY
            k = max(int(m.sum() // 400), 1)
            a.loglog(f * MICROHERTZ_PER_DAY, lc["psd"][m] * to_uhz, color="0.82", lw=0.5)
            a.loglog((f[: m.sum() // k * k].reshape(-1, k).mean(1)) * MICROHERTZ_PER_DAY,
                     lc["psd"][m][: m.sum() // k * k].reshape(-1, k).mean(1) * to_uhz, color="k", lw=1.2,
                     label="Kepler")
            a.loglog(kep["f"] * MICROHERTZ_PER_DAY, kep["model"] * to_uhz, color="tab:blue", lw=2,
                     label="template fit to Kepler")
            a.loglog(kep_bg["f"] * MICROHERTZ_PER_DAY, kep_bg["model"] * to_uhz, color="tab:blue", lw=1.5, ls="--",
                     label="… with a background")
            g = template_psd(gaia["nu_c"], gaia["amplitude"], f, gaia["quality"], shape=gaia["shape"],
                             dnu_factor=gaia["dnu_factor"])
            a.loglog(f * MICROHERTZ_PER_DAY, g * to_uhz, color="tab:orange", lw=2, label="template fit to Gaia's epochs")
            a.axvline(st["numax_uhz"], color="tab:red", ls=":", lw=1.5)
            a.set(xlim=(0.05, 50), ylim=(np.percentile(lc["psd"][m] * to_uhz, 1) / 3, lc["psd"][m].max() * to_uhz * 5),
                  title=f"KIC {st['kic']}", xlabel="frequency [µHz]")
            a.xaxis.set_major_formatter(plain)
            table.append({"kic": st["kic"], "numax_kepler": st["numax_uhz"], "kepler": {k_: kep[k_] for k_ in (
                "numax_uhz", "quality", "shape", "dnu_factor", "amplitude", "neg_log_l")},
                "kepler_background": {k_: kep_bg[k_] for k_ in ("numax_uhz", "quality", "shape", "neg_log_l")},
                "gaia": gaia})
        axes[0, 0].set_ylabel(r"PSD [ppm$^2$/µHz]")
        axes[0, 0].legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bg04_template_fits.pdf", bbox_inches="tight")
        plt.close(fig)
    (OUT / "template_fits.json").write_text(json.dumps(table, indent=1, default=float))
    return table


def figure_fits():
    """bg03: the fits at DR4's epochs against Kepler. Each star's Kepler spectrum with the fit's ν_max (16–84 %)
    shaded, without the LSP (blue) and with it (orange), Kepler's ν_max dashed; last panel, the fits' ν_max against
    Kepler's."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    fits = json.loads((OUT / "fits.json").read_text())
    kics = list(dict.fromkeys(f["kic"] for f in fits))
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    colours = {False: "tab:blue", True: "tab:orange"}
    with style(), plt.rc_context({"axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                                  "axes.titlesize": 13, "legend.fontsize": 12}):
        n = len(kics)
        cols = 3
        rows_ = int(np.ceil((n + 1) / cols))
        fig, axes = plt.subplots(rows_, cols, figsize=(15.0, 4.0 * rows_))
        axes = axes.ravel()
        for a, kic in zip(axes, kics, strict=False):
            lc = load(kic)
            m = (lc["f"] > 0) & (lc["f"] * MICROHERTZ_PER_DAY < 50)
            f_uhz = lc["f"][m] * MICROHERTZ_PER_DAY
            psd = lc["psd"][m] / MICROHERTZ_PER_DAY * 1e12
            k = max(int(m.sum() // 400), 1)
            a.loglog(f_uhz, psd, color="0.8", lw=0.5)
            a.loglog(f_uhz[: m.sum() // k * k].reshape(-1, k).mean(1), psd[: m.sum() // k * k].reshape(-1, k).mean(1),
                     color="k", lw=1.2)
            mine = [f for f in fits if f["kic"] == kic]
            for f in mine:
                if "numax_16_uhz" in f:
                    a.axvspan(f["numax_16_uhz"], f["numax_84_uhz"], color=colours[f["lsp"]], alpha=0.25)
                    a.axvline(f["numax_50_uhz"], color=colours[f["lsp"]], lw=1.5)
            a.axvline(mine[0]["numax_kepler_uhz"], color="tab:red", ls="--", lw=1.5)
            a.set(xlim=(0.05, 50), title=f"KIC {kic}, log L = {mine[0]['log_l']:.2f}", xlabel="frequency [µHz]")
            a.xaxis.set_major_formatter(plain)
        b = axes[n]
        for lsp, label in ((False, "without the LSP"), (True, "with the LSP")):
            sel = [f for f in fits if f["lsp"] == lsp and "numax_50_uhz" in f]
            x = np.array([f["numax_kepler_uhz"] for f in sel])
            yv = np.array([f["numax_50_uhz"] for f in sel])
            lo = yv - np.array([f["numax_16_uhz"] for f in sel])
            hi = np.array([f["numax_84_uhz"] for f in sel]) - yv
            b.errorbar(x * (1.04 if lsp else 0.96), yv, [lo, hi], fmt="o", ms=7, capsize=3, color=colours[lsp],
                       label=label)
        lim = (0.15, 15)
        b.plot(lim, lim, color="k", lw=1)
        b.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=r"Kepler's $\nu_{\max}$ [µHz]",
              ylabel=r"Gaia's fit [µHz]", title="the fits against Kepler")
        b.xaxis.set_major_formatter(plain)
        b.yaxis.set_major_formatter(plain)
        b.legend(frameon=False, loc="upper left")
        for a in axes[n + 1:]:
            a.axis("off")
        for a in axes[: n: cols]:
            a.set_ylabel(r"PSD [ppm$^2$/µHz]")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bg03_kepler_fits.pdf", bbox_inches="tight")
        plt.close(fig)


# ---- the model comparison on Kepler's spectra (--compare) -----------------------------------------------------------
MODELS = ("T", "T-g", "T-gf", "T+b", "C", "N", "P")
COMPARED = MODELS[:5]                 # Chapter A55's comparison (the models before N and P)
VISIBILITY = (1.0, 1.5, 0.6)          # ℓ = 0, 1, 2: power relative to radial in a broad optical band (Mosser et al. 2012)
D02 = 0.12                            # δν₀₂ / Δν
MODEL_LABEL = {"T": "template", "T-g": "granulation's amplitude free", "T-gf": "granulation free",
               "N": "proposed: comb + two backgrounds + low-frequency term",
               "P": r"$\ell$ = 0, 1, 2 comb + two backgrounds + low-frequency term",
               "T+b": "template + a background", "C": "5-mode comb"}
SIDE_AMP = 0.7
SHORT_LABEL = {"T": "template", "T-g": "granulation amp. free", "T-gf": "granulation free", "T+b": "template + background",
               "C": "5-mode comb", "N": "proposed (N)", "P": r"$\ell$ = 0, 1, 2 comb (P)"}


def model_modes(name: str, p):
    """The SHO terms of model ``name`` at parameters ``p`` (``model_bounds``' order), white noise apart:

    * ``T``: the nested template as the likelihood has it (``stars.solar_like.nested_template_modes``: central mode,
      side modes at ±c Δν_SR, granulation of rms 0.5 s σ_c at Kallinger's frequency, Q = 1/√2);
    * ``T-g``: the same with the granulation's rms free; ``T-gf``: its rms and frequency (a factor on Kallinger's) free;
    * ``T+b``: the template plus a free Harvey-like term (an SHO of Q = 1/√2, rms and frequency free);
    * ``C``: five modes at ν_c + k Δν, k = −2…2, of rms σ_c e^{−k²/2w²}, one Q, and the template's tied granulation;
    * ``N`` (proposed): ``C``'s five modes with the background untied: two Harvey terms (SHO, Q = 1/√2), each with a
      free rms and a free factor on its Kallinger frequency (b₁ ≈ 0.317 ν_max^0.97, b₂ ≈ 3 b₁), and a low-frequency
      term of the same kind (rms and frequency free), for an LSP or red noise below ν_max;
    * ``P``: ``N`` with the asymptotic pattern: radial orders at ν_c + (k + φ) Δν (φ the comb's phase against the
      envelope's centre, k = −3…3), each with an ℓ = 1 mode at +Δν/2 and an ℓ = 2 mode at −δν₀₂ (0.12 Δν), of power
      ``VISIBILITY`` × the Gaussian envelope (width w orders) at their frequency; one Q."""
    from gaia_asteroseismology.stars.solar_like import (
        granulation_frequency,
        large_separation,
        nested_template_modes,
    )
    from gaia_asteroseismology.stars.star_model import GRANULATION_Q, SHOMode
    nu, q = 10 ** p[0], 10 ** p[2]
    if name == "P":
        sig, dnu, w, phase = 10 ** p[1], nu / 10 ** p[3], 10 ** p[4], p[12]
        b1 = granulation_frequency(nu)
        modes = []
        for k in range(-3, 4):
            for ell, shift in ((0, 0.0), (1, 0.5), (2, -D02)):
                x = k + phase + shift
                f0 = nu + x * dnu
                if f0 > 0:
                    modes.append(SHOMode(sig * np.sqrt(VISIBILITY[ell]) * np.exp(-x * x / (4 * w * w)), 1 / f0, q))
        return modes + [SHOMode(10 ** p[6], 1 / (b1 * 10 ** p[7]), GRANULATION_Q),
                        SHOMode(10 ** p[8], 1 / (3 * b1 * 10 ** p[9]), GRANULATION_Q),
                        SHOMode(10 ** p[10], 1 / 10 ** p[11], GRANULATION_Q)]
    if name == "N":
        sig, dnu, w = 10 ** p[1], nu / 10 ** p[3], 10 ** p[4]
        b1 = granulation_frequency(nu)
        modes = [SHOMode(sig * np.exp(-k * k / (2 * w * w)), 1 / (nu + k * dnu), q) for k in range(-2, 3)
                 if nu + k * dnu > 0]
        return modes + [SHOMode(10 ** p[6], 1 / (b1 * 10 ** p[7]), GRANULATION_Q),
                        SHOMode(10 ** p[8], 1 / (3 * b1 * 10 ** p[9]), GRANULATION_Q),
                        SHOMode(10 ** p[10], 1 / 10 ** p[11], GRANULATION_Q)]
    if name == "C":
        sig, dnu, w = 10 ** p[1], nu / 10 ** p[3], 10 ** p[4]
        modes = [SHOMode(sig * np.exp(-k * k / (2 * w * w)), 1 / (nu + k * dnu), q) for k in range(-2, 3)
                 if nu + k * dnu > 0]
        return modes + [SHOMode(0.5 * sig, 1 / granulation_frequency(nu), GRANULATION_Q)]
    shape, c = p[3], nu / (10 ** p[4] * large_separation(nu))
    if name in ("T", "T+b"):
        sg, f0, qq = nested_template_modes(nu, nu / q, 10 ** p[1], shape, c)
        modes = [SHOMode(a, 1 / f, qx) for a, f, qx in zip(sg, f0, qq, strict=True) if a > 0]
        if name == "T+b":
            modes.append(SHOMode(10 ** p[6], 1 / 10 ** p[7], GRANULATION_Q))
        return modes
    sig, dnu = 10 ** p[1], c * large_separation(nu)
    modes = [SHOMode(sig * (1.0 if j == 0 else SIDE_AMP * shape), 1 / (nu + j * dnu), q) for j in (-1, 0, 1)
             if nu + j * dnu > 0 and (j == 0 or shape > 0)]
    f_g = granulation_frequency(nu) * (10 ** p[7] if name == "T-gf" else 1.0)
    return modes + [SHOMode(10 ** p[6], 1 / f_g, GRANULATION_Q)]


def model_bounds(name: str, nu0: float, white: float) -> tuple[list, list]:
    """(bounds, the parameters' names) of model ``name``: log₁₀ ν_c [d⁻¹] within 0.5 dex of the catalogue's, log₁₀ of
    an rms (−5…0), log₁₀ Q (0.5–10⁴), s (0–1) or log₁₀ of the comb's envelope, log₁₀ n (1.2–15 orders), log₁₀ W (the
    white floor), and each model's own."""
    nu_b, rms_b, q_b, n_b = (nu0 - 0.5, nu0 + 0.5), (-5.0, 0.0), (np.log10(0.5), 4.0), (np.log10(1.2), np.log10(15.0))
    w_b = (white - 3, white + 3)
    if name == "C":
        return [nu_b, rms_b, q_b, n_b, (np.log10(0.3), 1.0), w_b], ["nu", "rms", "q", "n", "env", "white"]
    if name == "P":
        b, nm = model_bounds("N", nu0, white)
        return b + [(-0.5, 0.5)], nm + ["phase"]
    if name == "N":
        return ([nu_b, rms_b, q_b, n_b, (np.log10(0.3), 1.0), w_b, rms_b, (-1.0, 1.0), rms_b, (-1.0, 1.0), rms_b,
                 (nu0 - 3.0, nu0 - 0.3)],
                ["nu", "rms", "q", "n", "env", "white", "h1_rms", "h1_factor", "h2_rms", "h2_factor", "lf_rms", "lf_freq"])
    base = [nu_b, rms_b, q_b, (0.0, 1.0), n_b, w_b]
    names = ["nu", "rms", "q", "s", "n", "white"]
    if name == "T":
        return base, names
    if name == "T-g":
        return base + [rms_b], names + ["gran_rms"]
    if name == "T-gf":
        return base + [rms_b, (-1.5, 1.0)], names + ["gran_rms", "gran_factor"]
    return base + [rms_b, (nu0 - 2.5, nu0 + 1.0)], names + ["bg_rms", "bg_freq"]


def model_psd(name: str, p, f):
    from gaia_asteroseismology.conventions import one_sided_psd
    from gaia_asteroseismology.stars.star_model import kernel_from_modes
    return one_sided_psd(kernel_from_modes(model_modes(name, p)), f) + 10 ** p[5]


def fit_model(lc: dict, numax_uhz: float, name: str, dnu_uhz: float | None = None) -> dict:
    """Model ``name`` fitted to Kepler's spectrum by the Whittle likelihood over ``WHITTLE_BAND`` (L-BFGS-B, starts at
    Q 1, 5, 30, 200 and, where it applies, s 0.2 and 0.8, the best kept); BIC = 2 (−ln L) + k ln N over the band's N
    frequencies."""
    from scipy.optimize import minimize
    m = (lc["f"] * MICROHERTZ_PER_DAY >= WHITTLE_BAND[0]) & (lc["f"] * MICROHERTZ_PER_DAY <= WHITTLE_BAND[1])
    f, power = lc["f"][m], lc["psd"][m]
    nu0 = np.log10(numax_uhz / MICROHERTZ_PER_DAY)
    white = np.log10(np.median(power[-200:]))
    bounds, names = model_bounds(name, nu0, white)
    rms = np.log10(np.std(lc["flux"]))
    if dnu_uhz is not None:               # the orders pinned to the catalogue's Δν (±30 %): its radial orders, not ℓ = 1
        n0 = np.log10(numax_uhz / dnu_uhz)
        bounds[3] = (max(n0 - 0.12, bounds[3][0]), min(n0 + 0.12, bounds[3][1]))

    def cost(p):
        try:
            model = model_psd(name, p, f)
        except (ValueError, ZeroDivisionError):
            return 1e30
        if not np.all(np.isfinite(model)) or np.any(model <= 0):
            return 1e30
        return float(np.sum(np.log(model) + power / model))
    best = None
    shapes = (0.2, 0.8) if "s" in names else (None,)
    if name == "N":                       # its background's two frequencies and the envelope: more starts
        shapes = [(h, e) for h in (-0.5, 0.0, 0.5) for e in (0.0, 0.5)]
    if name == "P":                       # and the comb's phase
        shapes = [(0.0, 0.3, ph) for ph in (-0.25, 0.0, 0.25)]
    for q0 in ((0.7, 1.5, 2.3) if name == "P" else (0.0, 0.7, 1.5, 2.3)):
        for s0 in shapes:
            p0 = [nu0, rms, q0, s0 if isinstance(s0, float) else 0.0, np.log10(3.0), white]
            if name in ("C", "N", "P"):
                p0 = [nu0, rms, q0, np.log10(3.0), 0.0, white]
            if name in ("N", "P"):
                p0[4] = s0[1]
                p0 += [rms, s0[0], rms - 0.5, -s0[0], rms - 0.5, nu0 - 1.0]
            if name == "P":
                p0 += [s0[2]]
                if dnu_uhz is not None:
                    p0[3] = np.log10(numax_uhz / dnu_uhz)
            if name in ("T-g", "T-gf"):
                p0 += [rms]
            if name == "T-gf":
                p0 += [0.0]
            if name == "T+b":
                p0 += [rms, nu0 - 0.7]
            p0 = [min(max(v, lo), hi) for v, (lo, hi) in zip(p0, bounds, strict=True)]
            r = minimize(cost, p0, method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
    k = len(bounds)
    return {"model": name, "p": best.x.tolist(), "names": names, "neg_log_l": float(best.fun),
            "bic": float(2 * best.fun + k * np.log(f.size)), "k": k,
            "numax_uhz": 10 ** best.x[0] * MICROHERTZ_PER_DAY}


def gaia_divergence(lc: dict, fit_a: dict, fit_b: dict) -> float:
    """How far apart two models' Gaussian processes are at the star's DR4 epochs (``gaia_sampled``), with T1's epoch
    error: KL(N(0, K_a + σ²I) ‖ N(0, K_b + σ²I)) [nat], the expected log-likelihood ratio per star in favour of a when a
    is true; below ~1 Gaia cannot tell them apart."""
    from gaia_asteroseismology.stars.star_model import kernel_from_modes
    t, _, sig = gaia_sampled(lc)
    tau = np.abs(t[:, None] - t[None, :])

    def cov(fit):
        k = kernel_from_modes(model_modes(fit["model"], np.asarray(fit["p"])))
        return k.get_value(tau) + np.diag(sig**2)
    ka, kb = cov(fit_a), cov(fit_b)
    sol = np.linalg.solve(kb, ka)
    return float(0.5 * (np.trace(sol) - t.size + np.linalg.slogdet(kb)[1] - np.linalg.slogdet(ka)[1]))


def compare():
    """Every model on every downloaded star (``MODELS``), saved after each star to ``compare.json``, with the
    divergence at DR4's epochs of each model's fit from the template's."""
    stars = [s_ for s_ in json.loads((OUT / "selection.json").read_text()) if (OUT / (
        f"hlsp_kepseismic_kepler_phot_kplr{s_['kic']:09d}-{FILTER}_kepler_v1_cor-filt-inp.fits")).exists()]
    out_file = OUT / "compare.json"
    rows = json.loads(out_file.read_text()) if out_file.exists() else []
    done = {r["kic"] for r in rows}
    for k, st in enumerate(stars):
        if st["kic"] in done:
            continue
        lc = load(st["kic"])
        fits = {name: fit_model(lc, st["numax_uhz"], name) for name in MODELS}
        row = {"kic": st["kic"], "numax_kepler_uhz": st["numax_uhz"], "log_l": st["log_l"], "fits": fits,
               "gaia_kl": {name: gaia_divergence(lc, fits[name], fits["T"]) for name in MODELS if name != "T"}}
        rows.append(row)
        out_file.write_text(json.dumps(rows))
        best = min(MODELS, key=lambda n: fits[n]["bic"])
        print(f"{k + 1}/{len(stars)} KIC {st['kic']}: best {best}, ΔBIC(T − best) {fits['T']['bic'] - fits[best]['bic']:.0f}, "
              f"KL at Gaia {row['gaia_kl'].get(best, 0):.2f}", flush=True)


NU_BINS = (0.0, 0.5, 1.0, 2.0, 100.0)
NU_LABELS = ("$<0.5$", "0.5–1", "1–2", "$>2$")
MODEL_COLOUR = {"T": "k", "T-g": "tab:green", "T-gf": "tab:orange", "T+b": "tab:blue", "C": "tab:purple",
                "N": "tab:red", "P": "tab:brown"}


def compare_summary(rows=None) -> dict:
    """The comparison by bin of Kepler's ν_max: each model's share of the stars it fits best (BIC), the median ΔBIC of
    the template against the best, each model's median |log₁₀ ν_c/ν_max|, its median divergence from the template at
    DR4's epochs, and the share of stars whose best model Gaia could tell from the template (KL > 1)."""
    rows = rows or json.loads((OUT / "compare.json").read_text())
    out = []
    for lo, hi in zip(NU_BINS[:-1], NU_BINS[1:], strict=True):
        sel = [r for r in rows if lo <= r["numax_kepler_uhz"] < hi]
        best = [min(COMPARED, key=lambda n, r=r: r["fits"][n]["bic"]) for r in sel]
        kl_best = np.array([r["gaia_kl"].get(b, 0.0) for r, b in zip(sel, best, strict=True)])
        out.append({"n": len(sel), "share": {m: best.count(m) / len(sel) for m in COMPARED},
                    "dbic": float(np.median([r["fits"]["T"]["bic"] - min(r["fits"][n]["bic"] for n in COMPARED)
                                             for r in sel])),
                    "error": {m: float(np.median([abs(np.log10(r["fits"][m]["numax_uhz"] / r["numax_kepler_uhz"]))
                                                  for r in sel])) for m in COMPARED},
                    "kl": {m: float(np.median([r["gaia_kl"][m] for r in sel])) for m in COMPARED if m != "T"},
                    "distinct": float(np.mean(kl_best > 1.0))})
    return {"bins": out, "stars": len(rows)}


def figure_compare():
    """bg05: the models on Kepler's 199 spectra, by bin of ν_max: the share of stars each fits best (left), each
    model's median error on ν_c against Kepler's ν_max (middle), and the share of stars whose best model Gaia could tell
    from the template at DR4's epochs, KL > 1 nat (right)."""
    import matplotlib.pyplot as plt
    from misspecification_figures import style
    summ = compare_summary()["bins"]
    x = np.arange(len(summ))
    with style(), plt.rc_context({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
                                  "legend.fontsize": 12, "axes.titlesize": 14}):
        fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16.0, 4.8))
        bottom = np.zeros(len(summ))
        for m in COMPARED:
            v = np.array([100 * b["share"][m] for b in summ])
            a1.bar(x, v, 0.6, bottom=bottom, color=MODEL_COLOUR[m], label=MODEL_LABEL[m])
            bottom += v
        a1.set(ylabel=r"stars it fits best [\%]", title="best model (BIC)", ylim=(0, 100))
        for m in COMPARED:
            a2.plot(x, [b["error"][m] for b in summ], "o-", color=MODEL_COLOUR[m], ms=8, lw=2)
        a2.set(ylabel=r"median $|\log_{10}\nu_c/\nu_{\max}|$ [dex]", title=r"$\nu_c$ against Kepler's $\nu_{\max}$",
               ylim=(0, None))
        a3.bar(x, [100 * b["distinct"] for b in summ], 0.6, color="0.4")
        a3.set(ylabel=r"stars [\%]", title="Gaia tells the best from the template", ylim=(0, 100))
        for a in (a1, a2, a3):
            a.set_xticks(x, NU_LABELS)
            a.set_xlabel(r"Kepler's $\nu_{\max}$ [µHz]")
        a1.legend(frameon=False, fontsize=11, loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=2)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bg05_model_comparison.pdf", bbox_inches="tight")
        plt.close(fig)


def _study73():
    import importlib.util
    spec = importlib.util.spec_from_file_location("s73", Path(__file__).with_name("73_ogle_lmc.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_mock(st: dict, name: str) -> dict:
    """Model ``name`` fitted to the star's Gaia mock (``gaia_sampled``: DR4's epochs, T1's epoch error) by its exact
    Gaussian-process likelihood (study 73's ``fit_gp``: a free mean and jitter), from starts at 0.3, 1 and 3 times
    Kepler's ν_max (each bounded within 0.6 dex of its start), the best kept: not handed the answer."""
    from types import SimpleNamespace
    s73 = _study73()
    here = SimpleNamespace(model_bounds=model_bounds, model_modes=model_modes)
    t, y, sig = gaia_sampled(load(st["kic"]))
    lc = {"t": t, "y": y, "sigma": sig}
    best = None
    for f0 in (0.3, 1.0, 3.0):
        fake = {"p1": MICROHERTZ_PER_DAY / (st["numax_uhz"] * f0), "p2": np.nan, "p3": np.nan}
        r = s73.fit_gp(lc, fake, name, here)
        if best is None or r["neg_log_l"] < best["neg_log_l"]:
            best = r
    return best


def figure_fits_both(n: int = 4):
    """bg06: every model fitted to Kepler's spectrum (top) and to the Gaia mock (bottom), for ``n`` stars across
    ν_max, over Kepler's spectrum; Kepler's ν_max dotted."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    rows = sorted(json.loads((OUT / "compare.json").read_text()), key=lambda r: r["numax_kepler_uhz"])
    pick = [rows[i] for i in np.unique(np.round(np.linspace(0.05, 0.95, n) * (len(rows) - 1)).astype(int))]
    sel = {s_["kic"]: s_ for s_ in json.loads((OUT / "selection.json").read_text())}
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    to = 1e12 / MICROHERTZ_PER_DAY
    saved = []
    with style(), plt.rc_context({"axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                                  "axes.titlesize": 13, "legend.fontsize": 11}):
        fig, axes = plt.subplots(2, len(pick), figsize=(4.3 * len(pick), 8.6), sharex="col", squeeze=False)
        for j, r in enumerate(pick):
            st = sel[r["kic"]]
            lc = load(r["kic"])
            m = (lc["f"] > 0) & (lc["f"] * MICROHERTZ_PER_DAY < 50)
            f = lc["f"][m]
            k = max(int(m.sum() // 400), 1)
            mocks = {name: fit_mock(st, name) for name in MODELS}
            saved.append({"kic": r["kic"], "numax_kepler_uhz": r["numax_kepler_uhz"],
                          "kepler": {nm: r["fits"][nm]["numax_uhz"] for nm in MODELS},
                          "mock": {nm: mocks[nm]["nu_c_uhz"] for nm in MODELS},
                          "mock_bic": {nm: mocks[nm]["bic"] for nm in MODELS}})
            for row, source in ((0, "kepler"), (1, "mock")):
                a = axes[row, j]
                a.loglog(f * MICROHERTZ_PER_DAY, lc["psd"][m] * to, color="0.9", lw=0.5)
                a.loglog(f[: m.sum() // k * k].reshape(-1, k).mean(1) * MICROHERTZ_PER_DAY,
                         lc["psd"][m][: m.sum() // k * k].reshape(-1, k).mean(1) * to, color="0.65", lw=2.2,
                         label="Kepler (smoothed)" if (row, j) == (0, 0) else None)
                for name in MODELS:
                    p_ = np.asarray(r["fits"][name]["p"] if source == "kepler" else mocks[name]["p"])
                    from gaia_asteroseismology.conventions import one_sided_psd
                    from gaia_asteroseismology.stars.star_model import kernel_from_modes
                    k_ = model_modes(name, p_[: len(model_bounds(name, 0.0, 0.0)[0])])
                    floor = 10 ** p_[5] if source == "kepler" else 0.0          # the Kepler fit's white floor
                    a.loglog(f * MICROHERTZ_PER_DAY, (one_sided_psd(kernel_from_modes(k_), f) + floor) * to,
                             color=MODEL_COLOUR[name], lw=1.6, label=MODEL_LABEL[name])
                a.axvline(r["numax_kepler_uhz"], color="tab:red", ls=":", lw=1.5)
                a.set(xlim=(0.05, 50), ylim=(np.percentile(lc["psd"][m] * to, 1) / 3, lc["psd"][m].max() * to * 5))
                a.xaxis.set_major_formatter(plain)
            axes[0, j].set_title(f"KIC {r['kic']}, $\\nu_{{\\max}}$ = {r['numax_kepler_uhz']:.2g} µHz")
            axes[1, j].set_xlabel("frequency [µHz]")
        axes[0, 0].set_ylabel("fitted to Kepler\n" + r"PSD [ppm$^2$/µHz]")
        axes[1, 0].set_ylabel("fitted to the Gaia mock\n" + r"PSD [ppm$^2$/µHz]")
        axes[0, 0].legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bg06_fits_kepler_and_mock.pdf", bbox_inches="tight")
        plt.close(fig)
    (OUT / "fits_both.json").write_text(json.dumps(saved, indent=1))
    return saved


GOF_BIN = 20                       # adjacent frequencies averaged for the binned χ² (natural resolution, 1/T)


def binned_chi2(power, model, k: int = GOF_BIN) -> tuple[float, int]:
    """Binned χ² per degree of freedom of a spectrum against a model: at the natural resolution P(f)/S(f) is
    independently χ²₂/2 (mean 1, variance 1) when S is right, so the mean r̄ of k adjacent ratios has variance 1/k and
    χ²_ν = (1/M) Σ_m k (r̄_m − 1)² over the M bins is 1 ± √(2/M). Returns (χ²_ν, M)."""
    r = np.asarray(power) / np.asarray(model)
    m = r.size // k
    if m == 0:
        return float("nan"), 0
    rb = r[: m * k].reshape(m, k).mean(1)
    return float(np.mean(k * (rb - 1) ** 2)), int(m)


CALIBRATION_BAND = (100.0, 270.0)  # µHz: well above every star's ν_max and granulation, where the spectrum is white-ish


def chi2_calibration(n: int = 40) -> dict:
    """The binned χ²_ν's null check: on ``n`` stars, over ``CALIBRATION_BAND`` where the spectrum is smooth, against a
    quadratic fit of ln P in f (its mean corrected by Euler's γ, since E ln(χ²₂/2) = −γ); a calibrated statistic gives
    1 ± √(2/M). Also the lag-one correlation of P/S (0 for independent frequencies). Saved to ``chi2_null.json``."""
    rows = json.loads((OUT / "compare.json").read_text())
    pick = [rows[i] for i in np.unique(np.round(np.linspace(0, len(rows) - 1, n)).astype(int))]
    out = []
    for r in pick:
        lc = load(r["kic"])
        fu = lc["f"] * MICROHERTZ_PER_DAY
        w = (fu > CALIBRATION_BAND[0]) & (fu < CALIBRATION_BAND[1])
        power = lc["psd"][w]
        c = np.polyfit(fu[w], np.log(power), 2)
        model = np.exp(np.polyval(c, fu[w]) + np.euler_gamma)
        chi2, m = binned_chi2(power, model)
        ratio = power / model
        out.append({"kic": r["kic"], "chi2": chi2, "bins": m, "lag1": float(np.corrcoef(ratio[:-1], ratio[1:])[0, 1])})
    (OUT / "chi2_null.json").write_text(json.dumps(out))
    return out


def laplace_sigma(cost, p, bounds, h: float = 1e-3) -> float:
    """σ of p[0] (log₁₀ ν_c) from the curvature of −ln L at its minimum: central differences over the parameters not
    on a bound (those on one held fixed), H⁻¹[0, 0]^½; NaN where the curvature is not positive definite."""
    p = np.asarray(p, float)
    free = [i for i, (lo, hi) in enumerate(bounds) if min(p[i] - lo, hi - p[i]) > 2 * h]
    if 0 not in free:
        return float("nan")
    n = len(free)
    hess = np.empty((n, n))
    f0 = cost(p)
    for a, i in enumerate(free):
        for b, j in enumerate(free[a:], a):
            def at(di, dj, i=i, j=j):
                q = p.copy()
                q[i] += di
                q[j] += dj
                return cost(q)
            if i == j:
                v = (at(h, 0) - 2 * f0 + at(-h, 0)) / h**2
            else:
                v = (at(h, h) - at(h, -h) - at(-h, h) + at(-h, -h)) / (4 * h * h)
            hess[a, b] = hess[b, a] = v
    try:
        cov = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        return float("nan")
    if not np.all(np.linalg.eigvalsh(hess) > 0):
        return float("nan")
    return float(np.sqrt(cov[0, 0]))


def mock_fit_checked(st: dict, name: str = "T") -> dict:
    """``fit_mock`` plus its checks: σ(log₁₀ ν_c) from the curvature of the exact GP likelihood, and the whitened
    residuals' χ²/N = yᵀ(K + σ²I)⁻¹y / N about the fitted mean (1 ± √(2/N) when the model is right)."""
    import celerite2

    from gaia_asteroseismology.stars.star_model import kernel_from_modes
    s73 = _study73()
    from types import SimpleNamespace
    here = SimpleNamespace(model_bounds=model_bounds, model_modes=model_modes)
    t, y, sig = gaia_sampled(load(st["kic"]))
    fit = fit_mock(st, name)
    p = np.asarray(fit["p"])

    def cost(q):
        try:
            modes, jit, mu = s73.gp_parts(name, q, here)
            gp = celerite2.GaussianProcess(kernel_from_modes(modes), mean=mu)
            gp.compute(t, diag=sig**2 + jit**2, quiet=True)
            ll = gp.log_likelihood(y)
        except (ValueError, ZeroDivisionError, celerite2.driver.LinAlgError):
            return 1e30
        return -ll if np.isfinite(ll) else 1e30
    bounds, _ = model_bounds(name, p[0], 0.0)
    bounds = [(p[0] - 1.0, p[0] + 1.0)] + bounds[1:]
    bounds[5] = (-5.0, -0.5)
    bounds += [(-0.5, 0.5)]
    modes, jit, mu = s73.gp_parts(name, p, here)
    tau = np.abs(t[:, None] - t[None, :])
    cov = kernel_from_modes(modes).get_value(tau) + np.diag(sig**2 + jit**2)
    resid = y - mu
    chi2 = float(resid @ np.linalg.solve(cov, resid) / t.size)
    return {"nu_c_uhz": fit["nu_c_uhz"], "sigma_log_nu": laplace_sigma(cost, p, bounds), "chi2_n": chi2,
            "n": int(t.size), "p": fit["p"]}


def goodness():
    """For every star of the comparison (``compare.json``): each model's binned χ²_ν against Kepler's spectrum, over the
    Whittle band and over ν_max/2–2ν_max (Yu et al.'s ν_max); the template's σ(log₁₀ ν_c) from the Kepler fit's
    curvature; the template fitted to the Gaia mock with its σ and whitened χ²; and the pulls of both against Yu et
    al.'s ν_max, (log ν_c − log ν_max) / √(σ² + σ_Yu²). Saved after each star to ``goodness.json``."""
    z = np.load(support.DATA / "dr3_rehearsal" / "kepler_yu20.npz")
    yu = {int(k): (float(n), float(e)) for k, n, e in zip(z["KIC"], z["numax"], z["e_numax"], strict=True)}
    sel = {s_["kic"]: s_ for s_ in json.loads((OUT / "selection.json").read_text())}
    rows = json.loads((OUT / "compare.json").read_text())
    out_file = OUT / "goodness.json"
    done = json.loads(out_file.read_text()) if out_file.exists() else []
    seen = {r["kic"] for r in done}
    for k, r in enumerate(rows):
        if r["kic"] in seen:
            continue
        lc = load(r["kic"])
        m = (lc["f"] * MICROHERTZ_PER_DAY >= WHITTLE_BAND[0]) & (lc["f"] * MICROHERTZ_PER_DAY <= WHITTLE_BAND[1])
        f, power = lc["f"][m], lc["psd"][m]
        nu_yu, e_yu = yu[r["kic"]]
        win = (f * MICROHERTZ_PER_DAY >= nu_yu / 2) & (f * MICROHERTZ_PER_DAY <= 2 * nu_yu)
        chi2 = {}
        for name in MODELS:
            model = model_psd(name, np.asarray(r["fits"][name]["p"]), f)
            chi2[name] = {"band": binned_chi2(power, model)[0], "window": binned_chi2(power[win], model[win])[0]}
        t_fit = r["fits"]["T"]
        nu0 = np.log10(r["numax_kepler_uhz"] / MICROHERTZ_PER_DAY)
        bounds, _ = model_bounds("T", nu0, np.log10(np.median(power[-200:])))

        def cost(q, f=f, power=power):
            try:
                model = model_psd("T", q, f)
            except (ValueError, ZeroDivisionError):
                return 1e30
            if not np.all(np.isfinite(model)) or np.any(model <= 0):
                return 1e30
            return float(np.sum(np.log(model) + power / model))
        sig_k = laplace_sigma(cost, t_fit["p"], bounds)
        mock = mock_fit_checked(sel[r["kic"]], "T")
        s_yu = e_yu / (nu_yu * np.log(10))

        def pull(nu, s, nu_yu=nu_yu, s_yu=s_yu):
            return float((np.log10(nu) - np.log10(nu_yu)) / np.hypot(s, s_yu))
        row = {"kic": r["kic"], "numax_yu_uhz": nu_yu, "e_numax_yu_uhz": e_yu, "bins_band": int(binned_chi2(power, power)[1]),
               "bins_window": int(binned_chi2(power[win], power[win])[1]), "chi2": chi2,
               "kepler": {"nu_c_uhz": t_fit["numax_uhz"], "sigma_log_nu": sig_k, "pull": pull(t_fit["numax_uhz"], sig_k)},
               "mock": mock | {"pull": pull(mock["nu_c_uhz"], mock["sigma_log_nu"])}}
        done.append(row)
        out_file.write_text(json.dumps(done))
        print(f"{k + 1}/{len(rows)} KIC {r['kic']} ν_max {nu_yu:.2f}: χ²_ν(T) band {chi2['T']['band']:.1f} window "
              f"{chi2['T']['window']:.1f}; Kepler ν_c {t_fit['numax_uhz']:.2f} ± {sig_k:.3f} dex pull {row['kepler']['pull']:+.1f}; "
              f"mock ν_c {mock['nu_c_uhz']:.2f} ± {mock['sigma_log_nu']:.2f} dex pull {row['mock']['pull']:+.1f}, "
              f"χ²/N {mock['chi2_n']:.2f}", flush=True)


def add_models():
    """Fit the models missing from each row of ``compare.json`` (a model added to ``MODELS`` later) and their
    divergences from the template at DR4's epochs; then refresh ``goodness.json``'s χ²_ν for every model and the Kepler
    pull of each model's ν_c (``kepler_pulls``)."""
    out_file = OUT / "compare.json"
    rows = json.loads(out_file.read_text())
    for k, r in enumerate(rows):
        todo = [m for m in MODELS if m not in r["fits"]]
        if not todo:
            continue
        lc = load(r["kic"])
        for m in todo:
            r["fits"][m] = fit_model(lc, r["numax_kepler_uhz"], m)
            r["gaia_kl"][m] = gaia_divergence(lc, r["fits"][m], r["fits"]["T"])
        out_file.write_text(json.dumps(rows))
        print(f"{k + 1}/{len(rows)} KIC {r['kic']}: " + ", ".join(
            f"{m} ΔBIC(T − {m}) {r['fits']['T']['bic'] - r['fits'][m]['bic']:.0f}, ν_c {r['fits'][m]['numax_uhz']:.2f}"
            f" (Yu {r['numax_kepler_uhz']:.2f})" for m in todo), flush=True)
    refresh_goodness()


def refresh_goodness():
    """``goodness.json``: χ²_ν of every model (band, window) and, per model, ν_c's curvature σ and pull against Yu et al."""
    rows = {r["kic"]: r for r in json.loads((OUT / "compare.json").read_text())}
    gfile = OUT / "goodness.json"
    gof = json.loads(gfile.read_text())
    for g in gof:
        r = rows[g["kic"]]
        lc = load(g["kic"])
        m = (lc["f"] * MICROHERTZ_PER_DAY >= WHITTLE_BAND[0]) & (lc["f"] * MICROHERTZ_PER_DAY <= WHITTLE_BAND[1])
        f, power = lc["f"][m], lc["psd"][m]
        nu_yu, e_yu = g["numax_yu_uhz"], g["e_numax_yu_uhz"]
        win = (f * MICROHERTZ_PER_DAY >= nu_yu / 2) & (f * MICROHERTZ_PER_DAY <= 2 * nu_yu)
        s_yu = e_yu / (nu_yu * np.log(10))
        g.setdefault("pulls", {})
        for name in [m_ for m_ in MODELS if m_ in r["fits"]]:
            p = np.asarray(r["fits"][name]["p"])
            model = model_psd(name, p, f)
            g["chi2"][name] = {"band": binned_chi2(power, model)[0], "window": binned_chi2(power[win], model[win])[0]}
            if name in g["pulls"]:
                continue
            bounds, _ = model_bounds(name, np.log10(r["numax_kepler_uhz"] / MICROHERTZ_PER_DAY),
                                     np.log10(np.median(power[-200:])))

            def cost(q, f=f, power=power, name=name):
                try:
                    mod = model_psd(name, q, f)
                except (ValueError, ZeroDivisionError):
                    return 1e30
                if not np.all(np.isfinite(mod)) or np.any(mod <= 0):
                    return 1e30
                return float(np.sum(np.log(mod) + power / mod))
            sig = laplace_sigma(cost, p, bounds)
            nu = r["fits"][name]["numax_uhz"]
            g["pulls"][name] = {"nu_c_uhz": nu, "sigma_log_nu": sig,
                                "pull": float((np.log10(nu) - np.log10(nu_yu)) / np.hypot(sig, s_yu))}
    gfile.write_text(json.dumps(gof))


COMB_STARS = 60


def fit_comb(n: int = COMB_STARS):
    """The ℓ = 0, 1, 2 comb (``P``) fitted to ``n`` stars spanning ν_max with its orders pinned to Yu et al.'s Δν
    (``fit_model``'s ``dnu_uhz``), into ``compare.json``; then ``refresh_goodness``."""
    z = np.load(support.DATA / "dr3_rehearsal" / "kepler_yu20.npz")
    yu_dnu = {int(k): float(d) for k, d in zip(z["KIC"], z["Dnu"], strict=True)}
    out_file = OUT / "compare.json"
    rows = json.loads(out_file.read_text())
    order = sorted(range(len(rows)), key=lambda i: rows[i]["numax_kepler_uhz"])
    pick = [order[i] for i in np.unique(np.round(np.linspace(0, len(order) - 1, n)).astype(int))]
    for k, i in enumerate(pick):
        r = rows[i]
        if "P" in r["fits"]:
            continue
        lc = load(r["kic"])
        f = fit_model(lc, r["numax_kepler_uhz"], "P", dnu_uhz=yu_dnu[r["kic"]])
        r["fits"]["P"] = f
        r["gaia_kl"]["P"] = gaia_divergence(lc, f, r["fits"]["T"])
        out_file.write_text(json.dumps(rows))
        nu = 10 ** f["p"][0] * MICROHERTZ_PER_DAY
        print(f"{k + 1}/{len(pick)} KIC {r['kic']}: ν_c {nu:.2f} (Yu {r['numax_kepler_uhz']:.2f}), Δν {nu / 10 ** f['p'][3]:.3f}"
              f" (Yu {yu_dnu[r['kic']]:.3f}), ΔBIC(T − P) {r['fits']['T']['bic'] - f['bic']:.0f}, "
              f"ΔBIC(N − P) {r['fits']['N']['bic'] - f['bic']:.0f}", flush=True)


COVERAGE_STARS = 40


def coverage(n: int = COVERAGE_STARS):
    """The per-star stage's posterior (``fit_star``: the grid on the Gaia mock, no LSP) for ``n`` stars spanning
    ν_max, saved after each to ``coverage.json``: its ν_max percentiles against Yu et al.'s ν_max."""
    out_file = OUT / "coverage.json"
    rows = json.loads(out_file.read_text()) if out_file.exists() else []
    done = {r["kic"] for r in rows}
    for k, st in enumerate(sample_stars(json.loads((OUT / "selection.json").read_text()), n)):
        if st["kic"] in done:
            continue
        r = fit_star(st, lsp=False)
        rows.append(r)
        out_file.write_text(json.dumps(rows, default=float))
        print(f"{k + 1}/{n} KIC {st['kic']} ν_max {st['numax_uhz']:.2f}: posterior "
              f"{r.get('numax_16_uhz', np.nan):.2f}–{r.get('numax_50_uhz', np.nan):.2f}–{r.get('numax_84_uhz', np.nan):.2f}"
              f" ({r['seconds']:.0f} s)", flush=True)


def figure_goodness_fits(n: int = 8):
    """bg07: the template fitted to Kepler's spectrum for ``n`` stars across ν_max: the spectrum (raw, and averaged over
    ``GOF_BIN`` frequencies) with the fit (top), and the averaged ratio P/S with its expected ±2σ = ±2/√k (bottom);
    Yu et al.'s ν_max dotted, the fit's ν_c dashed, χ²_ν over the band and the window in each title."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from misspecification_figures import style
    gof = {r["kic"]: r for r in json.loads((OUT / "goodness.json").read_text())}
    rows = sorted([r for r in json.loads((OUT / "compare.json").read_text()) if r["kic"] in gof],
                  key=lambda r: r["numax_kepler_uhz"])
    pick = [rows[i] for i in np.unique(np.round(np.linspace(0.03, 0.97, n) * (len(rows) - 1)).astype(int))]
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    to = 1e12 / MICROHERTZ_PER_DAY
    cols = 4
    with style(), plt.rc_context({"axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                                  "axes.titlesize": 12}):
        nrow = 2 * int(np.ceil(len(pick) / cols))
        fig, axes = plt.subplots(nrow, cols, figsize=(4.4 * cols, 2.9 * nrow), squeeze=False,
                                 gridspec_kw={"height_ratios": [2.2, 1] * (nrow // 2)})
        for j, r in enumerate(pick):
            a, b = axes[2 * (j // cols), j % cols], axes[2 * (j // cols) + 1, j % cols]
            g = gof[r["kic"]]
            lc = load(r["kic"])
            m = (lc["f"] * MICROHERTZ_PER_DAY >= WHITTLE_BAND[0]) & (lc["f"] * MICROHERTZ_PER_DAY <= WHITTLE_BAND[1])
            f, power = lc["f"][m], lc["psd"][m]
            model = model_psd("T", np.asarray(r["fits"]["T"]["p"]), f)
            model_n = model_psd("N", np.asarray(r["fits"]["N"]["p"]), f) if "N" in r["fits"] else None
            k = GOF_BIN
            nb = f.size // k
            fb = f[: nb * k].reshape(nb, k).mean(1) * MICROHERTZ_PER_DAY
            a.loglog(f * MICROHERTZ_PER_DAY, power * to, color="0.88", lw=0.4)
            a.loglog(fb, power[: nb * k].reshape(nb, k).mean(1) * to, color="0.45", lw=1.6, label="Kepler (averaged)")
            a.loglog(f * MICROHERTZ_PER_DAY, model * to, color="k", lw=1.8, label="template")
            rb = (power / model)[: nb * k].reshape(nb, k).mean(1)
            b.semilogx(fb, rb, color="k", lw=1.2)
            if model_n is not None:
                a.loglog(f * MICROHERTZ_PER_DAY, model_n * to, color="tab:red", lw=1.8, label="proposed")
                b.semilogx(fb, (power / model_n)[: nb * k].reshape(nb, k).mean(1), color="tab:red", lw=1.2)
            b.axhline(1, color="k", lw=1)
            b.fill_between([WHITTLE_BAND[0], WHITTLE_BAND[1]], 1 - 2 / np.sqrt(k), 1 + 2 / np.sqrt(k), color="tab:green",
                           alpha=0.25, lw=0)
            for ax in (a, b):
                ax.axvline(g["numax_yu_uhz"], color="tab:red", ls=":", lw=1.6)
                ax.axvline(r["fits"]["T"]["numax_uhz"], color="k", ls="--", lw=1.2)
                if model_n is not None:
                    ax.axvline(r["fits"]["N"]["numax_uhz"], color="tab:red", ls="--", lw=1.2)
                ax.set_xlim(*WHITTLE_BAND)
                ax.xaxis.set_major_formatter(plain)
                ax.xaxis.set_minor_formatter(NullFormatter())
            a.set_ylim(np.percentile(power * to, 2) / 3, power.max() * to * 3)
            a.set_xticklabels([])
            b.set_ylim(0, 4)
            cn = g["chi2"].get("N", {}).get("window", np.nan)
            a.set_title(f"$\\nu_{{\\max}}$ {g['numax_yu_uhz']:.2g} µHz: $\\chi^2_\\nu$ near $\\nu_{{\\max}}$ "
                        f"{g['chi2']['T']['window']:.1f} → {cn:.1f}")
            if j % cols == 0:
                a.set_ylabel(r"PSD [ppm$^2$/µHz]")
                b.set_ylabel("data / fit")
            if j // cols == (len(pick) - 1) // cols:
                b.set_xlabel("frequency [µHz]")
        axes[0, 0].legend(frameon=False, loc="lower left", fontsize=11)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bg07_template_goodness.pdf", bbox_inches="tight")
        plt.close(fig)


def goodness_summary(rows=None) -> dict:
    """From ``goodness.json``: each model's median χ²_ν over the band and near ν_max, the share of stars it fits
    acceptably (χ²_ν below the null check's 95th percentile, ``chi2_calibration``); for the template's ν_c from Kepler and from the Gaia mock, the median
    |pull| and the shares within 1σ and 2σ of Yu et al.'s ν_max; the median offset |log ν_c/ν_max|."""
    rows = rows if rows is not None else json.loads((OUT / "goodness.json").read_text())
    null = np.array([r_["chi2"] for r_ in json.loads((OUT / "chi2_null.json").read_text())])
    null95 = float(np.percentile(null, 95))
    out = {"stars": len(rows), "chi2": {}, "ok": {}, "null_median": float(np.median(null)), "null95": null95}
    for name in [m_ for m_ in MODELS if all(m_ in r["chi2"] for r in rows)]:
        band = np.array([r["chi2"][name]["band"] for r in rows])
        win = np.array([r["chi2"][name]["window"] for r in rows])
        mw = np.array([r["bins_window"] for r in rows])
        fine = np.isfinite(win) & (mw > 0)
        out["chi2"][name] = {"band": float(np.median(band)), "window": float(np.median(win[fine]))}
        out["ok"][name] = {"band": float(np.mean(band < null95)), "window": float(np.mean(win[fine] < null95))}
    out["pulls"] = {}
    for name in MODELS:
        if not all(name in r.get("pulls", {}) for r in rows):
            continue
        pull = np.array([r["pulls"][name]["pull"] for r in rows])
        ok = np.isfinite(pull)
        off = np.log10([r["pulls"][name]["nu_c_uhz"] / r["numax_yu_uhz"] for r in rows])
        out["pulls"][name] = {"n": int(ok.sum()), "abs_pull": float(np.median(np.abs(pull[ok]))),
                              "in1": float(np.mean(np.abs(pull[ok]) < 1)), "in2": float(np.mean(np.abs(pull[ok]) < 2)),
                              "offset": float(np.median(off)), "abs_offset": float(np.median(np.abs(off))),
                              "sigma": float(np.nanmedian([r["pulls"][name]["sigma_log_nu"] for r in rows]))}
    for src in ("kepler", "mock"):
        pull = np.array([r[src]["pull"] for r in rows])
        ok = np.isfinite(pull)
        off = np.abs(np.log10([r[src]["nu_c_uhz"] / r["numax_yu_uhz"] for r in rows]))
        sig = np.array([r[src]["sigma_log_nu"] for r in rows])
        out[src] = {"n": int(ok.sum()), "abs_pull": float(np.median(np.abs(pull[ok]))),
                    "in1": float(np.mean(np.abs(pull[ok]) < 1)), "in2": float(np.mean(np.abs(pull[ok]) < 2)),
                    "offset": float(np.median(off)), "sigma": float(np.nanmedian(sig)),
                    "factor2": float(np.mean(off > np.log10(2)))}
    chi = np.array([r["mock"]["chi2_n"] for r in rows])
    out["mock"]["chi2_n"] = float(np.median(chi))
    out["mock"]["epochs"] = int(np.median([r["mock"]["n"] for r in rows]))
    return out


def figure_goodness_summary():
    """bg08: (a) each model's χ²_ν against Kepler's spectrum near ν_max, star by star (cumulative; 1 is a fit as good
    as the noise allows); (b) the template's ν_c against Yu et al.'s ν_max, from Kepler and from the Gaia mock, with
    their ±1σ; (c) the pulls, beside N(0, 1)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    rows = json.loads((OUT / "goodness.json").read_text())
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    with style(), plt.rc_context({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
                                  "legend.fontsize": 12, "axes.titlesize": 14}):
        fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
        for name in [m_ for m_ in MODELS if all(m_ in r["chi2"] for r in rows)]:
            v = np.sort([r["chi2"][name]["window"] for r in rows if r["bins_window"] > 0])
            ax[0].semilogx(v, np.arange(1, v.size + 1) / v.size, color=MODEL_COLOUR[name], lw=2, label=SHORT_LABEL[name])
        ax[0].axvline(1, color="0.5", ls=":")
        ax[0].set(xlabel=r"$\chi^2_\nu$ near $\nu_{\max}$", ylabel="share of stars below", title="(a) fit to Kepler")
        ax[0].xaxis.set_major_formatter(plain)
        ax[0].legend(frameon=False, loc="upper left", fontsize=11)
        nu = np.array([r["numax_yu_uhz"] for r in rows])
        for src, colour, lab, dx in (("T", "k", "template", 0.97), ("N", "tab:red", "proposed", 1.03)):
            ratio = np.log10([r["pulls"][src]["nu_c_uhz"] / r["numax_yu_uhz"] for r in rows])
            sig = np.array([r["pulls"][src]["sigma_log_nu"] for r in rows])
            ax[1].errorbar(nu * dx, ratio, yerr=np.where(np.isfinite(sig), sig, 0), fmt="o", ms=3.5, color=colour,
                           elinewidth=1, alpha=0.7, label=lab)
            pull = np.array([r["pulls"][src]["pull"] for r in rows])
            pull = np.clip(pull[np.isfinite(pull)], -10, 10)
            ax[2].hist(pull, bins=np.linspace(-10, 10, 41), histtype="step", lw=2, color=colour, density=True, label=lab)
        ax[1].axhline(0, color="tab:red", ls=":")
        ax[1].set_xscale("log")
        ax[1].xaxis.set_major_formatter(plain)
        ax[1].set(xlabel=r"Yu et al.'s $\nu_{\max}$ [µHz]", ylabel=r"$\log_{10}(\nu_c/\nu_{\max})$",
                  title=r"(b) $\nu_c$ fitted to Kepler", ylim=(-0.6, 0.6))
        ax[1].legend(frameon=False, loc="upper left")
        x = np.linspace(-10, 10, 400)
        ax[2].plot(x, np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), color="0.5", ls="--", label="N(0, 1)")
        ax[2].set(xlabel="pull (clipped at ±10)", ylabel="density", title="(c) pulls against Yu et al.")
        ax[2].legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bg08_goodness_summary.pdf", bbox_inches="tight")
        plt.close(fig)


def template_numbers() -> dict:
    """Chapter A57's numbers (prefix ``tq``): the binned χ² and its null check, each model's ν_c against Yu et al.'s
    ν_max, the proposed model N against the template by bin of ν_max, the comb P on its 60 stars, and the Gaia-mock
    posteriors' coverage."""
    tag = {"T": "T", "T+b": "Tb", "T-gf": "Tgf", "C": "C", "N": "N", "P": "P"}
    d = goodness_summary()
    out = {"tqStars": str(d["stars"]), "tqNullMed": f"{d['null_median']:.1f}", "tqNullHigh": f"{d['null95']:.1f}",
           "tqBin": str(GOF_BIN), "tqNullStars": str(len(json.loads((OUT / "chi2_null.json").read_text()))),
           "tqNullLag": f"{np.median([r_['lag1'] for r_ in json.loads((OUT / 'chi2_null.json').read_text())]):.2f}"}
    for m_, t_ in tag.items():
        if m_ in d["chi2"]:
            out.update({f"tqChiBand{t_}": f"{d['chi2'][m_]['band']:.1f}", f"tqChiWin{t_}": f"{d['chi2'][m_]['window']:.1f}",
                        f"tqOkBand{t_}": f"{100 * d['ok'][m_]['band']:.0f}", f"tqOkWin{t_}": f"{100 * d['ok'][m_]['window']:.0f}"})
        if m_ in d["pulls"]:
            v = d["pulls"][m_]
            out.update({f"tqInOne{t_}": f"{100 * v['in1']:.0f}", f"tqInTwo{t_}": f"{100 * v['in2']:.0f}",
                        f"tqOff{t_}": f"{v['offset']:+.3f}", f"tqAbsOff{t_}": f"{v['abs_offset']:.3f}",
                        f"tqSig{t_}": f"{v['sigma']:.3f}", f"tqPull{t_}": f"{v['abs_pull']:.1f}"})
    gof = json.loads((OUT / "goodness.json").read_text())
    high = [np.log10(r_["pulls"]["T"]["nu_c_uhz"] / r_["numax_yu_uhz"]) for r_ in gof if r_["numax_yu_uhz"] >= 1]
    out["tqOffHighT"] = f"{np.median(high):+.2f}"
    rows = json.loads((OUT / "compare.json").read_text())
    six = ("T", "T-g", "T-gf", "T+b", "C", "N")
    for k, (lo, hi) in enumerate(zip(NU_BINS[:-1], NU_BINS[1:], strict=True)):
        sel = [r_ for r_ in rows if lo <= r_["numax_kepler_uhz"] < hi]
        w = "tqBin" + "ABCD"[k]
        out.update({f"{w}N": str(len(sel)),
                    f"{w}Dbic": f"{np.median([r_['fits']['T']['bic'] - r_['fits']['N']['bic'] for r_ in sel]):.0f}",
                    f"{w}Best": f"{100 * np.mean([min(six, key=lambda n_, r_=r_: r_['fits'][n_]['bic']) == 'N' for r_ in sel]):.0f}",
                    f"{w}Kl": f"{np.median([r_['gaia_kl']['N'] for r_ in sel]):.2f}",
                    f"{w}Distinct": f"{100 * np.mean([r_['gaia_kl']['N'] > 1 for r_ in sel]):.0f}"})
    cov = [r_ for r_ in json.loads((OUT / "coverage.json").read_text()) if "numax_50_uhz" in r_]
    nu = np.array([r_["numax_kepler_uhz"] for r_ in cov])
    lo_, md_, hi_ = (np.array([r_[f"numax_{q}_uhz"] for r_ in cov]) for q in ("16", "50", "84"))
    inside = (lo_ <= nu) & (nu <= hi_)
    width = np.log10(hi_ / lo_)
    off = np.log10(md_ / nu)
    out.update({"tqCovStars": str(len(cov)), "tqCovIn": str(int(inside.sum())), "tqCovShare": f"{100 * inside.mean():.0f}",
                "tqCovWidth": f"{np.median(width):.1f}", "tqCovFactor": f"{10 ** np.median(width):.0f}",
                "tqCovSeconds": f"{np.median([r_['seconds'] for r_ in cov]):.0f}",
                "tqCovRows": str(int(np.median([r_['rows'] for r_ in cov])))})
    for k, (lo, hi) in enumerate(zip(NU_BINS[:-1], NU_BINS[1:], strict=True)):
        s_ = (nu >= lo) & (nu < hi)
        w = "tqCov" + "ABCD"[k]
        out.update({f"{w}N": str(int(s_.sum())), f"{w}In": str(int(inside[s_].sum())),
                    f"{w}Width": f"{np.median(width[s_]):.1f}", f"{w}Off": f"{np.median(off[s_]):+.2f}"})
    z = np.load(support.DATA / "dr3_rehearsal" / "kepler_yu20.npz")
    yu_dnu = {int(k_): float(v_) for k_, v_ in zip(z["KIC"], z["Dnu"], strict=True)}
    for m_ in ("N", "C"):
        lr = np.log10([10 ** r_["fits"][m_]["p"][0] * MICROHERTZ_PER_DAY / 10 ** r_["fits"][m_]["p"][3] / yu_dnu[r_["kic"]]
                       for r_ in rows])
        out.update({f"tq{m_}DnuOne": f"{100 * np.mean(np.abs(lr) < 0.06):.0f}",
                    f"tq{m_}DnuHalf": f"{100 * np.mean(np.abs(lr + np.log10(2)) < 0.06):.0f}",
                    f"tq{m_}DnuDouble": f"{100 * np.mean(np.abs(lr - np.log10(2)) < 0.06):.0f}"})
    out["tqNAtBound"] = str(int(sum(abs(np.log10(r_["fits"]["N"]["numax_uhz"] / r_["numax_kepler_uhz"])) > 0.49 for r_ in rows)))
    comb = [r_ for r_ in rows if "P" in r_["fits"]]
    if comb:
        dn = [10 ** r_["fits"]["P"]["p"][0] * MICROHERTZ_PER_DAY / 10 ** r_["fits"]["P"]["p"][3] / yu_dnu[r_["kic"]]
              for r_ in comb]
        out.update({"tqCombStars": str(len(comb)),
                    "tqCombDbicT": f"{np.median([r_['fits']['T']['bic'] - r_['fits']['P']['bic'] for r_ in comb]):.0f}",
                    "tqCombDbicN": f"{np.median([r_['fits']['N']['bic'] - r_['fits']['P']['bic'] for r_ in comb]):.0f}",
                    "tqCombBetterN": f"{100 * np.mean([r_['fits']['P']['bic'] < r_['fits']['N']['bic'] - 10 for r_ in comb]):.0f}",
                    "tqCombDnu": f"{np.median(np.abs(np.log10(dn))):.3f}",
                    "tqCombKl": f"{np.median([r_['gaia_kl']['P'] for r_ in comb]):.2f}"})
    return out


def numbers() -> dict:
    """The chapter's numbers (prefix ``kln``) from the saved selection, exchange file, fits and template fits."""
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    sel = json.loads((OUT / "selection.json").read_text())
    z = np.load(support.DATA / "dr3_rehearsal" / "kepler_yu20.npz")
    log_l = np.log10(np.where(z["L"].astype(float) > 0, z["L"].astype(float), np.nan))
    ok = (np.isfinite(log_l) & (log_l >= L_BINS[0]) & np.isfinite(z["numax"].astype(float))
          & np.isfinite(z["Amp"].astype(float)))
    counts = np.asarray(read_lightcurves(OUT / "lightcurves.h5").lightcurves.count)
    nu = np.array([s_["numax_uhz"] for s_ in sel])
    out = {"klnCatalogue": f"{int(z['KIC'].size):,}".replace(",", "\\,"), "klnInT": f"{int(ok.sum()):,}".replace(",", "\\,"),
           "klnSelected": str(len(sel)), "klnDownloaded": str(int(counts.size)),
           "klnNuLow": f"{nu.min():.2g}", "klnNuMedian": f"{np.median(nu):.2g}", "klnNuHigh": f"{nu.max():.2g}",
           "klnEpochs": str(int(np.max(counts))), "klnEpochsSet": str(int(np.load(support.DATA / "dr4_sampling.npz")[
               f"t_{DR4_SET}"].size)), "klnRowsOk": str(int((counts >= 30).sum())),
           "klnGaiaSigma": f"{1e3 * GAIA_SIGMA:.0f}"}
    fits = json.loads((OUT / "fits.json").read_text())
    plain = [f for f in fits if not f["lsp"] and "numax_50_uhz" in f]
    inside = [f for f in plain if f["numax_16_uhz"] <= f["numax_kepler_uhz"] <= f["numax_84_uhz"]]
    outside = [f for f in plain if f not in inside]
    lspk = [f["log_k"] for f in fits if f["lsp"] and "numax_50_uhz" in f]
    out.update({"klnFitN": str(len(plain)), "klnFitInside": str(len(inside)),
                "klnFitOutsideRatioLow": f"{min(f['numax_50_uhz'] / f['numax_kepler_uhz'] for f in outside):.1f}",
                "klnFitOutsideRatioHigh": f"{max(f['numax_50_uhz'] / f['numax_kepler_uhz'] for f in outside):.1f}",
                "klnLogKLow": f"{min(lspk):.1f}", "klnLogKHigh": f"{max(lspk):.1f}",
                "klnFitSeconds": f"{np.median([f['seconds'] for f in plain]):.0f}"})
    if (OUT / "compare.json").exists():
        summ = compare_summary()
        out["klcStars"] = str(summ["stars"])
        for k, b in enumerate(summ["bins"]):
            w = "klcBin" + "ABCD"[k]
            out[f"{w}N"] = str(b["n"])
            out[f"{w}Dbic"] = f"{b['dbic']:.0f}"
            out[f"{w}Distinct"] = f"{100 * b['distinct']:.0f}"
            for m, tag in (("T", "T"), ("T-g", "Tg"), ("T-gf", "Tgf"), ("T+b", "Tb"), ("C", "C")):
                out[f"{w}Share{tag}"] = f"{100 * b['share'][m]:.0f}"
                out[f"{w}Err{tag}"] = f"{b['error'][m]:.2f}"
                if m != "T":
                    out[f"{w}Kl{tag}"] = f"{b['kl'][m]:.2f}"
    if (OUT / "fits_both.json").exists():
        for k, r in enumerate(json.loads((OUT / "fits_both.json").read_text())):
            w = "kfb" + "ABCD"[k]
            out[f"{w}Nu"] = f"{r['numax_kepler_uhz']:.2f}"
            kep, mock = list(r["kepler"].values()), list(r["mock"].values())
            out[f"{w}KepLow"], out[f"{w}KepHigh"] = f"{min(kep):.2f}", f"{max(kep):.2f}"
            out[f"{w}MockLow"], out[f"{w}MockHigh"] = f"{min(mock):.2f}", f"{max(mock):.2f}"
    for k, r in enumerate(json.loads((OUT / "template_fits.json").read_text())):
        w = "klnT" + "ABCD"[k]
        out.update({f"{w}Kic": str(r["kic"]), f"{w}Nu": f"{r['numax_kepler']:.2f}",
                    f"{w}FitNu": f"{r['kepler']['numax_uhz']:.2f}", f"{w}FitQ": f"{r['kepler']['quality']:.1f}",
                    f"{w}BgNu": f"{r['kepler_background']['numax_uhz']:.2f}",
                    f"{w}BgQ": f"{r['kepler_background']['quality']:.1f}",
                    f"{w}Gain": f"{r['kepler']['neg_log_l'] - r['kepler_background']['neg_log_l']:.0f}",
                    f"{w}GaiaNu": f"{r['gaia']['numax_uhz']:.2f}", f"{w}GaiaQ": f"{r['gaia']['quality']:.0f}"})
    return out


if __name__ == "__main__":
    if "--fetch" in sys.argv[1:]:
        fetch()
    if "--exchange" in sys.argv[1:]:
        print(write_exchange())
    if "--fit" in sys.argv[1:]:
        picked = sample_stars(json.loads((OUT / "selection.json").read_text()), 8)
        fits = []
        for st in picked:
            for lsp in (False, True):
                fits.append(fit_star(st, lsp))
                print(json.dumps({k: fits[-1][k] for k in ("kic", "lsp", "seconds", "numax_kepler_uhz")
                                  if k in fits[-1]} | {k: round(fits[-1].get(k, np.nan), 3) for k in
                                                        ("numax_16_uhz", "numax_50_uhz", "numax_84_uhz")}),
                      flush=True)
                (OUT / "fits.json").write_text(json.dumps(fits, indent=1, default=float))
    if "--figures" in sys.argv[1:]:
        figures()
        if (OUT / "fits.json").exists():
            figure_fits()
    if "--compare" in sys.argv[1:]:
        compare()
    if "--fits-both" in sys.argv[1:]:
        for row in figure_fits_both():
            print(json.dumps(row))
    if "--compare-figure" in sys.argv[1:]:
        figure_compare()
    if "--template-numbers" in sys.argv[1:]:
        support.replace_numbers("tq", template_numbers())
    if "--numbers" in sys.argv[1:]:
        support.replace_numbers("kln", numbers())
    if "--goodness" in sys.argv[1:]:
        goodness()
    if "--chi2-null" in sys.argv[1:]:
        res = chi2_calibration()
        print(np.median([r_["chi2"] for r_ in res]), np.mean([abs(r_["chi2"] - 1) < 3 * np.sqrt(2 / r_["bins"]) for r_ in res]),
              np.median([r_["lag1"] for r_ in res]))
    if "--comb" in sys.argv[1:]:
        fit_comb()
        refresh_goodness()
    if "--add-models" in sys.argv[1:]:
        add_models()
    if "--coverage" in sys.argv[1:]:
        coverage()
    if "--goodness-figures" in sys.argv[1:]:
        figure_goodness_fits()
        figure_goodness_summary()
        print(json.dumps(goodness_summary(), indent=1))
    if "--template-fits" in sys.argv[1:]:
        for row in figure_template_fits():
            print(json.dumps(row, default=float))
