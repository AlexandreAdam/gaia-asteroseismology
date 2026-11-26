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
    stars = {"lightcurves": "kepler-luminous-v0/input/lightcurves.h5", "lsp_bands": 8, "max_minutes": 15.0,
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
    if "--template-fits" in sys.argv[1:]:
        for row in figure_template_fits():
            print(json.dumps(row, default=float))
