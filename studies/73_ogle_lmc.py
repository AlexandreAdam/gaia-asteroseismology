"""
Study 73: is the nested template right at long periods? OGLE-III's small-amplitude red giants in the LMC as the test
(T1.6L; lab notebook Q "The large-amplitude giants", Chapter A55).

Gaia's sparse sampling sees the long periods best, and there the template's shape matters most for T1 (study 72: below
ν_max = 0.5 µHz the models Kepler prefers differ from the template at DR4's epochs for half the stars). Kepler cannot
test that regime well: its asteroseismic light curves are filtered at 80 days and its quarterly rolls spoil longer
timescales. OGLE-III observed the LMC's long-period variables for about eight years at a cadence of days (Soszyński et
al. 2009, AcA 59, 239): OGLE's small-amplitude red giants (OSARGs) and semi-regulars, at a known distance, many of them
at T1's luminosities, and with baselines long enough for the long secondary periods too.

  --fetch   the catalogue's tables (README, OSARGs.dat, SRVs.dat; each star's mean I and V magnitudes, up to three
            periods and their I amplitudes) and 300 I-band light curves (HJD − 2450000, I, its error), 75 drawn at
            random (seed 73) from the OSARGs and semi-regulars together in each of four bins of mean I (13–14, 14–15,
            15–16, 16–16.5: roughly T1's luminosities at the LMC's distance modulus of 18.48), from
            https://www.astrouw.edu.pl/ogle/ogle3/OIII-CVS/lmc/lpv/ into data/ogle_lmc_lpv/ (~10 MB), with
            selection.json.

    python studies/73_ogle_lmc.py --fetch
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

BASE = "https://www.astrouw.edu.pl/ogle/ogle3/OIII-CVS/lmc/lpv/"
OUT = support.DATA / "ogle_lmc_lpv"
TABLES = ("README", "OSARGs.dat", "SRVs.dat")
SEED = 73
I_BINS = (13.0, 14.0, 15.0, 16.0, 16.5)
PER_BIN = 75


def _get(url: str, path: Path) -> None:
    """One file, unless it is already there."""
    if path.exists() and path.stat().st_size > 0:
        return
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def read_table(path: Path, kind: str) -> list[dict]:
    """A catalogue table (README's byte columns): ID, mean I, mean V, three periods [d] and their I amplitudes [mag]."""
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith("OGLE-LMC-LPV-"):
            continue

        def num(a, b, line=line):
            try:
                return float(line[a - 1:b])
            except ValueError:
                return float("nan")
        rows.append({"id": line[0:18].strip(), "kind": kind, "I": num(21, 26), "V": num(28, 33),
                     "p1": num(35, 43), "a1": num(45, 49), "p2": num(51, 59), "a2": num(61, 65),
                     "p3": num(67, 75), "a3": num(77, 81)})
    return rows


def selection(rows: list[dict]) -> list[dict]:
    """``PER_BIN`` stars at random in each bin of mean I (module docstring)."""
    rng = np.random.default_rng(SEED)
    i_mag = np.array([r["I"] for r in rows])
    chosen = []
    for lo, hi in zip(I_BINS[:-1], I_BINS[1:], strict=True):
        pool = np.flatnonzero((i_mag >= lo) & (i_mag < hi))
        chosen += list(rng.choice(pool, min(PER_BIN, pool.size), replace=False))
    return [rows[i] for i in sorted(chosen)]


def fetch():
    """The tables, then the selected stars' I-band light curves (module docstring)."""
    (OUT / "I").mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        _get(BASE + name, OUT / name)
    rows = read_table(OUT / "OSARGs.dat", "OSARG") + read_table(OUT / "SRVs.dat", "SRV")
    chosen = selection(rows)
    (OUT / "selection.json").write_text(json.dumps(chosen, indent=1))
    failed = []
    for k, r in enumerate(chosen):
        try:
            _get(f"{BASE}phot/I/{r['id']}.dat", OUT / "I" / f"{r['id']}.dat")
        except OSError as error:
            failed.append([r["id"], str(error)[:100]])
        if (k + 1) % 25 == 0:
            print(f"{k + 1}/{len(chosen)}", flush=True)
        time.sleep(0.2)                                   # gently
    (OUT / "failed.json").write_text(json.dumps(failed))
    print(f"done: {len(chosen) - len(failed)} light curves, {len(failed)} failed; {len(rows)} stars in the tables",
          flush=True)


MICROHERTZ_PER_DAY = 1e6 / 86400.0


def load(star_id: str) -> dict:
    """A light curve as relative flux: t [HJD − 2450000], y = 10^(−0.4 (I − ⟨I⟩)) − 1 (⟨I⟩ the flux-mean), σ_y."""
    x = np.loadtxt(OUT / "I" / f"{star_id}.dat", ndmin=2)
    t, mag, err = x[:, 0], x[:, 1], x[:, 2]
    order = np.argsort(t)
    t, mag, err = t[order], mag[order], err[order]
    flux = 10 ** (-0.4 * mag)
    ref = np.mean(flux)
    return {"t": t, "y": flux / ref - 1.0, "sigma": 0.921 * err * flux / ref}


def spectrum(lc: dict, f=None):
    """Lomb–Scargle on ``f`` [d⁻¹] (default: 1/(2 × baseline) to 0.5 d⁻¹, log-spaced), scaled so that it integrates to
    the light curve's variance less its noise: a display of the spectrum, its window spreading the power."""
    from astropy.timeseries import LombScargle
    if f is None:
        f = np.geomspace(0.5 / np.ptp(lc["t"]), 0.5, 3000)
    p = LombScargle(lc["t"], lc["y"], lc["sigma"]).power(f, normalization="psd")
    var = max(np.var(lc["y"]) - np.mean(lc["sigma"] ** 2), 1e-12)
    return f, p * var / np.trapezoid(p, f)


def sample(rows: list[dict], n: int) -> list[dict]:
    """``n`` stars spanning the primary period (its quantiles)."""
    rows = sorted([r for r in rows if np.isfinite(r["p1"])], key=lambda r: r["p1"])
    return [rows[i] for i in np.unique(np.round(np.linspace(0, len(rows) - 1, n)).astype(int))]


def figure_spectra():
    """bh01: eight OGLE stars across their primary period: the I-band spectrum (Lomb–Scargle, smoothed in black), the
    template's at ν_c = 1/P₁ and the light curve's rms for Q = 5 and 30 (as Chapter A55's bg01), the catalogue's
    periods marked (primary red, secondary and tertiary grey)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from misspecification_figures import style
    s72 = _study72()
    sel = sample(json.loads((OUT / "selection.json").read_text()), 8)
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    with style(), plt.rc_context({"axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                                  "axes.titlesize": 13, "legend.fontsize": 12}):
        fig, axes = plt.subplots(2, 4, figsize=(16.0, 7.6))
        for a, r in zip(axes.flat, sel, strict=False):
            lc = load(r["id"])
            f, psd = spectrum(lc)
            to = 1e12 / MICROHERTZ_PER_DAY
            a.loglog(f * MICROHERTZ_PER_DAY, psd * to, color="0.75", lw=0.6)
            k = 15
            a.loglog(f[: f.size // k * k].reshape(-1, k).mean(1) * MICROHERTZ_PER_DAY,
                     psd[: f.size // k * k].reshape(-1, k).mean(1) * to, color="k", lw=1.3)
            rms = float(np.sqrt(max(np.var(lc["y"]) - np.mean(lc["sigma"] ** 2), 1e-12)))
            for q, colour in ((5.0, "tab:orange"), (30.0, "tab:blue")):
                a.loglog(f * MICROHERTZ_PER_DAY, s72.template_psd(1 / r["p1"], rms, f, q) * to, color=colour, lw=1.6,
                         label=f"template, Q = {q:g}")
            for key, colour in (("p1", "tab:red"), ("p2", "0.4"), ("p3", "0.4")):
                if np.isfinite(r[key]) and r[key] > 0:
                    a.axvline(MICROHERTZ_PER_DAY / r[key], color=colour, ls="--", lw=1.2)
            a.set(title=f"{r['kind']}, P$_1$ = {r['p1']:.0f} d, I = {r['I']:.1f}", xlim=(f[0] * MICROHERTZ_PER_DAY, 6))
            a.set_ylim(np.percentile(psd * to, 2) / 3, psd.max() * to * 5)
            a.xaxis.set_major_formatter(plain)
        for a in axes[1]:
            a.set_xlabel("frequency [µHz]")
        for a in axes[:, 0]:
            a.set_ylabel(r"PSD [ppm$^2$/µHz]")
        axes[0, 0].legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bh01_ogle_spectra.pdf", bbox_inches="tight")
        plt.close(fig)


GP_MODELS = ("T", "T+L", "T-g+L", "T-gf+L", "T+b+L")
LSP_BOUNDS = ((-4.0, 0.0), (np.log10(300.0), np.log10(4000.0)), (0.0, np.log10(30.0)))   # log σ_L, log P_L, log Q_L


def gp_parts(name: str, p, s72):
    """The SHO terms of a time-domain model (study 72's ``model_modes`` for the template's part, its parameters
    p[0:k]) and the LSP (one SHO, as the model's ``NestedTemplateLSP``), and the jitter (p[5] read as log₁₀ σ_j, added
    to OGLE's errors in quadrature). Returns (modes, σ_j, mean)."""
    from gaia_asteroseismology.stars.star_model import SHOMode
    base = name.replace("+L", "")
    _, names = s72.model_bounds(base, 0.0, 0.0)
    k = len(names)
    modes = list(s72.model_modes(base, p[:k]))
    i = k
    if name.endswith("+L"):
        modes.append(SHOMode(10 ** p[i], 10 ** p[i + 1], 10 ** p[i + 2]))
        i += 3
    return modes, 10 ** p[5], p[i]


def fit_gp(lc: dict, star: dict, name: str, s72) -> dict:
    """Model ``name`` fitted to the light curve by its exact Gaussian-process likelihood (celerite2: the modes' SHO
    terms, the LSP's, OGLE's errors plus a free jitter, a free mean), maximized by L-BFGS-B from starts at each catalogued
    frequency within the template's range (and Q 5, 30), the LSP at the longest catalogued period ≥ 300 d (else 800 d).
    BIC = 2 (−ln L) + k ln N."""
    import celerite2
    from scipy.optimize import minimize

    from gaia_asteroseismology.stars.star_model import kernel_from_modes
    t, y, sig = lc["t"], lc["y"], lc["sigma"]
    freqs = [1 / star[k] for k in ("p1", "p2", "p3") if np.isfinite(star[k]) and 2.0 < star[k] < 300.0]
    freqs = freqs or [1 / star["p1"]]
    long = [star[k] for k in ("p1", "p2", "p3") if np.isfinite(star[k]) and star[k] >= 300.0]
    p_lsp = np.log10(min(max(long), 4000.0)) if long else np.log10(800.0)
    rms = np.log10(max(np.std(y), 1e-4))
    base = name.replace("+L", "")
    best = None
    for nu in freqs:
        nu0 = np.log10(nu)
        bounds, names = s72.model_bounds(base, nu0, np.log10(np.median(sig)))
        bounds = [(nu0 - 0.6, nu0 + 0.6)] + bounds[1:]
        bounds[5] = (-5.0, -0.5)                                          # the jitter
        if name.endswith("+L"):
            bounds += list(LSP_BOUNDS)
        bounds += [(-0.5, 0.5)]                                           # the mean

        def cost(p):
            try:
                modes, jit, mu = gp_parts(name, p, s72)
                gp = celerite2.GaussianProcess(kernel_from_modes(modes), mean=mu)
                gp.compute(t, diag=sig**2 + jit**2, quiet=True)
                ll = gp.log_likelihood(y)
            except (ValueError, ZeroDivisionError, celerite2.driver.LinAlgError):
                return 1e30
            return -ll if np.isfinite(ll) else 1e30
        for q0 in (0.7, 1.5):
            p0 = [nu0, rms, q0, 0.5, np.log10(3.0), -3.0]
            if base in ("C", "N"):
                p0 = [nu0, rms, q0, np.log10(3.0), 0.0, -3.0]
            if base == "N":
                p0 += [rms - 0.3, 0.0, rms - 0.6, 0.0, rms - 0.6, nu0 - 1.0]
            if base in ("T-g", "T-gf"):
                p0 += [rms - 0.3]
            if base == "T-gf":
                p0 += [0.0]
            if base == "T+b":
                p0 += [rms - 0.3, nu0 - 0.7]
            if name.endswith("+L"):
                p0 += [rms - 0.3, p_lsp, 0.5]
            p0 += [0.0]
            p0 = [min(max(v, lo), hi) for v, (lo, hi) in zip(p0, bounds, strict=True)]
            r = minimize(cost, p0, method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
    k = len(best.x)
    return {"model": name, "p": best.x.tolist(), "neg_log_l": float(best.fun), "k": k,
            "bic": float(2 * best.fun + k * np.log(t.size)), "nu_c_uhz": 10 ** best.x[0] * MICROHERTZ_PER_DAY}


def dr4_divergence(fit_a: dict, fit_b: dict, s72, sigma: float = 4.0e-3) -> float:
    """KL between two fitted models' Gaussian processes at DR4's LMC epochs (``data/dr4_sampling.npz``, ``t_lmc``), with
    T1's epoch error: the expected log-likelihood ratio per star; below ~1 Gaia cannot tell them apart."""
    from gaia_asteroseismology.stars.star_model import kernel_from_modes
    t = np.sort(np.load(support.DATA / "dr4_sampling.npz")["t_lmc"].astype(float))
    tau = np.abs(t[:, None] - t[None, :])

    def cov(fit):
        modes, _, _ = gp_parts(fit["model"], np.asarray(fit["p"]), s72)
        return kernel_from_modes(modes).get_value(tau) + sigma**2 * np.eye(t.size)
    ka, kb = cov(fit_a), cov(fit_b)
    return float(0.5 * (np.trace(np.linalg.solve(kb, ka)) - t.size + np.linalg.slogdet(kb)[1] - np.linalg.slogdet(ka)[1]))


def compare():
    """Every time-domain model on every star (``GP_MODELS``), saved after each star to ``compare.json``, with each
    model's divergence from T+L at DR4's LMC epochs."""
    s72 = _study72()
    sel = json.loads((OUT / "selection.json").read_text())
    out_file = OUT / "compare.json"
    rows = json.loads(out_file.read_text()) if out_file.exists() else []
    done = {r["id"] for r in rows}
    for k, st in enumerate(sel):
        if st["id"] in done:
            continue
        lc = load(st["id"])
        fits = {name: fit_gp(lc, st, name, s72) for name in GP_MODELS}
        row = {**st, "n": int(lc["t"].size), "fits": fits,
               "dr4_kl": {n: dr4_divergence(fits[n], fits["T+L"], s72) for n in GP_MODELS if n != "T+L"}}
        rows.append(row)
        out_file.write_text(json.dumps(rows))
        best = min(GP_MODELS, key=lambda n: fits[n]["bic"])
        print(f"{k + 1}/{len(sel)} {st['id']} P1 {st['p1']:.0f} d: best {best}, ΔBIC(T+L − best) "
              f"{fits['T+L']['bic'] - fits[best]['bic']:.0f}, KL at DR4 {row['dr4_kl'].get(best, 0):.2f}", flush=True)


NEW_MODELS = ("N+L",)


def add_models():
    """The proposed template with its LSP (``NEW_MODELS``) fitted to every star of ``compare.json``, saved after each,
    with its divergence from T+L at DR4's epochs."""
    s72 = _study72()
    sel = {st["id"]: st for st in json.loads((OUT / "selection.json").read_text())}
    out_file = OUT / "compare.json"
    rows = json.loads(out_file.read_text())
    for k, r in enumerate(rows):
        todo = [m for m in NEW_MODELS if m not in r["fits"]]
        if not todo:
            continue
        lc = load(r["id"])
        for m in todo:
            r["fits"][m] = fit_gp(lc, sel[r["id"]], m, s72)
            r["dr4_kl"][m] = dr4_divergence(r["fits"][m], r["fits"]["T+L"], s72)
        out_file.write_text(json.dumps(rows))
        best_old = min(GP_MODELS, key=lambda n, r=r: r["fits"][n]["bic"])
        print(f"{k + 1}/{len(rows)} {r['id']}: ΔBIC(T+L − N+L) {r['fits']['T+L']['bic'] - r['fits']['N+L']['bic']:.0f}, "
              f"ΔBIC({best_old} − N+L) {r['fits'][best_old]['bic'] - r['fits']['N+L']['bic']:.0f}, "
              f"ν_c {r['fits']['N+L']['nu_c_uhz']:.3f} vs T+L {r['fits']['T+L']['nu_c_uhz']:.3f} µHz", flush=True)


def new_numbers() -> dict:
    """Chapter A57's OGLE numbers (prefix ``ogn``): for the stars with N+L fitted, its share as the best of all models
    (BIC), the shares where it beats T+L and the best earlier model by ΔBIC > 10, the median ΔBIC (T+L − N+L), the median
    |log₁₀ ν_c(N+L)/ν_c(T+L)| over every star and where N+L wins, and the shares beyond 0.1 dex. (No KL here: the
    divergence at DR4's epochs drops each fit's jitter, which T+L uses for power N+L puts in a background term.)"""
    rows = [r for r in json.loads((OUT / "compare.json").read_text()) if "N+L" in r["fits"]]
    allm = GP_MODELS + NEW_MODELS
    best = [min(allm, key=lambda n, r=r: r["fits"][n]["bic"]) for r in rows]
    gain_tl = np.array([r["fits"]["T+L"]["bic"] - r["fits"]["N+L"]["bic"] for r in rows])
    gain_old = np.array([min(r["fits"][n]["bic"] for n in GP_MODELS) - r["fits"]["N+L"]["bic"] for r in rows])
    wins = gain_old > 10
    shift = np.abs(np.log10([r["fits"]["N+L"]["nu_c_uhz"] / r["fits"]["T+L"]["nu_c_uhz"] for r in rows]))
    return {"ognStars": str(len(rows)), "ognBest": f"{100 * np.mean([b == 'N+L' for b in best]):.0f}",
            "ognBeatsTL": f"{100 * np.mean(gain_tl > 10):.0f}", "ognBeatsOld": f"{100 * wins.mean():.0f}",
            "ognDbic": f"{np.median(gain_tl):.0f}",
            "ognShift": f"{np.median(shift[wins]):.3f}" if wins.any() else "--",
            "ognShiftBig": f"{100 * np.mean(shift[wins] > 0.1):.0f}" if wins.any() else "--",
            "ognShiftAll": f"{np.median(shift):.3f}", "ognShiftAllBig": f"{100 * np.mean(shift > 0.1):.0f}",
            "ognWins": str(int(wins.sum()))}


NU_BINS = (0.0, 0.25, 0.5, 1.0, 100.0)
NU_LABELS = ("$<0.25$", "0.25–0.5", "0.5–1", "$>1$")
GP_COLOUR = {"T": "k", "T+L": "0.55", "T-g+L": "tab:green", "T-gf+L": "tab:orange", "T+b+L": "tab:blue"}
GP_COLOUR["N+L"] = "tab:red"
GP_LABEL = {"N+L": "proposed + LSP", "T": "template", "T+L": "template + LSP", "T-g+L": "granulation's amplitude free + LSP",
            "T-gf+L": "granulation free + LSP", "T+b+L": "a further background + LSP"}


def compare_summary(rows=None) -> list[dict]:
    """By bin of the best model's ν_c: each model's share of the stars it fits best (BIC), the share where an LSP model
    beats the template by ΔBIC > 10, the median ΔBIC of the template with the LSP against the best, the median
    |log₁₀ ν_c| between them, and the share of stars whose best model Gaia could tell from T+L at DR4's epochs."""
    rows = rows or json.loads((OUT / "compare.json").read_text())
    out = []
    for lo, hi in zip(NU_BINS[:-1], NU_BINS[1:], strict=True):
        sel = []
        for r in rows:
            best = min(GP_MODELS, key=lambda n, r=r: r["fits"][n]["bic"])
            if lo <= r["fits"][best]["nu_c_uhz"] < hi:
                sel.append((r, best))
        bests = [b for _, b in sel]
        kl = np.array([r["dr4_kl"].get(b, 0.0) for r, b in sel])
        out.append({"n": len(sel), "share": {m: bests.count(m) / len(sel) for m in GP_MODELS},
                    "lsp": float(np.mean([min(r["fits"][n]["bic"] for n in GP_MODELS[1:]) < r["fits"]["T"]["bic"] - 10
                                          for r, _ in sel])),
                    "dbic": float(np.median([r["fits"]["T+L"]["bic"] - r["fits"][b]["bic"] for r, b in sel])),
                    "dnu": float(np.median([abs(np.log10(r["fits"]["T+L"]["nu_c_uhz"] / r["fits"][b]["nu_c_uhz"]))
                                            for r, b in sel])),
                    "distinct": float(np.mean(kl > 1.0)), "kl": float(np.median(kl))})
    return out


def figure_compare():
    """bh02: the models on OGLE's 300 light curves, by bin of ν_c: the share of stars each fits best (left), the
    median |log₁₀ ν_c| of the template with the LSP against the best model (middle), and the share of stars whose best
    model Gaia could tell from the template with the LSP at DR4's LMC epochs, KL > 1 nat (right)."""
    import matplotlib.pyplot as plt
    from misspecification_figures import style
    summ = compare_summary()
    x = np.arange(len(summ))
    with style(), plt.rc_context({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
                                  "legend.fontsize": 11, "axes.titlesize": 14}):
        fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16.0, 4.8))
        bottom = np.zeros(len(summ))
        for m in GP_MODELS:
            v = np.array([100 * b["share"][m] for b in summ])
            a1.bar(x, v, 0.6, bottom=bottom, color=GP_COLOUR[m], label=GP_LABEL[m])
            bottom += v
        a1.set(ylabel=r"stars it fits best [\%]", title="best model (BIC)", ylim=(0, 100))
        a2.plot(x, [b["dnu"] for b in summ], "o-", color="k", ms=9, lw=2)
        a2.set(ylabel=r"median $|\log_{10}\nu_c|$ difference [dex]", title="template + LSP against the best",
               ylim=(0, None))
        a3.bar(x, [100 * b["distinct"] for b in summ], 0.6, color="0.4")
        a3.set(ylabel=r"stars [\%]", title="Gaia tells the best from the template", ylim=(0, 100))
        for a in (a1, a2, a3):
            a.set_xticks(x, NU_LABELS)
            a.set_xlabel(r"$\nu_c$ [µHz]")
        a1.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=2)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bh02_ogle_model_comparison.pdf", bbox_inches="tight")
        plt.close(fig)


def numbers() -> dict:
    rows = json.loads((OUT / "compare.json").read_text())
    n = np.array([r["n"] for r in rows])
    p1 = np.array([r["p1"] for r in rows])
    out = {"ogcStars": str(len(rows)), "ogcTables": "90\\,332", "ogcOsarg": str(sum(r["kind"] == "OSARG" for r in rows)),
           "ogcSrv": str(sum(r["kind"] == "SRV" for r in rows)), "ogcPoints": str(int(np.median(n))),
           "ogcPeriodLow": f"{np.percentile(p1, 5):.0f}", "ogcPeriodHigh": f"{np.percentile(p1, 95):.0f}",
           "ogcPeriodMedian": f"{np.median(p1):.0f}", "ogcLsp": str(int(sum(
               (np.isfinite(r["p2"]) and r["p2"] >= 300) or (np.isfinite(r["p3"]) and r["p3"] >= 300) for r in rows))),
           "ogcEpochs": str(int(np.load(support.DATA / "dr4_sampling.npz")["t_lmc"].size))}
    for k, b in enumerate(compare_summary(rows)):
        w = "ogcBin" + "ABCD"[k]
        out.update({f"{w}N": str(b["n"]), f"{w}Lsp": f"{100 * b['lsp']:.0f}", f"{w}Dbic": f"{b['dbic']:.0f}",
                    f"{w}Dnu": f"{b['dnu']:.3f}", f"{w}Distinct": f"{100 * b['distinct']:.0f}",
                    f"{w}Template": f"{100 * (b['share']['T'] + b['share']['T+L']):.0f}"})
    return out


def _study72():
    import importlib.util
    spec = importlib.util.spec_from_file_location("s72", Path(__file__).with_name("72_kepler_luminous.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    if "--fetch" in sys.argv[1:]:
        fetch()
    if "--compare" in sys.argv[1:]:
        compare()
    if "--add-models" in sys.argv[1:]:
        add_models()
    if "--new-numbers" in sys.argv[1:]:
        support.replace_numbers("ogn", new_numbers())
    if "--figures" in sys.argv[1:]:
        figure_spectra()
        figure_compare()
        support.replace_numbers("ogc", numbers())
