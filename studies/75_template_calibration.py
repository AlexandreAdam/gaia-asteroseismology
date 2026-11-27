"""
Study 75: the template's calibration, ν_c → ν_max and c Δν_SR(ν_c) → Δν, at Gaia's resolution (PLAN T1.6L (c); lab
notebook A58).

The template is a measuring stick (A57): its ν_c and c are its own parameters, related to ν_max and Δν by a calibration
whose bias is measured. This study measures it. For each of study 72's Kepler luminous giants:

* **the truth**: the richer model N fitted to Kepler (study 72; the radial comb with its background untied), whose
  spectrum fits Kepler and whose own ν_c sits on Yu et al.'s ν_max to ~0.01 dex (A57);
* **the template at Gaia's resolution**: its pseudo-true parameters against that truth on DR4's epochs, the KL-nearest
  template (study 74's ``template_at``), with the Fisher errors on log₁₀ ν_c and log₁₀ c, for three sky positions (DR4's
  epochs at ecliptic latitude 70°, near Kepler's field; on the ecliptic, the sparsest; at 45°, the densest) and three
  epoch errors (T1's 4 × 10⁻³ and four times smaller and larger: the signal-to-noise ratio's range);
* **the calibration**: for the stars whose ν_c (Δν) Gaia measures (Fisher σ < 0.1 dex),

      log₁₀ ν_max^Yu = log₁₀ ν_c* + a + b (log₁₀ ν_c* − x₀) + ε,     ε ~ N(0, σ_Yu² + s²),

  and the same for Δν with log₁₀ (c* Δν_SR(ν_c*)), by maximum likelihood (x₀ = log₁₀ 0.5 µHz); s the intrinsic scatter
  of the calibration, to compare with the per-star errors. Fitted on half the stars (a seeded split), tested on the
  other: the held-out pulls (y − ŷ) / √(σ_Yu² + s²) and their PP plot. Separately per sky position and epoch error, so
  that the calibration's dependence on Gaia's sampling and on S/N is measured.

**The fixed-shape test** (``--fixed-shape``; lab notebook A59's question, 2026-11-27): Gaia constrains neither the
template's spacing c nor its shape s (A59), so can both be fixed without moving ν_c? At T1's epoch error on the three sky
positions, the pseudo-true fit again with c = 1 and s fixed at 0 (one mode: the nested template's single-mode slice) and
at 1 (the full solar-like template; Kepler's fits' median), and with c = 1 and s free (c's own effect), each against the
stored fit with both free; ν_c compared star by star, by ν_max bin, in units of its Fisher error and against the
truth's. Figure bj04, numbers ``tfs…``.

Laptop only (about 2 s a fit; 199 stars × 9 settings, a few hours). Usage:

    python studies/75_template_calibration.py --run        # data/template_calibration.json, resumable
    python studies/75_template_calibration.py --analyse    # figures bj01–bj03, numbers tcal…, data/template_calibration_fit.json
    python studies/75_template_calibration.py --fixed-shape [--truth Npin]   # data/template_fixed_shape.json, resumable
    python studies/75_template_calibration.py --fixed-shape-figures          # bj04, numbers tfs…
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import study_support as support  # noqa: E402

MICROHERTZ_PER_DAY = 1e6 / 86400.0
FIELDS = ("b70", "ecl0", "b45")
SIGMAS = (1.0e-3, 4.0e-3, 1.6e-2)
NOMINAL = ("b70", 4.0e-3)
MEASURED = 0.1                    # dex: Gaia measures ν_c (Δν) when its Fisher error is below this
X0 = np.log10(0.5)                # µHz: the calibration's pivot
SPLIT_SEED = 75
S_MIN = 1e-3                      # dex: the calibration's scatter, bounded below
E_FLOOR = 1e-3                    # dex: each catalogue error, bounded below
OUT = support.DATA / "template_calibration.json"
PINNED = support.DATA / "template_calibration_pinned_truth.json"   # N refitted with its orders pinned to Yu's Δν


def out_file(truth: str = "N"):
    """Where ``run`` writes for a truth: N (study 72's fits) or Npin (N with Δν pinned, ``fit_pinned``)."""
    return OUT if truth == "N" else support.DATA / f"template_calibration_{truth}.json"


def fit_pinned():
    """N refitted to each star's Kepler spectrum with its orders pinned to Yu et al.'s Δν (±30 %; study 72's
    ``fit_model``'s ``dnu_uhz``): a truth whose spacing is the catalogue's, for the Δν calibration. Resumable."""
    s72 = _load("s72", "72_kepler_luminous.py")
    z = np.load(support.DATA / "dr3_rehearsal" / "kepler_yu20.npz")
    yu = {int(k): float(d) for k, d in zip(z["KIC"], z["Dnu"], strict=True)}
    rows = sorted(json.loads((s72.OUT / "compare.json").read_text()), key=lambda r: r["numax_kepler_uhz"])
    out = json.loads(PINNED.read_text()) if PINNED.exists() else {}
    for k, r in enumerate(rows):
        if str(r["kic"]) in out or not (yu.get(r["kic"], 0) > 0):
            continue
        f = s72.fit_model(s72.load(r["kic"]), r["numax_kepler_uhz"], "N", dnu_uhz=yu[r["kic"]])
        out[str(r["kic"])] = {"p": f["p"], "bic": f["bic"], "bic_free": r["fits"]["N"]["bic"]}
        PINNED.write_text(json.dumps(out))
        print(f"{k + 1}/{len(rows)} KIC {r['kic']}: ΔBIC(pinned − free) {f['bic'] - r['fits']['N']['bic']:.0f}", flush=True)


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(truth: str = "N"):
    """Every star of study 72's comparison: the template's pseudo-true ν_c and Δν against the truth (N, or Npin: N
    with Δν pinned) at each sky position and epoch error, saved after each star (resumable)."""
    from gaia_asteroseismology.stars.solar_like import large_separation
    s72, s74 = _load("s72", "72_kepler_luminous.py"), _load("s74", "74_gaia_sensitivity.py")
    z = np.load(support.DATA / "dr3_rehearsal" / "kepler_yu20.npz")
    yu = {int(k): (float(n), float(en), float(d), float(ed)) for k, n, en, d, ed in
          zip(z["KIC"], z["numax"], z["e_numax"], z["Dnu"], z["e_Dnu"], strict=True)}
    rows = sorted(json.loads((s72.OUT / "compare.json").read_text()), key=lambda r: r["numax_kepler_uhz"])
    target = out_file(truth)
    pinned = json.loads(PINNED.read_text()) if truth == "Npin" else {}
    out = json.loads(target.read_text()) if target.exists() else []
    done = {r["kic"] for r in out}
    epochs = {f: s74.epochs(f) for f in FIELDS}
    for k, r in enumerate(rows):
        if r["kic"] in done or (truth == "Npin" and str(r["kic"]) not in pinned):
            continue
        p = np.asarray(r["fits"]["N"]["p"] if truth == "N" else pinned[str(r["kic"])]["p"])
        modes = s72.model_modes("N", p)
        nu_true = 10 ** p[0]
        rms = float(np.sqrt(sum(m.sigma**2 for m in modes)))
        nu_yu, e_nu, dnu_yu, e_dnu = yu[r["kic"]]
        row = {"kic": r["kic"], "numax_yu": nu_yu, "e_numax_yu": e_nu, "dnu_yu": dnu_yu, "e_dnu_yu": e_dnu,
               "nu_true": nu_true * MICROHERTZ_PER_DAY, "dnu_true": nu_true / 10 ** p[3] * MICROHERTZ_PER_DAY,
               "rms": rms, "fits": {}}
        for f in FIELDS:
            for sig in SIGMAS:
                try:
                    t = s74.template_at(modes, epochs[f], nu_true, rms, sigma=sig)
                except (TypeError, ValueError, np.linalg.LinAlgError):
                    continue
                if not np.isfinite(t["kl"]) or t["kl"] >= 1e9:
                    continue
                nu = 10 ** t["log_nu_c"]
                row["fits"][f"{f}/{sig:g}"] = {"nu_c": nu * MICROHERTZ_PER_DAY,
                                               "dnu": 10 ** t["p"][3] * large_separation(nu) * MICROHERTZ_PER_DAY,
                                               "sigma_nu": t["sigma_log_nu_c"], "sigma_c": t["sigma_log_dnu_factor"],
                                               "kl": t["kl"], "p": t["p"]}
        out.append(row)
        target.write_text(json.dumps(out))
        nom = row["fits"].get(f"{NOMINAL[0]}/{NOMINAL[1]:g}", {})
        print(f"{k + 1}/{len(rows)} KIC {r['kic']} ν_max {nu_yu:.2f}: ν_c* {nom.get('nu_c', np.nan):.3f} "
              f"(σ {nom.get('sigma_nu', np.nan):.3f} dex), Δν* {nom.get('dnu', np.nan):.3f} vs Yu {dnu_yu:.3f}; "
              f"{len(row['fits'])}/{len(FIELDS) * len(SIGMAS)} settings", flush=True)


ALIASES = {"nu": (), "dnu": (np.log10(2.0), -np.log10(2.0))}   # y − x of the aliases: Δν* at Δν/2 and at 2Δν
OUTLIER_SD = 0.5                  # dex: the broad component taking whatever is neither the relation nor an alias


def _components(x, y, s_yu, q, quantity: str):
    """Each star's log density under each component (core, the aliases, the outliers) and the fractions, at
    parameters q = (a, b, ln s, logits…)."""
    shifts = ALIASES[quantity]
    a, b, ls = q[:3]
    logits = np.concatenate([[0.0], q[3:]])
    log_f = logits - np.logaddexp.reduce(logits)
    v = s_yu**2 + np.exp(2 * ls)
    mu = x + a + b * (x - X0)
    dens = [-0.5 * ((y - mu) ** 2 / v + np.log(2 * np.pi * v))]
    for d in shifts:
        dens.append(-0.5 * ((y - mu - d) ** 2 / v + np.log(2 * np.pi * v)))
    vo = s_yu**2 + OUTLIER_SD**2
    dens.append(-0.5 * ((y - mu) ** 2 / vo + np.log(2 * np.pi * vo)))
    return np.array(dens) + log_f[:, None], np.exp(log_f)


def calibration_fit(x, y, s_yu, quantity: str = "nu") -> dict:
    """Maximum likelihood of a mixture: the relation y = x + a + b (x − x₀) + ε, ε ~ N(0, s_yu² + s²), its aliases
    (``ALIASES``: for Δν the template's spacing at Δν/2 or 2Δν, y shifted by ±log₁₀ 2) and a broad outlier component
    (``OUTLIER_SD``), with their fractions; (a, b, s) and their errors from the curvature, the fractions, and each
    star's membership (the core's posterior probability). s is bounded below by ``S_MIN`` and each catalogue error by
    ``E_FLOOR`` (a few of Yu et al.'s Δν errors are near zero, which would let s collapse onto them)."""
    from scipy.optimize import minimize
    s_yu = np.maximum(s_yu, E_FLOOR)
    k = len(ALIASES[quantity]) + 1

    def nll(q):
        dens, _ = _components(x, y, s_yu, q, quantity)
        return -float(np.sum(np.logaddexp.reduce(dens, axis=0)))
    best = None
    for s0 in (0.005, 0.02, 0.1):
        q0 = [0.0, 0.0, np.log(s0)] + [-3.0] * k
        r_ = minimize(nll, q0, method="L-BFGS-B",
                      bounds=[(-1.0, 1.0), (-2.0, 2.0), (np.log(S_MIN), 0.0)] + [(-8.0, 3.0)] * k)
        if best is None or r_.fun < best.fun:
            best = r_
    q = best.x
    h = 1e-4
    hess = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            e_i, e_j = np.eye(q.size)[i] * h, np.eye(q.size)[j] * h
            hess[i, j] = (nll(q + e_i + e_j) - nll(q + e_i - e_j) - nll(q - e_i + e_j) + nll(q - e_i - e_j)) / (4 * h * h)
    cov = np.linalg.pinv(hess)
    err = np.sqrt(np.maximum(np.diag(cov), 0))
    dens, frac = _components(x, y, s_yu, q, quantity)
    member = np.exp(dens[0] - np.logaddexp.reduce(dens, axis=0))
    out = {"a": float(q[0]), "b": float(q[1]), "s": float(np.exp(q[2])), "e_a": float(err[0]), "e_b": float(err[1]),
           "e_s": float(np.exp(q[2]) * err[2]), "n": int(x.size), "core": float(frac[0]),
           "outlier": float(frac[-1]), "q": q.tolist(), "n_core": int(np.sum(member > 0.5))}
    if quantity == "dnu":
        out["half"], out["double"] = float(frac[1]), float(frac[2])
    return out


def _arrays(rows, key: str, quantity: str):
    """(x, y, σ_Yu, Fisher σ, kic) for the stars whose ``quantity`` ("nu" or "dnu") Gaia measures at setting ``key``."""
    xs, ys, ss, fs, ks = [], [], [], [], []
    for r in rows:
        f = r["fits"].get(key)
        if f is None:
            continue
        sig = f["sigma_nu"] if quantity == "nu" else f["sigma_c"]
        if not (np.isfinite(sig) and sig < MEASURED):
            continue
        if quantity == "nu":
            x, y, e = np.log10(f["nu_c"]), np.log10(r["numax_yu"]), r["e_numax_yu"] / (r["numax_yu"] * np.log(10))
        else:
            if not (np.isfinite(r["dnu_yu"]) and r["dnu_yu"] > 0):
                continue
            x, y, e = np.log10(f["dnu"]), np.log10(r["dnu_yu"]), r["e_dnu_yu"] / (r["dnu_yu"] * np.log(10))
        xs.append(x)
        ys.append(y)
        ss.append(e)
        fs.append(sig)
        ks.append(r["kic"])
    return np.array(xs), np.array(ys), np.array(ss), np.array(fs), np.array(ks)


def _misses(rows, key: str) -> list[tuple[bool, float]]:
    """(missed, Yu's ν_max) for the stars whose c Gaia measures at ``key``: missed when the template's Δν* is more than
    three Fisher errors from the truth's, i.e. the pseudo-true point sits on another spacing than the truth's."""
    out = []
    for r in rows:
        f = r["fits"].get(key)
        if f and np.isfinite(f["sigma_c"]) and f["sigma_c"] < MEASURED and r["dnu_yu"] > 0:
            out.append((bool(abs(np.log10(f["dnu"] / r["dnu_true"])) > 3 * f["sigma_c"]), r["numax_yu"]))
    return out


RESTART_SETTINGS = ("b70/0.004", "ecl0/0.004", "b45/0.004")   # T1's epoch error at the three sky positions
KL_TIE = 1e-3                                                 # nats: two minima this close are equally good


def restart(truth: str = "Npin"):
    """Is a Δν miss the optimizer's (a local minimum) or the sampling's (an alias the KL prefers or ties)? For every
    missed star at T1's epoch error, restart the pseudo-true fit with the spacing at the truth's and compare the KL."""
    from gaia_asteroseismology.stars.solar_like import large_separation
    from gaia_asteroseismology.stars.star_model import kernel_from_modes
    from gaia_asteroseismology.validation.misspecification import PARAMETERS, TemplateFit
    s72, s74 = _load("s72", "72_kepler_luminous.py"), _load("s74", "74_gaia_sensitivity.py")
    rows = json.loads(out_file(truth).read_text())
    pinned = json.loads(PINNED.read_text()) if truth == "Npin" else {}
    by_kic = {} if truth == "Npin" else {r["kic"]: r for r in json.loads((s72.OUT / "compare.json").read_text())}
    res = {}
    for key in RESTART_SETTINGS:
        field, sig = key.split("/")
        sig = float(sig)
        t = s74.epochs(field)
        tau = np.abs(t[:, None] - t[None, :])
        res[key] = []
        for r in rows:
            f = r["fits"].get(key)
            if not (f and np.isfinite(f["sigma_c"]) and f["sigma_c"] < MEASURED and r["dnu_yu"] > 0
                    and abs(np.log10(f["dnu"] / r["dnu_true"])) > 3 * f["sigma_c"]):
                continue
            p = np.asarray(pinned[str(r["kic"])]["p"] if truth == "Npin" else by_kic[r["kic"]]["fits"]["N"]["p"])
            K = kernel_from_modes(s72.model_modes("N", p)).get_value(tau) + sig**2 * np.eye(t.size)
            fit = TemplateFit(t, np.full(t.size, sig), free=PARAMETERS)
            nu0 = f["p"][0]
            c0 = np.log10(r["dnu_true"] / MICROHERTZ_PER_DAY / large_separation(10**nu0))
            hold = {"log_nu_c": nu0, "log_linewidth": f["p"][1], "shape": f["p"][2],
                    "log_dnu_factor": float(np.clip(c0, -0.99, 0.99)), "log_amplitude": f["p"][4],
                    "error_scale": 1.0, "jitter": 0.0}
            bounds = [(nu0 - 1.0, nu0 + 1.0), (nu0 - 5.0, nu0 + 0.2), (0.0, 1.0), (-1.0, 1.0), (-5.0, 0.0)]
            try:
                q, v = fit.pseudo_true(K, hold, bounds=bounds)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                v = np.inf
            if not np.isfinite(v) or v >= 1e9:
                verdict = "failed"
            elif v < f["kl"] - KL_TIE:
                verdict = "local"
            elif v <= f["kl"] + KL_TIE:
                verdict = "tie"
            else:
                verdict = "alias"
            res[key].append({"kic": r["kic"], "kl_old": f["kl"], "kl_restart": float(v), "verdict": verdict})
            print(key, r["kic"], verdict, flush=True)
    (support.DATA / f"template_calibration_restart_{truth}.json").write_text(json.dumps(res, indent=1))
    return res


FIXED_SETTINGS = ("b70/0.004", "ecl0/0.004", "b45/0.004")      # T1's epoch error at the three sky positions
VARIANTS = {"s0": 0.0, "s1": 1.0, "sfree": None}               # c = 1 in every variant; s fixed, or free
NUMAX_BINS = (0.05, 0.3, 0.5, 1.0, 2.0, 10.0)                  # µHz, Yu et al.'s ν_max
FIXED_OUT = support.DATA / "template_fixed_shape.json"


def fixed_shape(truth: str = "Npin"):
    """The pseudo-true fit with c = 1 and s fixed (or free) for each star at ``FIXED_SETTINGS`` (module docstring),
    started at the free fit's ν_c and at the truth's; saved after each star (resumable)."""
    from gaia_asteroseismology.stars.star_model import kernel_from_modes
    from gaia_asteroseismology.validation.misspecification import PARAMETERS, TemplateFit
    s72, s74 = _load("s72", "72_kepler_luminous.py"), _load("s74", "74_gaia_sensitivity.py")
    rows = json.loads(out_file(truth).read_text())
    pinned = json.loads(PINNED.read_text()) if truth == "Npin" else {}
    by_kic = {} if truth == "Npin" else {r["kic"]: r for r in json.loads((s72.OUT / "compare.json").read_text())}
    out = json.loads(FIXED_OUT.read_text()) if FIXED_OUT.exists() else {}
    fits = {}
    for key in FIXED_SETTINGS:
        field, sig = key.split("/")
        t = s74.epochs(field)
        for v, shape in VARIANTS.items():
            free = tuple(n for n in PARAMETERS if n != "log_dnu_factor" and (shape is None or n != "shape"))
            fits[key, v] = (t, float(sig), TemplateFit(t, np.full(t.size, float(sig)), free=free), free)
    for k, r in enumerate(rows):
        if str(r["kic"]) in out:
            continue
        p_true = np.asarray(pinned[str(r["kic"])]["p"] if truth == "Npin" else by_kic[r["kic"]]["fits"]["N"]["p"])
        modes = s72.model_modes("N", p_true)
        nu_true = r["nu_true"] / MICROHERTZ_PER_DAY
        row = {}
        for key in FIXED_SETTINGS:
            f = r["fits"].get(key)
            if f is None:
                continue
            row[key] = {}
            for v, shape in VARIANTS.items():
                t, sig, fit, free = fits[key, v]
                tau = np.abs(t[:, None] - t[None, :])
                K = kernel_from_modes(modes).get_value(tau) + sig**2 * np.eye(t.size)
                best = None
                for nu0 in (f["p"][0], np.log10(nu_true)):
                    hold = {"log_nu_c": nu0, "log_linewidth": nu0 - 1.0 if nu0 != f["p"][0] else f["p"][1],
                            "shape": 0.5 if shape is None else shape, "log_dnu_factor": 0.0,
                            "log_amplitude": f["p"][4], "error_scale": 1.0, "jitter": 0.0}
                    bounds = {"log_nu_c": (nu0 - 1.0, nu0 + 1.0), "log_linewidth": (nu0 - 5.0, nu0 + 0.2),
                              "shape": (0.0, 1.0), "log_amplitude": (-5.0, 0.0)}
                    try:
                        q, val = fit.pseudo_true(K, hold, bounds=[bounds[n] for n in free])
                    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                        continue
                    if np.isfinite(val) and val < 1e9 and (best is None or val < best[1]):
                        best = (q, val)
                if best is not None:
                    row[key][v] = {"log_nu_c": float(best[0][0]), "kl": best[1]}
        out[str(r["kic"])] = row
        FIXED_OUT.write_text(json.dumps(out))
        nom = row.get(FIXED_SETTINGS[0], {})
        print(f"{k + 1}/{len(rows)} KIC {r['kic']} ν_max {r['numax_yu']:.2f}: Δlog ν_c vs free "
              + ", ".join(f"{v} {nom[v]['log_nu_c'] - r['fits'][FIXED_SETTINGS[0]]['p'][0]:+.4f}"
                          for v in VARIANTS if v in nom), flush=True)
    return out


def fixed_shape_summary(truth: str = "Npin") -> dict:
    """Per setting, variant and ν_max bin, for the stars whose ν_c Gaia measures (free fit's Fisher σ < 0.1 dex): the
    shift from the free fit (median, and in Fisher units), the share shifted by more than 1σ, and the error against the
    truth's ν_c beside the free fit's."""
    rows = {str(r["kic"]): r for r in json.loads(out_file(truth).read_text())}
    fx = json.loads(FIXED_OUT.read_text())
    res = {}
    for key in FIXED_SETTINGS:
        res[key] = {}
        for v in VARIANTS:
            sh, rel, nu, e_free, e_fix = [], [], [], [], []
            for kic, row in fx.items():
                r, f = rows[kic], rows[kic]["fits"].get(key)
                if not (f and v in row.get(key, {}) and np.isfinite(f["sigma_nu"]) and f["sigma_nu"] < MEASURED):
                    continue
                d = row[key][v]["log_nu_c"] - f["p"][0]
                lt = np.log10(r["nu_true"] / MICROHERTZ_PER_DAY)
                sh.append(d)
                rel.append(d / f["sigma_nu"])
                nu.append(r["numax_yu"])
                e_free.append(f["p"][0] - lt)
                e_fix.append(row[key][v]["log_nu_c"] - lt)
            sh, rel, nu, e_free, e_fix = map(np.array, (sh, rel, nu, e_free, e_fix))
            bins = []
            for lo, hi in zip(NUMAX_BINS[:-1], NUMAX_BINS[1:], strict=True):
                m = (nu >= lo) & (nu < hi)
                if m.sum() == 0:
                    bins.append({"lo": lo, "hi": hi, "n": 0})
                    continue
                bins.append({"lo": lo, "hi": hi, "n": int(m.sum()), "shift": float(np.median(sh[m])),
                             "abs_rel": float(np.median(np.abs(rel[m]))), "over1": float(np.mean(np.abs(rel[m]) > 1)),
                             "err_free": float(np.median(np.abs(e_free[m]))),
                             "err_fixed": float(np.median(np.abs(e_fix[m])))})
            res[key][v] = {"n": int(sh.size), "shift": float(np.median(sh)) if sh.size else np.nan,
                           "abs_rel": float(np.median(np.abs(rel))) if sh.size else np.nan,
                           "over1": float(np.mean(np.abs(rel) > 1)) if sh.size else np.nan,
                           "err_free": float(np.median(np.abs(e_free))) if sh.size else np.nan,
                           "err_fixed": float(np.median(np.abs(e_fix))) if sh.size else np.nan, "bins": bins,
                           "points": {"numax": nu.tolist(), "rel": rel.tolist()}}
    return res


def fixed_shape_figures(truth: str = "Npin"):
    """bj04: the shift of ν_c (fixed against free, in Fisher errors) against ν_max, one panel per variant, the three sky
    positions in colour; numbers ``tfs…``."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from misspecification_figures import style
    res = fixed_shape_summary(truth)
    names = {"s0": "one mode ($s=0$)", "s1": "full template ($s=1$)", "sfree": "$s$ free"}
    colours = {"b70/0.004": "k", "ecl0/0.004": "tab:orange", "b45/0.004": "tab:blue"}
    fields = {"b70/0.004": r"$70^\circ$", "ecl0/0.004": "ecliptic", "b45/0.004": r"$45^\circ$"}
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    with style(), plt.rc_context({"axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14,
                                  "legend.fontsize": 13, "axes.titlesize": 15}):
        fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
        for a, v in zip(ax, VARIANTS, strict=True):
            for key in FIXED_SETTINGS:
                pts = res[key][v]["points"]
                a.plot(pts["numax"], np.clip(pts["rel"], -5, 5), "o", ms=5, color=colours[key], alpha=0.7,
                       label=fields[key])
            a.axhspan(-1, 1, color="0.9", zorder=0)
            a.axhline(0, color="0.5", ls=":")
            a.set(xscale="log", xlabel=r"Yu et al.'s $\nu_{\max}$ [µHz]", title=f"$c=1$, {names[v]}", ylim=(-5.3, 5.3))
            a.xaxis.set_major_formatter(plain)
            a.xaxis.set_minor_formatter(NullFormatter())
        ax[0].set_ylabel(r"$\nu_c$ shift from free fit [$\sigma$]")
        ax[0].legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / "bj04_fixed_shape.pdf", bbox_inches="tight")
        plt.close(fig)
    out = {}
    tags = {"b70/0.004": "Nominal", "ecl0/0.004": "Ecliptic", "b45/0.004": "FortyFive"}
    vt = {"s0": "One", "s1": "Full", "sfree": "Free"}
    for key, tag in tags.items():
        for v, t in vt.items():
            r = res[key][v]
            out.update({f"tfs{t}{tag}N": str(r["n"]), f"tfs{t}{tag}Shift": f"{r['shift']:+.4f}",
                        f"tfs{t}{tag}Rel": f"{r['abs_rel']:.2f}", f"tfs{t}{tag}Over": f"{100 * r['over1']:.0f}",
                        f"tfs{t}{tag}ErrFree": f"{r['err_free']:.4f}", f"tfs{t}{tag}ErrFixed": f"{r['err_fixed']:.4f}"})
    for key, tag in tags.items():         # the bin where the single mode errs most: 0.3–0.5 µHz
        b = next(b for b in res[key]["s0"]["bins"] if b["lo"] == 0.3)
        out[f"tfsOne{tag}OverLow"] = f"{100 * b['over1']:.0f}"
        out[f"tfsOne{tag}ErrLow"] = f"{b['err_fixed']:.3f}"
        out[f"tfsOne{tag}ErrFreeLow"] = f"{b['err_free']:.4f}"
    support.replace_numbers("tfs", out)
    (support.DATA / "template_fixed_shape_summary.json").write_text(json.dumps(
        {k: {v: {kk: vv for kk, vv in d.items() if kk != "points"} for v, d in r.items()} for k, r in res.items()},
        indent=1))
    return res


def analyse(truth: str = "N") -> dict:
    """Every setting's calibration (all measured stars), the nominal one's held-out test, and the truth's own offset to
    Yu's (N → Yu: the definition), so that the template → N step and the N → Yu step are reported apart."""
    rows = json.loads(out_file(truth).read_text())
    rng = np.random.default_rng(SPLIT_SEED)
    half = {r["kic"]: bool(b) for r, b in zip(rows, rng.random(len(rows)) < 0.5, strict=True)}
    res = {"stars": len(rows), "settings": {}, "held_out": {}}
    for f in FIELDS:
        for sig in SIGMAS:
            key = f"{f}/{sig:g}"
            res["settings"][key] = {}
            for q in ("nu", "dnu"):
                x, y, e, fs, _ = _arrays(rows, key, q)
                if x.size < 5:
                    continue
                fit = calibration_fit(x, y, e, q)
                fit["fisher_median"] = float(np.median(fs))
                fit["offset_median"] = float(np.median(y - x))
                if q == "dnu":                  # the template's own misses: Δν* off the truth's by > 3 Fisher errors
                    miss = _misses(rows, key)
                    fit["miss"] = float(np.mean([m for m, _ in miss]))
                    fit["miss_numax"] = float(np.median([n for m, n in miss if m])) if any(m for m, _ in miss) else np.nan
                    fit["hit_numax"] = float(np.median([n for m, n in miss if not m]))
                res["settings"][key][q] = fit
    key = f"{NOMINAL[0]}/{NOMINAL[1]:g}"
    for q in ("nu", "dnu"):
        x, y, e, fs, ks = _arrays(rows, key, q)
        train = np.array([half[k] for k in ks])
        fit = calibration_fit(x[train], y[train], e[train], q)
        e_t = np.maximum(e[~train], E_FLOOR)
        dens, _ = _components(x[~train], y[~train], e_t, np.asarray(fit["q"]), q)
        core = np.argmax(dens, axis=0) == 0                 # the test stars the relation claims, not an alias
        pred = x[~train] + fit["a"] + fit["b"] * (x[~train] - X0)
        pull = ((y[~train] - pred) / np.sqrt(e_t**2 + fit["s"] ** 2))[core]
        gaia = ((y[~train] - pred) / np.sqrt(e_t**2 + fit["s"] ** 2 + fs[~train] ** 2))[core]
        gaia_all = (y[~train] - pred) / np.sqrt(e_t**2 + fit["s"] ** 2 + fs[~train] ** 2)     # every test star
        raw_all = (y[~train] - x[~train]) / np.sqrt(e_t**2 + fs[~train] ** 2)              # uncalibrated
        raw = ((y[~train] - x[~train]) / np.sqrt(e_t**2 + fit["s"] ** 2))[core]
        from scipy.stats import kstest, norm
        res["held_out"][q] = {"train": fit, "n_test": int(core.sum()), "n_test_all": int((~train).sum()),
                              "test_core_share": float(core.mean()), "pulls": pull.tolist(),
                              "pulls_raw": raw.tolist(), "pulls_gaia": gaia.tolist(),
                              "pulls_gaia_all": gaia_all.tolist(), "pulls_raw_all": raw_all.tolist(),
                              "within1": float(np.mean(np.abs(gaia_all) < 1)), "within2": float(np.mean(np.abs(gaia_all) < 2)),
                              "within1_raw": float(np.mean(np.abs(raw_all) < 1)),
                              "within2_raw": float(np.mean(np.abs(raw_all) < 2)),
                              "ks_gaia": float(kstest(gaia, norm.cdf).pvalue), "gaia_sd": float(np.std(gaia, ddof=1)), "ks_p": float(kstest(pull, norm.cdf).pvalue),
                              "pull_mean": float(np.mean(pull)), "pull_sd": float(np.std(pull, ddof=1)),
                              "u": norm.cdf(pull).tolist(), "x_test": x[~train].tolist(), "y_test": y[~train].tolist()}
    toff = np.array([np.log10(r["nu_true"] / r["numax_yu"]) for r in rows])
    tdnu = np.array([np.log10(r["dnu_true"] / r["dnu_yu"]) for r in rows if r["dnu_yu"] > 0])
    res["truth_offset_nu"] = float(np.median(toff))
    res["truth_abs_offset_nu"] = float(np.median(np.abs(toff)))
    res["truth_offset_dnu"] = float(np.median(tdnu))
    res["truth_abs_offset_dnu"] = float(np.median(np.abs(tdnu)))
    nom = [r["fits"][key] for r in rows if key in r["fits"]]
    res["template_vs_truth_nu"] = float(np.median([abs(np.log10(f["nu_c"] / r["nu_true"])) for r in rows
                                                   for f in [r["fits"].get(key)] if f and f["sigma_nu"] < MEASURED]))
    res["nominal_fitted"] = len(nom)
    res["template_vs_truth_dnu"] = float(np.median([abs(np.log10(f["dnu"] / r["dnu_true"])) for r in rows
                                                    for f in [r["fits"].get(key)] if f and f["sigma_c"] < MEASURED]))
    res["truth"] = truth
    ratio = np.array([f["dnu"] / r["dnu_true"] for key_ in RESTART_SETTINGS for r in rows
                      for f in [r["fits"].get(key_)] if f and np.isfinite(f["sigma_c"]) and f["sigma_c"] < MEASURED
                      and r["dnu_yu"] > 0 and abs(np.log10(f["dnu"] / r["dnu_true"])) > 3 * f["sigma_c"]])
    res["miss_ratio"] = {"low": float(ratio.min()), "high": float(ratio.max()), "above": float(np.mean(ratio > 1)),
                         "near_two": float(np.mean((np.abs(ratio / 2 - 1) < 0.1) | (np.abs(ratio * 2 - 1) < 0.1)))}
    rfile = support.DATA / f"template_calibration_restart_{truth}.json"
    if rfile.exists():
        rr = [v["verdict"] for lst in json.loads(rfile.read_text()).values() for v in lst]
        res["restart"] = {k: rr.count(k) for k in ("local", "tie", "alias", "failed")} | {"n": len(rr)}
        dkl = np.array([v["kl_restart"] - v["kl_old"] for lst in json.loads(rfile.read_text()).values() for v in lst
                        if v["verdict"] in ("alias", "tie")])   # the expected ln L ratio, alias over truth's spacing
        res["restart_dkl"] = {"median": float(np.median(dkl)), "p90": float(np.percentile(dkl, 90)),
                              "max": float(dkl.max()), "n": int(dkl.size)}
    (support.DATA / f"template_calibration_fit{'' if truth == 'N' else '_' + truth}.json").write_text(json.dumps(res, indent=1))
    return res


def figures(res: dict | None = None, truth: str = "N"):
    """bj01: the calibration at the nominal setting, ν_max against ν_c* and Δν against Δν*, the measured stars with Yu's
    errors, the fitted line and its scatter band; bj02: the held-out pulls' PP plots (calibrated, and uncalibrated:
    ν_c* taken as ν_max) with the 95 % band; bj03: the offset a and the slope b against the epoch error, one line per sky
    position, beside the median Fisher error."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    from misspecification_figures import style
    res = res or json.loads((support.DATA / "template_calibration_fit.json").read_text())
    rows = json.loads(out_file(truth).read_text())
    tag = "" if truth == "N" else "_" + truth
    key = f"{NOMINAL[0]}/{NOMINAL[1]:g}"
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    with style(), plt.rc_context({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
                                  "legend.fontsize": 12, "axes.titlesize": 14}):
        fig, ax = plt.subplots(1, 2, figsize=(12, 5.4))
        for a, q, lab in ((ax[0], "nu", r"\nu"), (ax[1], "dnu", r"\Delta\nu")):
            x, y, e, _, _ = _arrays(rows, key, q)
            fit = res["settings"][key][q]
            a.errorbar(10 ** x, 10 ** y, yerr=e * np.log(10) * 10 ** y, fmt="o", ms=4, color="k", elinewidth=1,
                       alpha=0.7)
            g = np.linspace(x.min(), x.max(), 50)
            line = g + fit["a"] + fit["b"] * (g - X0)
            a.plot(10 ** g, 10 ** line, color="tab:red", lw=2, label="calibration")
            a.fill_between(10 ** g, 10 ** (line - fit["s"]), 10 ** (line + fit["s"]), color="tab:red", alpha=0.2, lw=0)
            a.plot(10 ** g, 10 ** g, color="0.5", ls=":", label="one to one")
            a.set(xscale="log", yscale="log")
            a.set_xlabel(rf"template's ${lab}$ at Gaia [µHz]" if q == "dnu" else r"template's $\nu_c$ at Gaia [µHz]")
            a.set_ylabel(r"Yu et al.'s $\nu_{\max}$ [µHz]" if q == "nu" else r"Yu et al.'s $\Delta\nu$ [µHz]")
            a.set_title(f"({'a' if q == 'nu' else 'b'}) {fit['n']} stars, scatter {fit['s']:.3f} dex")
            for axis in (a.xaxis, a.yaxis):
                axis.set_major_formatter(plain)
                axis.set_minor_formatter(NullFormatter())
            a.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bj01_template_calibration{tag}.pdf", bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(1, 2, figsize=(11, 5))
        for a, q, lab in ((ax[0], "nu", r"$\nu_{\max}$"), (ax[1], "dnu", r"$\Delta\nu$")):
            h = res["held_out"][q]
            from scipy.stats import norm
            n = h["n_test_all"]
            grid = np.arange(1, n + 1) / (n + 1)
            band = 1.36 / np.sqrt(n)
            a.fill_between([0, 1], [-band, 1 - band], [band, 1 + band], color="0.85", lw=0, label=r"95\,\% band")
            a.plot(np.sort(norm.cdf(h["pulls_gaia_all"])), grid, color="tab:red", lw=2, label="calibrated")
            a.plot(np.sort(norm.cdf(h["pulls_raw_all"])), grid, color="k", lw=1.5, ls="--", label=r"uncalibrated")
            a.plot([0, 1], [0, 1], color="0.5", ls=":")
            a.set(xlim=(0, 1), ylim=(0, 1), xlabel="predicted quantile", ylabel="empirical quantile",
                  title=f"{lab}: {n} held-out stars")
            a.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bj02_calibration_pp{tag}.pdf", bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        colours = {"b70": "k", "ecl0": "tab:orange", "b45": "tab:blue"}
        names = {"b70": r"$70^\circ$ (63 epochs)", "ecl0": "ecliptic (50)", "b45": r"$45^\circ$ (183)"}
        for f in FIELDS:
            pts = [(sig, res["settings"][f"{f}/{sig:g}"]) for sig in SIGMAS]
            nu = [(sig, v["nu"]) for sig, v in pts if "nu" in v]
            ax[0].errorbar(np.array([p_[0] for p_ in nu]) * 1e3, [p_[1]["a"] for p_ in nu],
                           yerr=[p_[1]["e_a"] for p_ in nu], fmt="o-", color=colours[f], label=names[f], capsize=3)
            dn = [(sig, v["dnu"]) for sig, v in pts if "miss" in v.get("dnu", {})]
            ax[1].plot(np.array([p_[0] for p_ in dn]) * 1e3, [100 * p_[1]["miss"] for p_ in dn], "o-",
                       color=colours[f], label=names[f])
        ax[0].axhline(0, color="0.5", ls=":")
        ax[0].set(ylabel="offset $a$ [dex]", title=r"$\nu_{\max}$: offset at 0.5 µHz")
        ax[1].set(ylabel=r"share on another spacing [\%]", ylim=(0, 100),
                  title=r"$\Delta\nu$: template off the truth's spacing")
        for a in ax:
            a.set(xscale="log", xlabel=r"epoch error [$10^{-3}$]")
            a.xaxis.set_major_formatter(plain)
            a.xaxis.set_minor_formatter(NullFormatter())
            a.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / f"bj03_calibration_vs_sampling{tag}.pdf", bbox_inches="tight")
        plt.close(fig)


def numbers(res: dict | None = None, prefix: str = "tcal") -> dict:
    res = res or json.loads((support.DATA / "template_calibration_fit.json").read_text())
    key = f"{NOMINAL[0]}/{NOMINAL[1]:g}"
    out = {"tcalTemplateTruthDnu": f"{res['template_vs_truth_dnu']:.3f}", "tcalStars": str(res["stars"]), "tcalTruthNu": f"{res['truth_offset_nu']:+.3f}",
           "tcalTruthAbsNu": f"{res['truth_abs_offset_nu']:.3f}", "tcalTruthDnu": f"{res['truth_offset_dnu']:+.3f}",
           "tcalTruthAbsDnu": f"{res['truth_abs_offset_dnu']:.3f}", "tcalTemplateTruth": f"{res['template_vs_truth_nu']:.4f}"}
    for q, t in (("nu", "Nu"), ("dnu", "Dnu")):
        fit = res["settings"][key][q]
        out.update({f"tcal{t}N": str(fit["n"]), f"tcal{t}A": f"{fit['a']:+.3f}", f"tcal{t}EA": f"{fit['e_a']:.3f}",
                    f"tcal{t}B": f"{fit['b']:+.3f}", f"tcal{t}EB": f"{fit['e_b']:.3f}", f"tcal{t}S": f"{fit['s']:.3f}",
                    f"tcal{t}ES": f"{fit['e_s']:.3f}", f"tcal{t}Fisher": f"{fit['fisher_median']:.3f}",
                    f"tcal{t}Offset": f"{fit['offset_median']:+.3f}"})
        h = res["held_out"][q]
        out.update({f"tcal{t}Within": f"{100 * h['within1']:.0f}", f"tcal{t}WithinTwo": f"{100 * h['within2']:.0f}",
                    f"tcal{t}WithinRaw": f"{100 * h['within1_raw']:.0f}",
                    f"tcal{t}WithinTwoRaw": f"{100 * h['within2_raw']:.0f}",
                    f"tcal{t}Test": str(h["n_test"]), f"tcal{t}TestAll": str(h["n_test_all"]),
                    f"tcal{t}Ks": f"{h['ks_p']:.3f}", f"tcal{t}KsGaia": f"{h['ks_gaia']:.2f}",
                    f"tcal{t}GaiaSd": f"{h['gaia_sd']:.2f}", f"tcal{t}Core": f"{100 * fit['core']:.0f}",
                    f"tcal{t}Outlier": f"{100 * fit['outlier']:.0f}",
                    f"tcal{t}PullMean": f"{h['pull_mean']:+.2f}", f"tcal{t}PullSd": f"{h['pull_sd']:.2f}"})
        a_all = [res["settings"][f"{f}/{s:g}"][q]["a"] for f in FIELDS for s in SIGMAS if q in res["settings"][f"{f}/{s:g}"]]
        out[f"tcal{t}ALow"], out[f"tcal{t}AHigh"] = f"{min(a_all):+.3f}", f"{max(a_all):+.3f}"
        a_t1 = [res["settings"][f"{f}/{s:g}"][q]["a"] for f in FIELDS for s in SIGMAS[1:]
                if q in res["settings"][f"{f}/{s:g}"]]
        s_t1 = [res["settings"][f"{f}/{s:g}"][q]["s"] for f in FIELDS for s in SIGMAS[1:]
                if q in res["settings"][f"{f}/{s:g}"]]
        out[f"tcal{t}AToneLow"], out[f"tcal{t}AToneHigh"] = f"{min(a_t1):+.3f}", f"{max(a_t1):+.3f}"
        out[f"tcal{t}SToneLow"], out[f"tcal{t}SToneHigh"] = f"{min(s_t1):.3f}", f"{max(s_t1):.3f}"
        bright = res["settings"]["b45/0.001"].get(q, {})
        out[f"tcal{t}ABright"] = f"{bright.get('a', np.nan):+.3f}"
        out[f"tcal{t}SBright"] = f"{bright.get('s', np.nan):.3f}"
        n_all = [res["settings"][f"{f}/{s:g}"][q]["n"] for f in FIELDS for s in SIGMAS if q in res["settings"][f"{f}/{s:g}"]]
        out[f"tcal{t}NLow"], out[f"tcal{t}NHigh"] = str(min(n_all)), str(max(n_all))
    for f, name in (("b70", "Nominal"), ("ecl0", "Ecliptic"), ("b45", "FortyFive")):
        d = res["settings"][f"{f}/{NOMINAL[1]:g}"].get("dnu", {})
        if "miss" in d:
            out[f"tcalDnuMiss{name}"] = f"{100 * d['miss']:.0f}"
            out[f"tcalDnuMissNumax{name}"] = f"{d['miss_numax']:.1f}"
            out[f"tcalDnuHitNumax{name}"] = f"{d['hit_numax']:.1f}"
    if "miss_ratio" in res:
        m = res["miss_ratio"]
        out.update({"tcalMissRatioLow": f"{m['low']:.2f}", "tcalMissRatioHigh": f"{m['high']:.1f}",
                    "tcalMissAbove": f"{100 * m['above']:.0f}", "tcalMissNearTwo": f"{100 * m['near_two']:.0f}"})
    if "restart" in res:
        out.update({f"tcalRestart{k.capitalize()}": str(v) for k, v in res["restart"].items()})
        d = res["restart_dkl"]
        out.update({"tcalDklMedian": f"{d['median']:.2f}", "tcalDklNinety": f"{d['p90']:.2f}",
                    "tcalDklMax": f"{d['max']:.1f}", "tcalDklN": str(d["n"])})
    if prefix != "tcal":
        out = {prefix + k[4:]: v for k, v in out.items()}
    return out


if __name__ == "__main__":
    truth_ = sys.argv[sys.argv.index("--truth") + 1] if "--truth" in sys.argv[1:] else "N"
    if "--fit-pinned" in sys.argv[1:]:
        fit_pinned()
    if "--run" in sys.argv[1:]:
        run(truth_)
    if "--fixed-shape" in sys.argv[1:]:
        fixed_shape("Npin" if "--truth" not in sys.argv[1:] else truth_)
    if "--fixed-shape-figures" in sys.argv[1:]:
        fixed_shape_figures("Npin" if "--truth" not in sys.argv[1:] else truth_)
    if "--restart" in sys.argv[1:]:
        restart(truth_)
    if "--analyse" in sys.argv[1:]:
        r_ = analyse(truth_)
        figures(r_, truth_)
        prefix_ = "tcal" if truth_ == "N" else "tcap"
        support.replace_numbers(prefix_, numbers(r_, prefix_))
        print(json.dumps({k: v for k, v in r_.items() if k != "held_out"}, indent=1)[:4000])
        print({q: {k: v for k, v in h.items() if k in ("n_test", "n_test_all", "ks_p", "pull_mean", "pull_sd")}
               for q, h in r_["held_out"].items()})
