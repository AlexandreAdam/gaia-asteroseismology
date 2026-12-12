"""The noise model's v3 parts (a weeks term, a drift, the G ≈ 11 term) from evolved quiet stars and from faint giants
(study 124's refit v3; model in ``star_inference.noise_parts``; design ``giants_noise_v2.md``, "The refit v3").

* ``noise-v3-quiet --epochs E --flags F --sources S --instrument I --g-edges G [--bins B] [--inject]``: index i takes G
  bin i of ``g_edges`` (or the i-th of the comma-separated bins B; with ``inject``, bin i // ``replicas`` and replica
  i % ``replicas``), the quiet stars of E (``quiet-epochs``' file) that are **evolved**: their absolute magnitude
  M_G = G + 5 log₁₀(ϖ / 100 mas) at least ``evolved_margin`` above a rough main sequence,

      M_G < M_MS(c) − m,   M_MS(c) = 4.67 + 4.1 (c − 0.82),   ϖ/σ_ϖ > 5,

  (ϖ from S, the quiet sources' file; dwarfs carry activity of their own, DR4 book "Where the slow term comes from"),
  within ``min_colour`` ≤ BP − RP < ``max_colour``, the held-out sky and the stars ``quality_flags.binary_or_blend``
  flags in F left out, the common windows' epochs dropped and the drift of instrument I removed. The stars split in two
  halves by a hash of the source_id; on half 0 the parts are fitted (``noise_parts.fit_v3``, at most ``max_stars``
  stars and ``per_bin`` pairs per lag bin per star): ``v3`` (κ_r = 0), ``v3r`` (κ_r, ℓ_r free) and v1's one slow term
  (``slow1``, the comparison); on half 1 the held-out z by lag (``z_by_lag_v3``), and by σ quartile at short and long
  lags. The main model (``v3r`` inside ``r_range``, the G ≈ 11 feature, ``v3`` outside) is bootstrapped over stars
  (``n_boot`` draws; ``bin_<i>.json`` rewritten after each). With ``inject`` the stars' epochs are replaced by
  ``noise_parts.simulate_v3`` draws under ``INJECT_TRUTH`` (κ_r only inside ``r_range``) at their own times and
  errors, and the fit's recovery is written (``inject_<i>.json``). Each epoch's field of view is DR4's where E carries
  ``fov`` (``quiet-epochs`` from 2026-12-09 on; ``noise_parts.epoch_fields``), else the 106.5 min partners' guess; both
  outputs report under ``fields`` the share of epochs with a known field, the share of pairs at p_× = ½, and the
  year-by-year field offsets of the stars read (``noise_parts.field_offset_years``: a fixed offset gives a flat
  covariance across years, one that wanders a falling one). With ``drop_large`` each star's large-error transits
  (σ over ``noise_parts.LARGE`` times its median, those whose CCDs disagree) are dropped before the pairs: the test of
  whether they alone make the G ≈ 11 feature (2026-12-09; at G 10.8–12 they are 14–22 % of the epochs and ~1 % of the
  inverse-variance weight). With ``t_range`` ("lo,hi", TCB days since 2010.0) only the epochs of that period of the
  mission are used, and with ``settle`` the ``settle`` days after each decontamination (``DECONTAMINATION_DAYS``) are
  dropped (``period_mask``); ``min_epochs`` is then lowered for the short periods (2026-12-09: the noise is several
  times larger before the decontamination of 2016-08-22, DR4 book note ``instrument_events``). ``noise-v3-quiet-excess``
  takes the same two options. With ``model`` v4 (2026-12-09; DR4 book, "The drift lives in the early epochs") the
  fits are ``noise_parts.fit_v4`` (the drift replaced by a long-memory term, and the early epochs' white levels E₁,
  E₂ unless ``no_early``, for epochs after 2015-06 only) beside v3 on the same pairs, the held-out check also by
  period (``noise_parts.z_by_period``), and injections drawn under ``INJECT_TRUTH_V4``. With ``model`` v5 (2026-12-09;
  v4 failed its checks: after 2015-06 the slow term is the drift, and the early excess is not white) the fits are
  ``noise_parts.fit_v5`` (v3's drift kept, the early epochs given a correlated term of their own) beside v3, the
  held-out check by period as for v4, and injections under ``INJECT_TRUTH_V5``.
* ``noise-v3-quiet-excess --epochs E --flags F --sources S --instrument I --g-edges G``: index i takes G bin i, the
  same evolved quiet stars as ``noise-v3-quiet`` (``quiet_rows``; both halves, in the three colour cells
  ``EXCESS_COLOURS``) through the giants' excess estimator unchanged (``observations.slow_excess.pair_sums``: each
  star's epochs of σ over 1.5 times its median left out, the clip, the weights, s² from the median absolute
  deviation), once on the epochs as they are, as for the giants, and once with instrument I's drift removed, as
  for the likelihood. Writes ``excess_<i>.json`` (⟨e⟩ by lag, its jackknife error and the pair counts, per colour and
  over all). The drift's test (2026-12-09): the quiet stars' pair likelihood gives a drift 2–3 times the giants'
  excess curves; the same estimator on the same quiet stars tells the estimators' part (it gives the giants' value)
  from the stars' (it gives the likelihood's).
* ``noise-v5-calibrate --epochs E --flags F --sources S --instrument I --g-edges G --theta-run R``: index i takes
  G bin i's held-out half (the same stars as ``noise-v3-quiet``'s check), each star judged by its own Gaussian
  likelihood under the bin's fitted v5 (``R/bin_<i>.json``'s main parts; ``star_inference.instrument_kernel``,
  ``star_calibration``): at λ = 1 and over the per-star scale's prior from the fit's ν, with q = yᵀS⁻¹y/(n − 1), λ̂
  and its pairs' z by lag (PLAN T1.31 (0) (ii), 2026-12-09: can the pair fit's terms be the per-star likelihood's
  covariance?). Writes ``calibrate_<i>.json`` (``instrument_kernel.calibration_summary`` and, per star, ``star_n``, ``star_q``,
  ``star_lam_hat``, ``star_ll_one``, ``star_ll_mixture``).
* ``noise-v5-star-fit --epochs E --flags F --sources S --instrument I --g-edges G --theta-run R [--inject]``: index i
  takes G bin i's evolved quiet stars (``_quiet_stars``: the same stars and halves as ``noise-v5-calibrate``), and
  fits v5's terms by each star's own likelihood on half 0 (``star_inference.noise_star_fit.fit``: a multivariate
  Student-t per star, its mean integrated out, the stars' spread of noise levels ν and an outlier class w, c_o; started
  at R's pair fit; sandwich errors), then judges half 1 (``noise_star_fit.evaluate``: the stars' probability integral
  transforms, held-out log L beside R's θ in the same form, var z by lag over the core stars) (2026-12-09; PLAN T1.31
  (0) (iii), T1.34 (1): ``dr4-noise-v5-calibrate-v0`` found the typical star quieter than the pairs' variance, the
  stars' spread narrower than the pairs' ν, and ~1 % not quiet). With ``inject`` both halves are redrawn under R's θ
  and ``INJECT_SCALE`` at their own times. Writes ``star_fit_<b>.json`` (b the G bin, i itself unless ``--bins`` picks some; with each held-out star's ``source_id``,
  ``star_lp``, ``star_r``, ``star_m``, ``star_n``, ``star_lam_post``, ``star_pit``) or ``star_inject_<i>.json``.
  ``--white-spread`` (v1, 2026-12-09; ``dr4-noise-v5-star-v0`` found the stars differ in white noise) gives each star
  its own white level ω_k (ln ω_k normal, spread τ_W, ``INJECT_SCALE``'s τ_W in injections) and writes each star's
  posterior ω̄_k (``star_omega``, ``fit_star_omega``); ``--start-run R0`` starts at R0's fit of the bin (and its
  injections' truth) and judges the held-out half under it too (``held_out_start``). v2 (2026-12-10; PLAN T1.35 (2)
  (g)): ``--labels L [--max-teff T]`` keeps the stars below the hot-star cut (the labels file's T_eff < T, 6 200 K;
  the giants are all below 5 500 K), ``--window-column`` integrates each star's fainter-AF-window offset flat (needs
  an epochs file with ``window``, ``dr4-quiet-window-v1``'s; ``noise_star_fit`` v2). v3 (2026-12-11; PLAN T1.35):
  ``--saturation-column`` integrates each star's saturation shape f(r) flat (``noise_star_fit`` v3), ``--max-ratio X``
  drops the epochs of error ratio r > X, ``--periods-run P`` leaves out the stars ``P/periods_<i>.npz`` found periodic
  (and, with ``inject``, the redrawn stars above that file's threshold: the cut's own bias is in the injections).
  v4 (2026-12-11; PLAN T1.35, "v4 of the per-star fit"): ``--sat-kernel`` adds the day-scale saturation term
  K_sat(i, j) = κ_s² f_i f_j e^{−|t_i − t_j|/ℓ_s} (``noise_star_fit`` v4); ``--r0 R`` sets the saturation onset r₀
  of f = max(0, 1 − (r₀/r)²) (a comma list r₀⁽¹⁾, …: index i takes bin i // K and r₀⁽ⁱ ᵐᵒᵈ ᴷ⁾, the file
  ``star_fit_<b>_r0<100 r₀>.json``); ``--colour-thirds``: index i takes bin i // 3 and its stars' BP − RP third
  i mod 3 (the bin's terciles over both halves), κ_W and ℓ_W refitted and the rest (θ, ν, w, c_o) held at the start
  run's fit of the bin (``star_fit_<b>_colour<k>.json``); ``--margin-band LO,HI`` takes the stars between LO and HI
  mag above the rough main sequence, MS − HI ≤ M_G < MS − LO (``evolved_band``), instead of those above
  ``evolved_margin``, fits them in full and then refits κ_W, ℓ_W in their three colour thirds, the rest held at
  that fit (``colour_third_fits`` in the file). ``--start-run`` and ``--periods-run`` take comma lists of runs: a later
  run's file of the bin replaces an earlier one's (v3 with bins 6 and 9 from its rerun). ``--shared-colour T``
  subtracts study 133's term shared by all stars, s = δ (c − c̄) per field and day (``star_inference.shared_colour``),
  from every epoch before the fit.
* ``noise-v5-periods`` (the same star options as ``noise-v5-star-fit``, and ``--theta-run R`` a per-star fit run):
  index i takes G bin i's stars, both halves (``max_stars`` a half), and tests each for a sinusoid against the noise
  model of R's fit of the bin (``star_inference.periodic_stars``: the largest F over 0.01–2 d⁻¹ under the star's own
  covariance, the threshold the 99th percentile of the same stars redrawn from the model). Writes
  ``periods_<i>.npz``: ``source_id``, ``f_star``, ``period``, ``periodic``, ``f_cut``, the draws' ``f_null`` and the
  θ used (``theta_json``).
* ``noise-v3-giant-pairs --batches B --n-batches K --per-task P --sources F --instrument I``: index i takes the raw
  batches ``B/batch_<k>.npz`` for k = iP … min((i + 1)P, K) − 1, keeps the stars of F (the pre-cut file: ``source_id``,
  ``phot_g_mean_mag``, ``bp_rp``, ``lum_flame``, ``ra``, ``dec``) below ``max_lum`` L☉ (FLAME), each in its cell of
  ``GIANT_CELLS`` (G × BP − RP × |b|; a star may sit in a G cell and a colour cell both), their transits with a finite
  positive flux and error outside the common windows, at least ``min_transits``; per star y = F/median(F) − 1, minus
  instrument I's drift, σ = σ_F/median(F), and its pairs at lags ≥ ``min_lag`` (``star_pairs_v3``: a giant's own
  signal has decorrelated by 3 d and adds a constant that j takes), at most ``per_cell`` stars per cell and half.
  Writes ``pairs_<i>.npz`` (float32 columns, with each pair's cell, half and star) and ``summary_<i>.json`` last.
* ``noise-v3-giants --from-stage S --from-count N``: index i takes cell i of ``GIANT_CELLS`` from the N pair files,
  and fits, checks and bootstraps it as ``noise-v3-quiet`` does a bin (no v1 comparison). Writes ``cell_<i>.json``.

Symbols: ``noise_parts``'s and ``noise_star_fit``'s (κ_s, ℓ_s, r₀, f); m, ``evolved_margin`` [mag]; (LO, HI),
``margin_band`` [mag]; M_MS, the rough main sequence's absolute magnitude at colour c = BP − RP; b, the galactic
latitude [deg].

Reference: the DR4 book (notes/dr4_book), "The slow term in the giants"; design giants_noise_v2.md, "The refit v3".
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..observations.common_dimming import CURRENT_WINDOWS
from ..validation.held_out_sky import HELD_OUT
from .registry import task

MAX_COLOUR = 1.8
MIN_COLOUR = -10.0
EVOLVED_MARGIN = 1.0                 # [mag] above the rough main sequence
MIN_PARALLAX_SNR = 5.0
HOT_CUT_TEFF = 6200.0                # [K]: the calibration stars' cut, the spectra's T_eff below it (``cool_stars``)
R_RANGE = "10.8,11.6"                # G: the G ≈ 11 feature, where κ_r is the main model's
DECONTAMINATIONS = ("2014-09-23", "2015-06-03", "2016-08-22")   # DR4 documentation, Table 1.13
DECONTAMINATION_DAYS = (1726.0, 1979.0, 2425.0)   # the same as TCB days since 2010.0 (``conventions``), to the day
SIGMA_EDGES_Q = (0.25, 0.5, 0.75)    # the held-out check's σ quartiles
INJECT_TRUTH = {"s": 1.1, "j": 3e-4, "kappa_w": 4e-4, "ell_w": 25.0, "drift": 1e-10, "tau_o": 2e-4, "nu": 1e9,
                "white_big": 1e-3, "kappa_r": 1e-3, "ell_r": 3.0}     # relative flux; D: 0.2 ppt² per 1000 d
INJECT_TRUTH_V4 = {"s": 1.1, "j": 3e-4, "kappa_w": 4e-4, "ell_w": 25.0, "kappa_l": 8e-4, "ell_l": 600.0, "tau_o": 2e-4,
                   "nu": 1e9, "white_big": 1e-3, "early_1": 2e-3, "early_2": 1e-3, "kappa_r": 1e-3, "ell_r": 3.0}
INJECT_TRUTH_V5 = {"s": 1.1, "j": 3e-4, "kappa_w": 4e-4, "ell_w": 25.0, "drift": 2e-10, "tau_o": 2e-4, "nu": 1e9,
                   "white_big": 1e-3, "kappa_e1": 2e-3, "kappa_e2": 1e-3, "ell_e": 60.0, "kappa_r": 1e-3, "ell_r": 3.0}
GIANT_CELLS = (                      # (G lo, hi, BP − RP lo, hi, |b| lo, hi)
    (9.0, 10.8, 1.0, 1.6, 0, 90), (10.8, 11.0, 1.0, 1.6, 0, 90), (11.0, 11.25, 1.0, 1.6, 0, 90),
    (11.25, 11.6, 1.0, 1.6, 0, 90), (11.6, 12.0, 1.0, 1.6, 0, 90), (12.0, 12.5, 1.0, 1.6, 0, 90),
    (12.5, 12.9, 1.0, 1.6, 0, 90), (12.9, 13.0, 1.0, 1.6, 0, 90),
    (11.6, 12.9, 1.0, 1.6, 0, 10), (11.6, 12.9, 1.0, 1.6, 10, 90),
    (11.6, 12.9, 1.6, 2.0, 0, 10), (11.6, 12.9, 1.6, 2.0, 10, 90),
    (11.6, 12.9, 2.0, 2.5, 0, 10), (11.6, 12.9, 2.0, 2.5, 10, 90),
    (11.6, 12.9, 2.5, 3.0, 0, 10), (11.6, 12.9, 2.5, 3.0, 10, 90),
)
COLUMNS = ("d", "v0", "lag", "p", "bi", "bj", "pi", "pj")   # pi, pj: v4 (2026-12-09)


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def _half(sid) -> np.ndarray:
    return ((np.asarray(sid, np.uint64) * np.uint64(2654435761) >> np.uint64(20)) & np.uint64(1)).astype(int)


def main_sequence(colour) -> np.ndarray:
    """The rough main sequence's M_G at BP − RP ``colour`` (module docstring)."""
    return 4.67 + 4.1 * (np.asarray(colour, float) - 0.82)


def evolved(G, colour, parallax, parallax_error, margin: float = EVOLVED_MARGIN) -> np.ndarray:
    """The stars at least ``margin`` above the rough main sequence with ϖ/σ_ϖ > ``MIN_PARALLAX_SNR``."""
    plx = np.asarray(parallax, float)
    mg = np.asarray(G, float) + 5 * np.log10(np.clip(plx, 1e-3, None) / 100)
    with np.errstate(invalid="ignore", divide="ignore"):
        sure = plx / np.asarray(parallax_error, float) > MIN_PARALLAX_SNR
    return sure & (mg < main_sequence(colour) - margin)


def evolved_band(G, colour, parallax, parallax_error, band: tuple[float, float]) -> np.ndarray:
    """The stars between ``band`` = (LO, HI) mag above the rough main sequence, MS − HI ≤ M_G < MS − LO, with
    ϖ/σ_ϖ > ``MIN_PARALLAX_SNR`` (v4's evolved margin)."""
    lo, hi = band
    return evolved(G, colour, parallax, parallax_error, lo) & ~evolved(G, colour, parallax, parallax_error, hi)


def _stack(rows: list[dict], star: list) -> dict:
    out = {k: np.concatenate([r[k] for r in rows]) if rows else np.zeros(0) for k in COLUMNS}
    out["star"] = np.concatenate([np.full(r["d"].size, s) for r, s in zip(rows, star, strict=True)]) if rows \
        else np.zeros(0, int)
    return out


def period_mask(t, t_range: str = "", settle: float = 0.0) -> np.ndarray:
    """The epochs at times ``t`` (TCB days since 2010.0) inside ``t_range`` ("lo,hi" in those days; empty: all) and
    not within ``settle`` days after a decontamination (``DECONTAMINATION_DAYS``)."""
    t = np.asarray(t, float)
    ok = np.ones(t.shape, bool)
    if t_range:
        lo, hi = _range(t_range)
        ok &= (t >= lo) & (t < hi)
    for d in DECONTAMINATION_DAYS if settle > 0 else ():
        ok &= ~((t >= d) & (t < d + settle))
    return ok


def quiet_rows(f, flags, sources, lo, hi, max_colour=MAX_COLOUR, min_colour=MIN_COLOUR, margin=EVOLVED_MARGIN,
               hold_out_sky=HELD_OUT, band: tuple[float, float] | None = None) -> np.ndarray:
    """The rows of an open ``quiet-epochs`` file ``f`` that a G bin [lo, hi) uses (module docstring): evolved (ϖ from
    the quiet sources' file; with ``band``, in that band above the main sequence instead), within the colour range,
    outside the held-out sky, matched and not flagged in F."""
    from ..stars.quality_flags import binary_or_blend
    from ..validation.held_out_sky import leave_out
    with np.load(sources, allow_pickle=False) as q:
        qs = np.asarray(q["source_id"], np.int64)
        o = np.argsort(qs)
        qs, plx, plx_e = qs[o], np.asarray(q["parallax"], float)[o], np.asarray(q["parallax_error"], float)[o]
    sid, G, C = np.asarray(f["source_id"], np.int64), f["G"], f["bp_rp"]
    j = np.clip(np.searchsorted(qs, sid), 0, qs.size - 1)
    has = qs[j] == sid
    pj, pe = np.where(has, plx[j], np.nan), np.where(has, plx_e[j], np.nan)
    ev = has & (evolved_band(G, C, pj, pe, band) if band else evolved(G, C, pj, pe, margin))
    fl = binary_or_blend(sid, flags)
    ok = (~leave_out(sid, hold_out_sky) & fl["matched"] & ~fl["flagged"] & ev & (G >= lo) & (G < hi)
          & (C < max_colour) & (C >= min_colour))
    return np.flatnonzero(ok)


def quiet_tables(epochs, flags, sources, instrument, lo, hi, b, max_colour=MAX_COLOUR, min_colour=MIN_COLOUR,
                 margin=EVOLVED_MARGIN, hold_out_sky=HELD_OUT, max_stars=4000, per_bin=40, seed=0,
                 windows=CURRENT_WINDOWS, inject: dict | None = None, drop_large: bool = False, t_range: str = "",
                 settle: float = 0.0, min_epochs: int = 30):
    """G bin b's evolved quiet stars' pairs (module docstring), the two halves: {0: fitted, 1: held out}, each
    ``star_pairs_v3``'s columns and ``star``; deterministic in ``seed`` + b. With ``inject`` (a v3 θ) the epochs are
    drawn under it. Returns the bin's star count, the halves and the fields' record (module docstring)."""
    from ..observations.common_dimming import KEPT, in_common_windows
    from ..star_inference import noise_parts as npt
    from ..star_inference.instrument_fit import InstrumentFit
    with np.load(epochs, allow_pickle=False) as f:
        sid = np.asarray(f["source_id"], np.int64)
        rows = quiet_rows(f, flags, sources, lo, hi, max_colour, min_colour, margin, hold_out_sky)
        y, s, m, t = (f[k][rows] for k in ("y", "sigma", "mask", "t"))
        fov = f["fov"][rows] if "fov" in f.files else None       # DR4's fields (quiet epochs from 2026-12-09 on)
    sid = sid[rows]
    drift = InstrumentFit.from_npz(instrument).drift_curve()
    rng = np.random.default_rng(seed + b)
    halves = {0: [], 1: []}
    for k, h in enumerate(_half(sid)):
        if len(halves[h]) < max_stars:
            halves[h].append(k)
    tables, fields_known, epochs_used, offset_stars = {}, [], [], []
    for h, ks in halves.items():
        rows_h, stars = [], []
        for n_star, k in enumerate(ks):
            mk = m[k] if windows in ("", KEPT) else m[k] & ~in_common_windows(t[k], windows)
            if t_range or settle > 0:                     # one period of the mission (``t_range``, ``settle``)
                mk = mk & period_mask(t[k], t_range, settle)
            if drop_large and mk.any():                   # the large-error transits out (``drop_large``)
                mk = mk & ~(s[k] > npt.LARGE * np.median(s[k][mk]))
            if mk.sum() < min_epochs:
                continue
            tt, ss = t[k][mk], s[k][mk]
            ff = None if fov is None else fov[k][mk]
            if inject is not None:
                o = np.argsort(tt)
                tt, ss, ff = tt[o], ss[o], None if ff is None else ff[o]
                yy = npt.simulate_v3(tt, ss, inject, rng, fov=ff)
            else:
                yy = y[k][mk] - (drift(tt, np.zeros(tt.size, int)) if drift is not None else 0.0)
            rows_h.append(npt.star_pairs_v3(tt, yy, ss, rng, per_bin=per_bin, fov=ff))
            fields_known.append(0 if ff is None else int(np.isin(ff, (1, 2)).sum()))
            epochs_used.append(int(tt.size))
            if ff is not None:
                offset_stars.append((tt, yy, ss, ff))
            stars.append(n_star)
        tables[h] = _stack(rows_h, stars)
    P = [tables[h] for h in (0, 1) if tables[h]["d"].size]
    p = np.concatenate([T["p"] for T in P]) if P else np.array([])
    fields = {"epochs_with_field": int(sum(fields_known)), "epochs": int(sum(epochs_used)),
              "share_with_field": float(sum(fields_known) / max(sum(epochs_used), 1)),
              "share_pairs_at_half": float(np.mean(p == 0.5)) if p.size else None,
              "offset_years": npt.field_offset_years(offset_stars)}
    return int(rows.size), tables, fields


def fit_and_check(tables: dict, with_r: bool, v1: bool, model: str = "v3", early: bool = True) -> dict:
    """The fits on half 0 and the held-out check on half 1 (by lag; by σ quartile at short and long lags). ``v3``:
    ``v3``, ``v3r`` and v1's ``slow1`` if ``v1``, the main model ``v3r`` if ``with_r`` else ``v3``. ``v4``: ``v4`` (E
    fitted if ``early``), ``v4r`` if ``with_r``, and ``v3`` beside them on the same pairs, the main model ``v4r`` or
    ``v4``; the held-out check also by period (``by_period``: pairs with an early epoch and pairs without). ``v5``: as
    ``v4`` with ``fit_v5``."""
    from ..star_inference import noise_parts as npt
    P = tables[0]
    if model == "v4":
        parts = {"v4": npt.fit_v4(P, early=early), "v3": npt.fit_v3(P)}
        if with_r:
            parts["v4r"] = npt.fit_v4(P, with_r=True, early=early)
        main = "v4r" if with_r else "v4"
    elif model == "v5":
        parts = {"v5": npt.fit_v5(P), "v3": npt.fit_v3(P)}
        if with_r:
            parts["v5r"] = npt.fit_v5(P, with_r=True)
        main = "v5r" if with_r else "v5"
    else:
        parts = {"v3": npt.fit_v3(P), "v3r": npt.fit_v3(P, with_r=True)}
        if v1:
            parts["slow1"] = npt.fit_parts(P["d"], P["v0"], P["lag"], P["p"])
        main = "v3r" if with_r else "v3"
    H = tables[1]
    q = np.quantile(H["v0"], SIGMA_EDGES_Q) if H["v0"].size else np.zeros(3)
    models = {main: parts[main], **{k: v for k, v in parts.items() if k != main}}
    check = npt.z_by_lag_v3(H, models, {"sigma_quartile": np.searchsorted(q, H["v0"])}) if H["d"].size else {}
    out = {"main": main, "parts": parts, "heldout": check, "sigma_quartile_edges": np.sqrt(q / 2).tolist()}
    if model in ("v4", "v5") and H["d"].size:
        out["by_period"] = npt.z_by_period(H, models)
    return out


def _bootstrap(path: Path, out: dict, P: dict, n_boot: int, seed: int, t0: float):
    from ..star_inference import noise_parts as npt
    rng = np.random.default_rng(seed)
    theta = out["parts"][out["main"]]
    draws = []
    for _ in range(n_boot):
        draws.append(npt.bootstrap_v3(P, P["star"], theta, rng))
        out.update(errors=npt.spread_v3(draws), boot_draws=len(draws))
        out["seconds"]["total"] = round(time.time() - t0, 1)
        path.write_text(json.dumps(out, indent=1))


def _range(text: str) -> tuple[float, float]:
    a, b = (float(x) for x in text.split(","))
    return a, b


@task("noise-v3-quiet")
def noise_v3_quiet(ctx, epochs: str = "", flags: str = "", sources: str = "", instrument: str = "",
                   g_edges: str = "", bins: str = "", max_colour: float = MAX_COLOUR, min_colour: float = MIN_COLOUR,
                   evolved_margin: float = EVOLVED_MARGIN, hold_out_sky: str = HELD_OUT, max_stars: int = 4000,
                   per_bin: int = 40, n_boot: int = 8, seed: int = 0, windows: str = CURRENT_WINDOWS,
                   r_range: str = R_RANGE, inject: bool = False, replicas: int = 2, drop_large: bool = False,
                   t_range: str = "", settle: float = 0.0, min_epochs: int = 30, model: str = "v3",
                   no_early: bool = False):
    """One G bin's v3 (or ``model`` v4 or v5) parts from evolved quiet stars, their held-out check and bootstrap, or one
    injection (module docstring)."""
    from ..star_inference import noise_parts as npt
    if not (epochs and flags and sources and instrument and g_edges):
        raise ValueError("noise-v3-quiet needs --epochs, --flags, --sources, --instrument and --g-edges")
    edges = [float(x) for x in g_edges.split(",")]
    chosen = [int(b) for b in bins.split(",")] if bins else list(range(len(edges) - 1))
    pos, rep = (ctx.index // replicas, ctx.index % replicas) if inject else (ctx.index, 0)
    if pos >= len(chosen) or chosen[pos] >= len(edges) - 1:
        raise ValueError(f"index {ctx.index}: bins {chosen} of {len(edges) - 1}")
    b = chosen[pos]
    lo, hi = edges[b], edges[b + 1]
    rlo, rhi = _range(r_range)
    with_r = lo >= rlo - 1e-9 and hi <= rhi + 1e-9
    if model not in ("v3", "v4", "v5"):
        raise ValueError(f"model {model!r}: v3, v4 or v5")
    early = not no_early
    base = {"v4": INJECT_TRUTH_V4, "v5": INJECT_TRUTH_V5}.get(model, INJECT_TRUTH)
    truth = {**base, "kappa_r": base["kappa_r"] if with_r else 0.0} if inject else None
    if truth is not None and model == "v4" and not early:
        truth.update(early_1=0.0, early_2=0.0)
    t0 = time.time()
    n_in_bin, tables, fields = quiet_tables(_path(ctx, epochs), _path(ctx, flags), _path(ctx, sources),
                                    _path(ctx, instrument), lo, hi, b + 1000 * rep * inject, max_colour, min_colour,
                                    evolved_margin, hold_out_sky, max_stars, per_bin, seed, windows, truth,
                                    drop_large, t_range, settle, min_epochs)
    read_s = time.time() - t0
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    P = tables[0]
    if inject:
        fit = (npt.fit_v4(P, with_r=with_r, early=early) if model == "v4" else
               npt.fit_v5(P, with_r=with_r) if model == "v5" else npt.fit_v3(P, with_r=with_r))
        out = {"bin": b, "replica": rep, "g_range": [lo, hi], "t_range": t_range, "settle": settle, "truth": truth,
               "model": model, "early": early,
               "fit": fit, "fields": fields,
               "stars_fitted": int(np.unique(P["star"]).size), "pairs_fitted": int(P["d"].size), "errors": {},
               "boot_draws": 0, "seconds": {"read": round(read_s, 1), "total": round(time.time() - t0, 1)}}
        path = ctx.output_dir / f"inject_{ctx.index:04d}.json"
        path.write_text(json.dumps(out, indent=1))
        _bootstrap(path, {**out, "main": "fit", "parts": {"fit": fit}}, P, min(n_boot, 4), seed + 200 + ctx.index,
                   t0)
        return {"bin": b, "replica": rep}
    res = fit_and_check(tables, with_r, v1=True, model=model, early=early)
    out = {"bin": b, "g_range": [lo, hi], "min_colour": min_colour, "max_colour": max_colour,
           "evolved_margin": evolved_margin, "windows_dropped": windows, "drop_large": drop_large,
           "t_range": t_range, "settle": settle, "min_epochs": min_epochs, "model": model, "early": early,
           "stars_in_bin": n_in_bin, "fields": fields,
           "stars_fitted": int(np.unique(P["star"]).size), "pairs_fitted": int(P["d"].size),
           "stars_held_out": int(np.unique(tables[1]["star"]).size), "pairs_held_out": int(tables[1]["d"].size),
           **res, "errors": {}, "boot_draws": 0, "lag_edges": list(npt.LAG_EDGES),
           "seconds": {"read": round(read_s, 1), "fit": round(time.time() - t0 - read_s, 1),
                       "total": round(time.time() - t0, 1)}}
    path = ctx.output_dir / f"bin_{b:04d}.json"
    path.write_text(json.dumps(out, indent=1))
    _bootstrap(path, out, P, n_boot, seed + 100 + b, t0)
    return {"bin": b, "stars": out["stars_fitted"]}


EXCESS_COLOURS = (-10.0, 1.0, 1.3, 1.8)   # the quiet excess's colour cells: the colour check's three bins


@task("noise-v3-quiet-excess")
def noise_v3_quiet_excess(ctx, epochs: str = "", flags: str = "", sources: str = "", instrument: str = "",
                          g_edges: str = "", windows: str = CURRENT_WINDOWS, min_epochs: int = 30, t_range: str = "",
                          settle: float = 0.0):
    """One G bin's evolved quiet stars through the giants' excess estimator (module docstring)."""
    from ..observations import slow_excess as slow
    from ..observations.common_dimming import KEPT, in_common_windows
    from ..star_inference.instrument_fit import InstrumentFit
    from .slow_excess import subsets
    if not (epochs and flags and sources and instrument and g_edges):
        raise ValueError("noise-v3-quiet-excess needs --epochs, --flags, --sources, --instrument and --g-edges")
    edges = [float(x) for x in g_edges.split(",")]
    if ctx.index >= len(edges) - 1:
        raise ValueError(f"index {ctx.index}: {len(edges) - 1} bins")
    lo, hi = edges[ctx.index], edges[ctx.index + 1]
    t0 = time.time()
    with np.load(_path(ctx, epochs), allow_pickle=False) as f:
        rows = quiet_rows(f, _path(ctx, flags), _path(ctx, sources), lo, hi, max(EXCESS_COLOURS), min(EXCESS_COLOURS))
        sid = np.asarray(f["source_id"], np.int64)[rows]
        C = np.asarray(f["bp_rp"], float)[rows]
        y, s, m, t = (np.asarray(f[k][rows]) for k in ("y", "sigma", "mask", "t"))
    m = m.astype(bool) & np.isfinite(y) & np.isfinite(s) & (s > 0)
    if windows not in ("", KEPT):
        m &= ~in_common_windows(np.where(m, t, 0.0), windows)
    if t_range or settle > 0:
        m &= period_mask(t, t_range, settle)
    cell = np.searchsorted(np.asarray(EXCESS_COLOURS), C, side="right") - 1
    cell = np.where((cell >= 0) & (cell < len(EXCESS_COLOURS) - 1) & (m.sum(1) >= min_epochs), cell, -1)
    drift = InstrumentFit.from_npz(_path(ctx, instrument)).drift_curve()
    n_cells = len(EXCESS_COLOURS) - 1
    out = {"bin": ctx.index, "g_range": [lo, hi], "colour_edges": list(EXCESS_COLOURS),
           "stars": [int((cell == c).sum()) for c in range(n_cells)], "windows_dropped": windows,
           "t_range": t_range, "settle": settle, "min_epochs": min_epochs}
    for name, removed in (("raw", False), ("drift_removed", True)):
        acc = slow.empty(n_cells)
        tm = np.where(m, t, np.nanmedian(np.where(m, t, np.nan)))
        yy = y - np.asarray(drift(tm.ravel(), np.zeros(tm.size, int))).reshape(t.shape) \
            if (removed and drift is not None) else y
        yy = yy - np.nanmedian(np.where(m, yy, np.nan), 1)[:, None]     # relative to each star's median, as giants
        mad = 1.4826 * np.nanmedian(np.abs(np.where(m, yy, np.nan)), 1)
        sig = np.maximum(0.0, mad ** 2 - np.nanmedian(np.where(m, s, np.nan), 1) ** 2)
        order = np.argsort(m.sum(1))
        for a in range(0, order.size, 2000):
            blk = order[a:a + 2000]
            width = max(int(m[blk].sum(1).max()), 2)
            T, Y, S = (np.zeros((blk.size, width)) for _ in range(3))
            M = np.zeros((blk.size, width), bool)
            for r, k in enumerate(blk):
                n = int(m[k].sum())
                T[r, :n], Y[r, :n], S[r, :n], M[r, :n] = t[k][m[k]], yy[k][m[k]], s[k][m[k]], True
            slow.pair_sums(acc, T, Y, S, M, cell[blk], subsets(sid[blk]), None, sig[blk])
        ex = slow.excess(acc)
        tot = slow.excess({k: v.sum(1, keepdims=True) for k, v in acc.items()})
        out[name] = {"e": ex["e"][:, 0].tolist(), "e_err": ex["e_err"][:, 0].tolist(),
                     "pairs": ex["pairs"][:, 0].tolist(), "e_all": tot["e"][0, 0].tolist(),
                     "e_err_all": tot["e_err"][0, 0].tolist(), "pairs_all": tot["pairs"][0, 0].tolist()}
    out["lag_edges"] = slow.LAG_EDGES.tolist()
    out["seconds"] = round(time.time() - t0, 1)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    (ctx.output_dir / f"excess_{ctx.index:04d}.json").write_text(json.dumps(out, indent=1))
    return {"bin": ctx.index, "stars": sum(out["stars"])}


def cool_stars(source_id, labels: str, max_teff: float = HOT_CUT_TEFF) -> np.ndarray:
    """Whether each star is below the hot-star cut: a spectral T_eff below ``max_teff`` and a log g, from the labels
    file (``labels-cut``'s ``labels.npz``: ``rvsxp_teff``, ``rvsxp_logg``); stars without labels are left out."""
    sid = np.asarray(source_id, np.int64)
    with np.load(labels, allow_pickle=False) as z:
        ls = np.asarray(z["source_id"], np.int64)
        teff, logg = np.asarray(z["rvsxp_teff"], float), np.asarray(z["rvsxp_logg"], float)
    o = np.argsort(ls)
    j = np.clip(np.searchsorted(ls[o], sid), 0, ls.size - 1)
    found = ls[o][j] == sid
    T, g = np.where(found, teff[o][j], np.nan), np.where(found, logg[o][j], np.nan)
    return found & np.isfinite(T) & np.isfinite(g) & (T < max_teff)


def _quiet_stars(ctx, epochs, flags, sources, instrument, lo, hi, max_colour, min_colour, evolved_margin,
                 hold_out_sky, max_stars, windows, min_epochs, labels: str = "", max_teff: float = HOT_CUT_TEFF,
                 window_column: bool = False, saturation_column: bool = False, max_ratio: float = 0.0,
                 periods: str = "", counts: dict | None = None, r0: float | None = None,
                 band: tuple[float, float] | None = None, scan_law: str = "", shared_colour: str = "") -> dict:
    """G bin [lo, hi)'s evolved quiet stars as records for a per-star likelihood, by half ({0: fitted, 1: held out}):
    ``t`` sorted, ``y`` with instrument I's drift removed, ``sigma``, ``fov`` (epochs with a known field only, the
    common windows out), ``source_id``; at most ``max_stars`` a half, at least ``min_epochs`` epochs. With ``labels``,
    only the stars below the hot-star cut (``cool_stars``); with ``window_column``, each epoch's ``window`` (1 in the
    fainter AF window class, ``transit_acq_flags`` bit 4; the epochs file must carry ``window``); with
    ``max_ratio``, the epochs whose error ratio r (``noise_star_fit.saturation_shape``) exceeds it dropped; with
    ``saturation_column``, each epoch's ``saturation`` shape f(r) (v3); with ``periods`` (a ``noise-v5-periods``
    file), the stars it found periodic left out. ``counts``, if given, gains ``periodic`` (stars left out) and
    ``ratio_dropped`` (epochs). ``r0``: the saturation shape's onset (default ``SATURATION_R0``); ``band``: the
    stars in that band above the main sequence (``evolved_band``) instead of ``evolved_margin``; ``scan_law``: each
    epoch's scan angle ``psi`` [rad] from that commanded scan law (``observations.scan_law``) at the star's position (the
    sources file's ``ra``, ``dec``), a star with an epoch off the scan circle left out (counted in ``counts`` as
    ``psi_missing``). Each record also carries its ``bp_rp``."""
    from ..observations.common_dimming import KEPT, in_common_windows
    from ..star_inference.instrument_fit import InstrumentFit
    from ..star_inference.noise_star_fit import saturation_shape
    from ..star_inference.object_nuisance import fainter_window
    dropped = 0
    with np.load(_path(ctx, epochs), allow_pickle=False) as f:
        rows = quiet_rows(f, _path(ctx, flags), _path(ctx, sources), lo, hi, max_colour, min_colour, evolved_margin,
                          hold_out_sky, band)
        if labels:
            rows = rows[cool_stars(np.asarray(f["source_id"], np.int64)[rows], _path(ctx, labels), max_teff)]
        if periods:
            with np.load(_path(ctx, periods), allow_pickle=False) as P:
                out_ids = np.asarray(P["source_id"], np.int64)[np.asarray(P["periodic"], bool)]
            gone = np.isin(np.asarray(f["source_id"], np.int64)[rows], out_ids)
            rows = rows[~gone]
            if counts is not None:
                counts["periodic"] = int(gone.sum())
        sid = np.asarray(f["source_id"], np.int64)[rows]
        y, sg, m, t, fov = (f[k][rows] for k in ("y", "sigma", "mask", "t", "fov"))
        colour = np.asarray(f["bp_rp"], float)[rows]
        if window_column:
            if "window" not in f.files:
                raise ValueError(f"{epochs} has no per-epoch window: re-clean with the AF window (dr4-quiet-window-v1)")
            win = f["window"][rows]
    drift = InstrumentFit.from_npz(_path(ctx, instrument)).drift_curve()
    shared = None
    if shared_colour:                      # study 133: the term shared by all stars, linear in colour, subtracted
        from ..star_inference.shared_colour import SharedColour
        shared = SharedColour.from_npz(_path(ctx, shared_colour))
    law, u = None, None
    if scan_law:
        from ..coordinates import radec_to_ecliptic_unit_vector
        from ..observations.scan_law import ScanLaw
        from .slow_excess import scan_angles
        law = ScanLaw.read(_path(ctx, scan_law))
        with np.load(_path(ctx, sources), allow_pickle=False) as q:
            qs = np.asarray(q["source_id"], np.int64)
            j = np.searchsorted(qs, sid, sorter=np.argsort(qs))
            o = np.argsort(qs)[np.clip(j, 0, qs.size - 1)]
            if not np.all(qs[o] == sid):
                raise ValueError(f"{sources}: {int(np.sum(qs[o] != sid))} stars without a position")
            u = radec_to_ecliptic_unit_vector(np.asarray(q["ra"], float)[o], np.asarray(q["dec"], float)[o])
    missing = 0
    halves = {0: [], 1: []}
    for k, h in enumerate(_half(sid)):
        if len(halves[h]) < max_stars:
            halves[h].append(k)
    out = {}
    for h, ks in halves.items():
        stars = []
        for k in ks:
            mk = m[k] if windows in ("", KEPT) else m[k] & ~in_common_windows(t[k], windows)
            mk = mk & np.isin(fov[k], (1, 2))
            if mk.sum() < min_epochs:
                continue
            fs, r = saturation_shape(y[k][mk], sg[k][mk], *(() if r0 is None else (r0,)))   # r: median before the cut
            keep = r <= max_ratio if max_ratio else np.ones(r.size, bool)
            dropped += int((~keep).sum())
            if keep.sum() < min_epochs:
                continue
            o = np.argsort(t[k][mk][keep])
            tt, ss, ff = t[k][mk][keep][o], sg[k][mk][keep][o], fov[k][mk][keep][o]
            yy = y[k][mk][keep][o] - (drift(tt, np.zeros(tt.size, int)) if drift is not None else 0.0)
            if shared is not None:
                yy = yy - shared.correction(tt, ff, np.full(tt.size, colour[k]))
            rec = {"t": tt, "y": yy, "sigma": ss, "fov": ff, "source_id": int(sid[k]), "bp_rp": float(colour[k])}
            if window_column:
                rec["window"] = fainter_window(np.asarray(win[k])[mk][keep][o]).astype(np.int8)   # bit 4; −1 neither
            if saturation_column:
                rec["saturation"] = fs[keep][o]
            if law is not None:
                psi = scan_angles(law, tt, np.repeat(u[k][None], tt.size, 0))
                if not np.all(np.isfinite(psi)):
                    missing += 1
                    continue
                rec["psi"] = psi
            stars.append(rec)
        out[h] = stars
    if counts is not None:
        counts["ratio_dropped"] = dropped
        if scan_law:
            counts["psi_missing"] = missing
    return out


def _bin_of(ctx, g_edges: str, bins: str, per_bin: int = 1) -> tuple[int, float, float]:
    """Index i's G bin: the (i // ``per_bin``)-th of ``bins`` (default all), and its edges."""
    edges = [float(x) for x in g_edges.split(",")]
    chosen = [int(x) for x in bins.split(",")] if bins else list(range(len(edges) - 1))
    if ctx.index // per_bin >= len(chosen):
        raise ValueError(f"index {ctx.index}: bins {chosen}, {per_bin} a bin")
    b = chosen[ctx.index // per_bin]
    return b, edges[b], edges[b + 1]


def _run_file(ctx, runs: str, name: str) -> str:
    """The file ``name`` of the last of the comma-separated ``runs`` that has it (a later run's file of a bin replaces
    an earlier one's); the first run's path if none has it."""
    paths = [f"{r}/{name}" for r in runs.split(",") if r]
    for q in reversed(paths):
        if _path(ctx, q).exists():
            return q
    return paths[0]


def colour_thirds_of(stars: list) -> np.ndarray:
    """The BP − RP terciles' inner edges over ``stars`` (records with ``bp_rp``)."""
    return np.quantile([s["bp_rp"] for s in stars], [1 / 3, 2 / 3])


def _third(stars: list, edges, k: int) -> list:
    e = np.r_[-np.inf, edges, np.inf]
    return [s for s in stars if e[k] <= s["bp_rp"] < e[k + 1]]


THIRD_FREE = ("kappa_w", "ell_w")    # the colour thirds' refitted terms; every other quantity held


def _held_but(fit: dict, free=THIRD_FREE) -> tuple:
    return tuple(k for k in fit["free"] if k not in free)


def _third_fit(halves: dict, base: dict, rng, per_bin: int) -> dict:
    """κ_W and ℓ_W refitted on one colour third's fitted half, the rest held at ``base`` (a fit), and its held-out
    half judged under it (module docstring, v4)."""
    from ..star_inference import noise_star_fit as nsf
    fit = nsf.fit(halves[0], base["theta"], nu0=base["nu"], w0=float(np.clip(base["w"], 1e-6, 0.5)),
                  c0=float(np.clip(base["c_out"], 1.5, 1e7)), sat_kernel=base["theta"].get("kappa_s", 0.0) > 0,
                  held=_held_but(base))
    held = nsf.evaluate(halves[1], fit["theta"], fit["nu"], fit["w"], fit["c_out"], rng, per_bin=per_bin)
    return {"stars": [len(halves[0]), len(halves[1])],
            "fit": {k: v for k, v in fit.items() if k not in ("r_out", "star_omega")},
            "held_out": {k: v for k, v in held.items() if not k.startswith("star_")}}


@task("noise-v5-calibrate")
def noise_v5_calibrate(ctx, epochs: str = "", flags: str = "", sources: str = "", instrument: str = "",
                       g_edges: str = "", bins: str = "", theta_run: str = "", max_colour: float = MAX_COLOUR,
                       min_colour: float = MIN_COLOUR, evolved_margin: float = EVOLVED_MARGIN,
                       hold_out_sky: str = HELD_OUT, max_stars: int = 4000, per_bin: int = 40, seed: int = 0,
                       windows: str = CURRENT_WINDOWS, min_epochs: int = 30):
    """One G bin's held-out quiet stars judged by their own Gaussian likelihood under the bin's v5 (module
    docstring)."""
    from ..star_inference import instrument_kernel as ik
    if not (epochs and flags and sources and instrument and g_edges and theta_run):
        raise ValueError("noise-v5-calibrate needs --epochs, --flags, --sources, --instrument, --g-edges, --theta-run")
    b, lo, hi = _bin_of(ctx, g_edges, bins)
    fit = json.loads(_path(ctx, f"{theta_run}/bin_{b:04d}.json").read_text())
    theta = fit["parts"][fit["main"]]
    t0 = time.time()
    halves = _quiet_stars(ctx, epochs, flags, sources, instrument, lo, hi, max_colour, min_colour, evolved_margin,
                          hold_out_sky, max_stars, windows, min_epochs)
    rng = np.random.default_rng(seed + b)
    stars = [ik.star_calibration(theta, s["t"], s["y"], s["sigma"], s["fov"], theta["nu"], rng, per_bin=per_bin)
             for s in halves[1]]
    ids = [s["source_id"] for s in halves[1]]
    out = {"bin": b, "g_range": [lo, hi], "theta_run": theta_run, "main": fit["main"], "theta": theta,
           **ik.calibration_summary(stars, theta["nu"], rng), "lag_edges": list(ik.npt.LAG_EDGES),
           "source_id": ids, "star_n": [s["n"] for s in stars], "star_q": [s["q"] for s in stars],
           "star_lam_hat": [s["lam_hat"] for s in stars], "star_ll_one": [s["ll_one"] for s in stars],
           "star_ll_mixture": [s["ll_mixture"] for s in stars], "seconds": round(time.time() - t0, 1)}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    (ctx.output_dir / f"calibrate_{ctx.index:04d}.json").write_text(json.dumps(out, indent=1))
    return {"bin": b, "stars": len(stars)}


INJECT_SCALE = {"nu": 10.0, "w": 0.01, "c_out": 300.0, "tau_w": 0.3}   # the per-star fit's injections: the scale classes' truth


@task("noise-v5-star-fit")
def noise_v5_star_fit(ctx, epochs: str = "", flags: str = "", sources: str = "", instrument: str = "",
                      g_edges: str = "", bins: str = "", theta_run: str = "", max_colour: float = MAX_COLOUR,
                      min_colour: float = MIN_COLOUR, evolved_margin: float = EVOLVED_MARGIN,
                      hold_out_sky: str = HELD_OUT, max_stars: int = 4000, per_bin: int = 40, seed: int = 0,
                      windows: str = CURRENT_WINDOWS, min_epochs: int = 30, inject: bool = False,
                      white_spread: bool = False, start_run: str = "", labels: str = "",
                      max_teff: float = HOT_CUT_TEFF, window_column: bool = False,
                      saturation_column: bool = False, max_ratio: float = 0.0, periods_run: str = "",
                      sat_kernel: bool = False, r0: str = "", colour_thirds: bool = False, margin_band: str = "",
                      arms: str = "", scan_law: str = "", start_arm: str = "", shared_colour: str = ""):
    """One G bin's v5 terms fitted by each quiet star's own likelihood, and judged on the held-out half; with
    ``inject``, on draws under the pair fit's terms at the stars' own times; with ``white_spread``, each star's own
    white level; with ``start_run``, started at (and judged beside) that run's fit of the bin; with ``labels``, the cool
    stars only (``cool_stars``, T_eff < ``max_teff``); with ``window_column``, the fainter AF window's offset per star
    integrated flat; with ``saturation_column``, ``max_ratio`` and ``periods_run``, v3's saturation column, epoch cut
    and periodic stars out; with ``sat_kernel``, ``r0``, ``colour_thirds`` and ``margin_band``, v4's day-scale
    saturation term, the onset r₀, the colour thirds and the evolved-margin band; with ``arms`` (v5: a comma list of
    ``noise_star_fit.ARMS``, one task per bin and arm), each arm's terms free, the stars' scan angles from ``scan_law``
    (needed by "psi" and "all"); ``start_arm``: the start run's file of that arm; ``shared_colour``: study 133's table,
    its term subtracted from every epoch (module docstring)."""
    from ..star_inference import noise_star_fit as nsf
    if not (epochs and flags and sources and instrument and g_edges and theta_run):
        raise ValueError("noise-v5-star-fit needs --epochs, --flags, --sources, --instrument, --g-edges, --theta-run")
    r0s = [float(x) for x in str(r0).split(",") if x]
    arm_list = [a for a in str(arms).split(",") if a]
    unknown = [a for a in arm_list if a not in nsf.ARMS]
    if unknown:
        raise ValueError(f"--arms {unknown}: not among {sorted(nsf.ARMS)}")
    if arm_list and (len(r0s) > 1 or colour_thirds or margin_band or sat_kernel):
        raise ValueError("--arms takes no --r0 list, --colour-thirds, --margin-band or --sat-kernel")
    if any(a in ("psi", "all") for a in arm_list) and not scan_law:
        raise ValueError("the psi arms need --scan-law")
    if colour_thirds and (len(r0s) > 1 or margin_band or inject or white_spread):
        raise ValueError("--colour-thirds takes one r0, and no --margin-band, --inject or --white-spread")
    if colour_thirds and not start_run:
        raise ValueError("--colour-thirds holds the rest at --start-run's fit: give one")
    per = 3 if colour_thirds else len(arm_list) if arm_list else max(len(r0s), 1)
    b, lo, hi = _bin_of(ctx, g_edges, bins, per)
    sub = ctx.index % per
    arm = arm_list[sub] if arm_list else ""
    r0_used = r0s[sub % len(r0s)] if r0s else None
    band = tuple(float(x) for x in margin_band.split(",")) if margin_band else None
    pair = json.loads(_path(ctx, f"{theta_run}/bin_{b:04d}.json").read_text())
    theta0 = pair["parts"][pair["main"]]
    t0 = time.time()
    counts = {}
    periods = _run_file(ctx, periods_run, f"periods_{b:04d}.npz") if periods_run else ""
    halves = _quiet_stars(ctx, epochs, flags, sources, instrument, lo, hi, max_colour, min_colour, evolved_margin,
                          hold_out_sky, max_stars, windows, min_epochs, labels, max_teff, window_column,
                          saturation_column, max_ratio, periods, counts, r0_used, band, scan_law, shared_colour)
    thirds = None
    if colour_thirds:
        thirds = colour_thirds_of(halves[0] + halves[1])
        halves = {h: _third(halves[h], thirds, sub) for h in (0, 1)}
    rng = np.random.default_rng(seed + b + 100 * sub)
    out = {"bin": b, "g_range": [lo, hi], "theta_run": theta_run, "main": pair["main"], "theta_pairs": theta0,
           "instrument": instrument, "shared_colour": shared_colour, "inject": inject, "white_spread": white_spread, "start_run": start_run, "labels": labels,
           "max_teff": max_teff if labels else None, "window_column": window_column,
           "window_stars": [int(sum(1 for s in halves[h] if "window" in s and 0 < np.sum(s["window"]) < len(s["t"])))
                            for h in (0, 1)],
           "stars": [len(halves[0]), len(halves[1])], "saturation_column": saturation_column,
           "max_ratio": max_ratio, "periods_run": periods_run, **counts,
           "saturation_stars": [int(sum(1 for s in halves[h] if np.any(np.asarray(s.get("saturation", 0.0)) > 0)))
                                for h in (0, 1)],
           "sat_kernel": sat_kernel, "r0": r0_used if r0_used is not None else nsf.SATURATION_R0,
           "colour_thirds": colour_thirds, "colour_third": sub if colour_thirds else None,
           "colour_edges": None if thirds is None else thirds.tolist(), "margin_band": list(band) if band else None,
           "arm": arm, "scan_law": scan_law}
    start = None
    if start_run:
        start_file = _run_file(ctx, start_run, f"star_fit_{b:04d}{'_' + start_arm if start_arm else ''}.json")
        prev = json.loads(_path(ctx, start_file).read_text())
        if prev["bin"] != b:
            raise ValueError(f"{start_file} is bin {prev['bin']}, not {b}")
        start = prev["fit"]
        out["start_file"] = start_file
    if periods:
        out["periods_file"] = periods
    if inject:
        base = start["theta"] if start else theta0
        truth = {**base, "nu": INJECT_SCALE["nu"]}
        tau_true = INJECT_SCALE["tau_w"] if white_spread else 0.0
        for h in (0, 1):
            halves[h] = nsf.simulate(halves[h], truth, INJECT_SCALE["nu"], INJECT_SCALE["w"],
                                     INJECT_SCALE["c_out"], rng, tau_w=tau_true)
        out["truth"] = {**truth, **INJECT_SCALE, "tau_w": tau_true}
        if periods:                                     # the cut applied to the draws as to the stars
            from ..star_inference import periodic_stars as pst
            with np.load(_path(ctx, periods), allow_pickle=False) as P:
                f_cut, th_p = float(P["f_cut"]), json.loads(str(P["theta_json"]))
            for h in (0, 1):
                fs = pst.search(halves[h], th_p["theta"], th_p["nu"])["f_star"]
                halves[h] = [s for s, x in zip(halves[h], fs, strict=True) if not x > f_cut]
            out["inject_periodic_dropped"] = [n - len(halves[h]) for h, n in zip((0, 1), out["stars"], strict=True)]
            out["stars"] = [len(halves[0]), len(halves[1])]
    if colour_thirds:                                   # κ_W, ℓ_W refitted, the rest held at the start's fit
        fit = nsf.fit(halves[0], start["theta"], nu0=start["nu"], w0=float(np.clip(start["w"], 1e-6, 0.5)),
                      c0=float(np.clip(start["c_out"], 1.5, 1e7)), sat_kernel=sat_kernel, held=_held_but(start))
    elif start:
        fit = nsf.fit(halves[0], start["theta"], nu0=start["nu"], w0=float(np.clip(start["w"], 1e-4, 0.5)),
                      c0=float(np.clip(start["c_out"], 2.0, 1e6)), white_spread=white_spread, sat_kernel=sat_kernel,
                      arm=arm)
    else:
        fit = nsf.fit(halves[0], theta0, white_spread=white_spread, sat_kernel=sat_kernel, arm=arm)
    out["fit"] = {k: v for k, v in fit.items() if k not in ("r_out", "star_omega")}
    out["fit_outliers"] = float(np.mean(np.array(fit["r_out"]) >= 0.5)) if fit["r_out"] else None
    held = nsf.evaluate(halves[1], fit["theta"], fit["nu"], fit["w"], fit["c_out"], rng, per_bin=per_bin,
                        tau_w=fit["tau_w"])
    out["held_out"] = {k: v for k, v in held.items() if not k.startswith("star_")}
    if start:
        as_start = nsf.evaluate(halves[1], start["theta"], start["nu"], start["w"], start["c_out"], rng,
                                per_bin=per_bin)
        out["held_out_start"] = {k: v for k, v in as_start.items() if not k.startswith("star_")}
    pair_nu = max(float(theta0.get("nu", 4.0)), 2.05)
    as_pairs = nsf.evaluate(halves[1], {**theta0, "nu": pair_nu}, pair_nu, fit["w"], fit["c_out"], rng,
                            per_bin=per_bin)
    out["held_out_pairs_theta"] = {k: v for k, v in as_pairs.items() if not k.startswith("star_")}
    if band and not inject:                             # the band's colour thirds, the rest held at its own fit
        edges = colour_thirds_of(halves[0] + halves[1])
        out["colour_edges"] = edges.tolist()
        out["colour_third_fits"] = [_third_fit({h: _third(halves[h], edges, k) for h in (0, 1)}, fit, rng, per_bin)
                                for k in range(3)]
    if not inject:
        out.update({"source_id": [s["source_id"] for s in halves[1]],
                    **{k: v for k, v in held.items() if k.startswith("star_")}})
        if white_spread:   # each fitted star's posterior white level and outlier probability too
            out.update({"fit_source_id": [s["source_id"] for s in halves[0]], "fit_star_omega": fit["star_omega"],
                        "fit_star_r": fit["r_out"]})
    elif white_spread:
        out.update({"fit_star_omega": fit["star_omega"], "true_star_omega": [s["omega"] for s in halves[0]]})
    out["seconds"] = round(time.time() - t0, 1)
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    name = "star_inject" if inject else "star_fit"
    tag = (f"_colour{sub}" if colour_thirds else f"_{arm}" if arm else
           f"_r0{round(100 * r0_used):03d}" if len(r0s) > 1 else "")
    (ctx.output_dir / f"{name}_{b:04d}{tag}.json").write_text(json.dumps(out, indent=1))   # by G bin (and sub-task)
    return {"bin": b, "stars": out["stars"], "converged": fit["converged"]}


@task("noise-v5-periods")
def noise_v5_periods(ctx, epochs: str = "", flags: str = "", sources: str = "", instrument: str = "",
                     g_edges: str = "", bins: str = "", theta_run: str = "", max_colour: float = MAX_COLOUR,
                     min_colour: float = MIN_COLOUR, evolved_margin: float = EVOLVED_MARGIN,
                     hold_out_sky: str = HELD_OUT, max_stars: int = 4000, seed: int = 0,
                     windows: str = CURRENT_WINDOWS, min_epochs: int = 30, labels: str = "",
                     max_teff: float = HOT_CUT_TEFF, window_column: bool = False, saturation_column: bool = False,
                     max_ratio: float = 0.0, false_rate: float = 0.01):
    """One G bin's stars (both halves, the fit's star options) tested for a period of their own against the noise
    model of ``theta_run``'s per-star fit of the bin (``star_inference.periodic_stars``; module docstring)."""
    from ..star_inference import periodic_stars as pst
    if not (epochs and flags and sources and instrument and g_edges and theta_run):
        raise ValueError("noise-v5-periods needs --epochs, --flags, --sources, --instrument, --g-edges, --theta-run")
    b, lo, hi = _bin_of(ctx, g_edges, bins)
    prev = json.loads(_path(ctx, f"{theta_run}/star_fit_{b:04d}.json").read_text())
    if prev["bin"] != b or prev["g_range"] != [lo, hi]:
        raise ValueError(f"{theta_run}'s bin {b} is {prev['g_range']}, not [{lo}, {hi}]")
    fit = prev["fit"]
    t0 = time.time()
    halves = _quiet_stars(ctx, epochs, flags, sources, instrument, lo, hi, max_colour, min_colour, evolved_margin,
                          hold_out_sky, max_stars, windows, min_epochs, labels, max_teff, window_column,
                          saturation_column, max_ratio)
    stars = halves[0] + halves[1]
    found = pst.search(stars, fit["theta"], fit["nu"])
    f_cut, f_null = pst.threshold(stars, fit["theta"], fit["nu"], fit["c_out"], np.random.default_rng(seed + b),
                                  false_rate)
    periodic = found["f_star"] > f_cut
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ctx.output_dir / f"periods_{b:04d}.npz", source_id=np.array([s["source_id"] for s in stars], np.int64),
             n=np.array([len(s["t"]) for s in stars]), f_star=found["f_star"], period=found["period"],
             periodic=periodic, f_cut=f_cut, f_null=f_null, false_rate=false_rate,
             theta_json=json.dumps({"run": theta_run, "theta": fit["theta"], "nu": fit["nu"], "c_out": fit["c_out"]}),
             g_range=np.array([lo, hi]), seconds=time.time() - t0)
    return {"bin": b, "stars": len(stars), "periodic": int(periodic.sum()), "f_cut": f_cut}


def giant_cells(g, colour, abs_b, cells=GIANT_CELLS) -> np.ndarray:
    """[star, cell]: whether each star lies in each cell."""
    g, colour, abs_b = (np.asarray(x, float)[:, None] for x in (g, colour, abs_b))
    c = np.asarray(cells, float)
    return ((g >= c[:, 0]) & (g < c[:, 1]) & (colour >= c[:, 2]) & (colour < c[:, 3]) & (abs_b >= c[:, 4])
            & (abs_b < c[:, 5]))


@task("noise-v3-giant-pairs")
def noise_v3_giant_pairs(ctx, batches: str = "", n_batches: int = 0, per_task: int = 1, sources: str = "",
                         instrument: str = "", max_lum: float = 120.0, min_transits: int = 30, min_lag: float = 3.0,
                         per_cell: int = 150, per_bin: int = 40, seed: int = 0, windows: str = CURRENT_WINDOWS):
    """This index's raw batches' faint-giant pairs by cell (module docstring)."""
    from ..coordinates import galactic_latitude
    from ..observations.common_dimming import KEPT, in_common_windows
    from ..star_inference import noise_parts as npt
    from ..star_inference.instrument_fit import InstrumentFit
    if not batches or n_batches <= 0 or not sources or not instrument:
        raise ValueError("noise-v3-giant-pairs needs --batches, --n-batches, --sources and --instrument")
    first = ctx.index * per_task
    if first >= n_batches:
        raise ValueError(f"index {ctx.index} takes no batch: the stage has more tasks than ⌈{n_batches}/{per_task}⌉")
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    summary = ctx.output_dir / f"summary_{ctx.index:04d}.json"
    if summary.exists():
        return json.loads(summary.read_text())
    with np.load(_path(ctx, sources), allow_pickle=False) as fz:
        src = {k: np.asarray(fz[k]) for k in ("source_id", "phot_g_mean_mag", "bp_rp", "lum_flame", "ra", "dec")}
    o = np.argsort(src["source_id"])
    src = {k: v[o].astype(np.int64 if k == "source_id" else float) for k, v in src.items()}
    faint = np.isfinite(src["lum_flame"]) & (src["lum_flame"] < max_lum)
    inside = giant_cells(src["phot_g_mean_mag"], src["bp_rp"], np.abs(galactic_latitude(src["ra"], src["dec"])))
    inside &= faint[:, None]
    drift = InstrumentFit.from_npz(_path(ctx, instrument)).drift_curve()
    rng = np.random.default_rng(seed + ctx.index)
    taken = np.zeros((len(GIANT_CELLS), 2), int)
    cols = {k: [] for k in (*COLUMNS, "cell", "half", "star")}
    t0, read, n_star = time.time(), [], 0
    for kb in range(first, min(first + per_task, n_batches)):
        path = _path(ctx, batches) / f"batch_{kb:04d}.npz"
        with np.load(path, allow_pickle=False) as fz:
            sid, t, f, e = (np.asarray(fz[f"e_{k}"]) for k in ("source_id", "g_obs_time", "g_flux", "g_flux_error"))
        read.append(path.name)
        sid, t, f, e = sid.astype(np.int64), t.astype(float), f.astype(float), e.astype(float)
        ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (f > 0) & (e > 0)
        if windows not in ("", KEPT):
            ok &= ~in_common_windows(np.where(np.isfinite(t), t, 0.0), windows)
        j = np.clip(np.searchsorted(src["source_id"], sid), 0, len(src["source_id"]) - 1)
        ok &= (src["source_id"][j] == sid) & inside[j].any(1)
        sid, t, f, e, j = sid[ok], t[ok], f[ok], e[ok], j[ok]
        order = np.lexsort((t, sid))
        sid, t, f, e, j = sid[order], t[order], f[order], e[order], j[order]
        starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]]) if sid.size else np.zeros(0, int)
        counts = np.diff(np.r_[starts, sid.size])
        for a, n in zip(starts, counts, strict=True):
            if n < min_transits:
                continue
            h = int(_half(sid[a:a + 1])[0])
            cs = np.flatnonzero(inside[j[a]] & (taken[:, h] < per_cell))
            if not cs.size:
                continue
            sl = slice(a, a + n)
            med = np.median(f[sl])
            tt, yy, ss = t[sl], f[sl] / med - 1, e[sl] / med
            if drift is not None:
                yy = yy - drift(tt, np.zeros(tt.size, int))
            P = npt.star_pairs_v3(tt, yy, ss, rng, per_bin=per_bin, min_lag=min_lag)
            for c in cs:
                for k in COLUMNS:
                    cols[k].append(P[k].astype(np.float32))
                cols["cell"].append(np.full(P["d"].size, c, np.int16))
                cols["half"].append(np.full(P["d"].size, h, np.int8))
                cols["star"].append(np.full(P["d"].size, n_star, np.int32))
                taken[c, h] += 1
            n_star += 1
    np.savez(ctx.output_dir / f"pairs_{ctx.index:04d}.npz",
             **{k: np.concatenate(v) if v else np.zeros(0) for k, v in cols.items()}, taken=taken)
    out = {"index": ctx.index, "batches": read, "stars": n_star, "pairs": int(sum(x.size for x in cols["d"])),
           "taken": taken.tolist(), "seconds": round(time.time() - t0, 1)}
    summary.write_text(json.dumps(out))
    return out


@task("noise-v3-giants")
def noise_v3_giants(ctx, from_stage: str = "giant-pairs", from_count: int = 0, n_boot: int = 8, seed: int = 0,
                    r_range: str = R_RANGE):
    """One giant cell's v3 parts, held-out check and bootstrap (module docstring)."""
    from ..star_inference import noise_parts as npt
    if ctx.index >= len(GIANT_CELLS):
        raise ValueError(f"index {ctx.index}: {len(GIANT_CELLS)} cells")
    cell = GIANT_CELLS[ctx.index]
    t0 = time.time()
    src = ctx.stage_dir(from_stage)
    parts = {0: {k: [] for k in (*COLUMNS, "star")}, 1: {k: [] for k in (*COLUMNS, "star")}}
    offset = 0
    for i in range(from_count):
        with np.load(src / f"pairs_{i:04d}.npz", allow_pickle=False) as fz:
            m = fz["cell"] == ctx.index
            half, star = fz["half"][m], fz["star"][m].astype(np.int64) + offset
            offset += int(fz["star"].max()) + 1 if fz["star"].size else 0
            cols = {k: fz[k][m].astype(float) if k in fz.files else np.full(int(m.sum()), 2.0)   # pre-v4 files:
                    for k in COLUMNS}                                                           # periods unknown
        for h in (0, 1):
            sel = half == h
            for k in COLUMNS:
                parts[h][k].append(cols[k][sel])
            parts[h]["star"].append(star[sel])
    tables = {}
    for h in (0, 1):
        T = {k: np.concatenate(v) if v else np.zeros(0) for k, v in parts[h].items()}
        _, T["star"] = np.unique(T["star"].astype(np.int64), return_inverse=True)
        tables[h] = T
    read_s = time.time() - t0
    rlo, rhi = _range(r_range)
    with_r = cell[0] >= rlo - 1e-9 and cell[1] <= rhi + 1e-9
    res = fit_and_check(tables, with_r, v1=False)
    P = tables[0]
    out = {"cell": ctx.index, "g_range": list(cell[:2]), "colour_range": list(cell[2:4]), "abs_b_range": list(cell[4:]),
           "stars_fitted": int(np.unique(P["star"]).size), "pairs_fitted": int(P["d"].size),
           "stars_held_out": int(np.unique(tables[1]["star"]).size), "pairs_held_out": int(tables[1]["d"].size),
           **res, "errors": {}, "boot_draws": 0, "lag_edges": list(npt.LAG_EDGES),
           "seconds": {"read": round(read_s, 1), "fit": round(time.time() - t0 - read_s, 1),
                       "total": round(time.time() - t0, 1)}}
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    path = ctx.output_dir / f"cell_{ctx.index:04d}.json"
    path.write_text(json.dumps(out, indent=1))
    _bootstrap(path, out, P, n_boot, seed + 100 + ctx.index, t0)
    return {"cell": ctx.index, "stars": out["stars_fitted"]}
