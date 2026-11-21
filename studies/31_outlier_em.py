"""
Study 31: how far is the outlier EM from the exact mixture likelihood, on realistic stars? (M10.4h, T1.3; lab notebook
A37, "Study 31".)

The exact likelihood that checks the head (``amortized.exact``) is exact but for one step: the outlier mixture, by
leave-one-out EM. Its error was measured on 9 rows (within 0.05 nat, ``tests/test_noise_models.py``). Here, on stars of
the calibrated preset (the simulator's own outliers, ~200 rows), the EM's log likelihood against the exact mixture
(``star_inference.mixture_check``: importance sampling over the outlier indicators, 1024 configurations from the EM's
outlier probabilities, defensively mixed with the prior), at each star's true parameters and at draws spread around
them, as a posterior cloud would be: A × e^{0.3ξ}, ν_c × e^{0.02ξ}, Γ × e^{0.3ξ}, the ratios × e^{0.05ξ}. A constant
error per star cancels in self-normalized importance weights; its spread across a star's draws costs efficiency, about
a factor e^{−spread²}.

The first run (outlier width max(10 σ, 0), the code's default) found the EM within ~0.01 nat for most stars but off by
several nats, with a multimodal posterior over the outliers, for a few: the simulator's "scaled" and "foreign" outliers
change the flux by tens of percent, far beyond 10 σ, so the outlier component cannot absorb them and the signal bends.
A floor on the outlier width o = max(10 σ, o_min) (``InstrumentModel.outlier_floor``), which the model book's noise
model calls for, removed it on those stars. So every star is measured at three floors, o_min = 0, 0.1 and 0.3 (relative
flux).

**v2 (2026-11-20, T1.3).** Since T1.3e the outlier component is a Student-t, a Cauchy (ν = 1) in the reference likelihood
(``amortized.exact.OUTLIER_DOF``), and the exact check handles it (``mixture_check``: importance sampling over the
indicators and each outlier's variance scale). The measurement is redone with the Cauchy, at floors 0 and 0.1, and from
two starts of the EM: "zero" (every row an inlier, the code's default) and "robust" (``star_likelihood.robust_start``:
each band's marginal mixture). Numbers ``oemCauchy…`` (``oemCauchyZeroZero…``: floor 0, start zero; ``…ZeroRobust…``,
``…TenthZero…``, ``…TenthRobust…``); the Gaussian run's ``oem…`` numbers are kept as they were.

On the laptop: 40 one-mode stars of the validation split, 6 draws each (the truth and 5 around it), ~3 s a draw, at
each floor. Writes the numbers ``oem…`` (per floor: ``oemZero…``, ``oemTenth…``, ``oemThird…``) and prints the table.

Usage: ``python studies/31_outlier_em.py`` (about 45 minutes).
"""
from __future__ import annotations

import time

import jax
import numpy as np
import study_support as support

from gaia_asteroseismology.amortized.stream import PARAMS, stream_rng, theta_by_source
from gaia_asteroseismology.observations.hdf5_files import lightcurves_from_exchange
from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
from gaia_asteroseismology.simulation.template_prior import TemplatePrior
from gaia_asteroseismology.star_inference.evidence_pipeline import star_data
from gaia_asteroseismology.star_inference.instrument_model import InstrumentModel
from gaia_asteroseismology.star_inference.mixture_check import exact_mixture_loglike
from gaia_asteroseismology.star_inference.signal_models import NestedTemplate, solver_factory
from gaia_asteroseismology.star_inference.star_likelihood import fit_noise
from gaia_asteroseismology.validation.self_challenge import (
    ChallengeConfig,
    draw_challenge,
    exchange_attrs,
)

SPLIT_SEED, SEED, N_POSITIONS, N_STARS, N_DRAWS, N_CONFIGS = 2026, 31, 2000, 40, 6, 1024
FLOORS = {"Zero": 0.0, "Tenth": 0.1}
STARTS = {"Zero": "zero", "Robust": "robust"}
SPREAD = {"amplitude": 0.3, "frequency": 0.02, "linewidth": 0.3, "ratio_bp": 0.05, "ratio_rp": 0.05}


def stars():
    library = build_epoch_library(N_POSITIONS, np.random.default_rng(SEED), split_seed=SPLIT_SEED)
    cfg = ChallengeConfig.calibrated(n_stars=int(1.5 * N_STARS), epoch_library=library, library_split="validation",
                                     signal_prior=TemplatePrior(shape_range=(0.0, 0.0)))
    ch = draw_challenge(cfg, stream_rng(SEED, "validation", 0))
    lcf = lightcurves_from_exchange(ch.sources, ch.rows, exchange_attrs())
    theta = theta_by_source(ch.truth)
    n_out = dict(zip(ch.truth["source_id"], ch.truth["n_outliers"], strict=True))
    out = [(star_data(lc, src, instrument=InstrumentModel(outlier_rate=cfg.outlier_rate)), theta[int(src.source_id)], int(n_out[src.source_id]))
           for lc, src in zip(lcf.lightcurves, lcf.sources, strict=True) if lc.t.size >= 10]
    return out[:N_STARS], cfg.outlier_rate


def draws(theta, rng):
    out = [theta]
    for _ in range(N_DRAWS - 1):
        th = theta.copy()
        for name, s in SPREAD.items():
            th[PARAMS.index(name)] *= np.exp(s * rng.standard_normal())
        out.append(th)
    return out


def one(star, theta, rate, floor, key, start="zero"):
    from gaia_asteroseismology.amortized.exact import OUTLIER_DOF
    inst = InstrumentModel(outlier_rate=rate, outlier_floor=floor, outlier_dof=OUTLIER_DOF)
    th = dict(zip(PARAMS, theta, strict=True))
    make = solver_factory(NestedTemplate(), (th["frequency"], th["linewidth"], 0.0, 1.0), th["amplitude"], star.t,
                          star.band, (1.0, th["ratio_bp"], th["ratio_rp"]))
    fit = fit_noise(make, star.y, star.sigma, star.band, instrument=inst, t=star.t, X=star.X, prior_var=star.prior_var,
                    start=start)
    sigma = np.asarray(star.sigma)
    exact = exact_mixture_loglike(make, star.y, np.asarray(inst.noise_variance(sigma, star.band)),
                                  np.asarray(inst.outlier_variance(sigma)),
                                  np.asarray(inst.outlier_rates(sigma.size, star.t)), star.X, star.prior_var,
                                  gamma=np.asarray(fit.gamma), kappa=np.asarray(fit.kappa),
                                  out_dof=np.asarray(inst.outlier_dofs(sigma.size)), key=key, n_draws=N_CONFIGS)
    return float(fit.log_likelihood) - exact["log_likelihood"], exact["ess"], int(np.sum(np.asarray(fit.gamma) > 0.5))


def measure(sample, rate, floor, start="zero") -> list[dict]:
    rng = np.random.default_rng(SEED)
    rows = []
    for k, (star, theta, n_out) in enumerate(sample):
        res = [one(star, th, rate, floor, jax.random.PRNGKey(1000 * k + j), start)
               for j, th in enumerate(draws(theta, rng))]
        deltas, ess, flagged = zip(*res, strict=True)
        rows.append({"n_rows": star.t.size, "outliers": n_out, "delta": np.array(deltas), "ess": np.array(ess),
                     "flagged": flagged[0], "ll": None})
    return rows


def summary(rows, tag) -> dict:
    """Over the stars whose check converged at every draw (effective sample size ≥ 100): the EM's offset at the truth and
    its spread across draws; and how many stars' checks did not converge, and how many flagged a wrong number of outliers
    at the truth."""
    ok = np.array([r["ess"].min() >= 100 for r in rows])
    offset = np.array([r["delta"][0] for r in rows])[ok]
    spread = np.array([np.std(r["delta"]) for r in rows])[ok]
    wrong = sum(r["flagged"] != r["outliers"] for r in rows)
    return {f"oem{tag}Converged": str(int(ok.sum())), f"oem{tag}Unconverged": str(int((~ok).sum())),
            f"oem{tag}OffsetMedian": f"{np.median(np.abs(offset)):.3f}", f"oem{tag}OffsetMax": f"{np.max(np.abs(offset)):.3f}",
            f"oem{tag}SpreadMedian": f"{np.median(spread):.3f}", f"oem{tag}SpreadMax": f"{np.max(spread):.3f}",
            f"oem{tag}WrongCount": str(int(wrong))}


def main():
    support.apply_style()
    sample, rate = stars()
    num = {"oemCauchyStars": str(len(sample)), "oemCauchyWithOutliers": str(int(sum(n > 0 for _, _, n in sample)))}
    for ftag, floor in FLOORS.items():
        for stag, start in STARTS.items():
            t0 = time.time()
            rows = measure(sample, rate, floor, start)
            print(f"floor {floor}, start {start}: {len(rows)} stars × {N_DRAWS} draws in {time.time() - t0:.0f} s",
                  flush=True)
            for r in rows:
                print(f"  rows {r['n_rows']:4d}  outliers {r['outliers']}  flagged {r['flagged']}  Δ at truth "
                      f"{r['delta'][0]:+.4f}  spread {np.std(r['delta']):.4f}  ess ≥ {r['ess'].min():.0f}", flush=True)
            num.update({k.replace("oem", "oemCauchy", 1): v for k, v in summary(rows, ftag + stag).items()})
    support.replace_numbers("oemCauchy", num)
    for k, v in num.items():
        print(f"{k:24s} {v}")


if __name__ == "__main__":
    main()
