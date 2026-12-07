"""One-sided dimming in a light curve: a flag for the stars whose faint excursions outnumber their bright ones, as an
eclipse's would (study 125; PLAN T1.26; lab notebook A76).

A giant's own variability, an oscillation or a long secondary period, goes up as often as down about its slow trend;
an eclipse, a transit-like occultation or a passing obscuration only goes down. With a few tens to a hundred sparse
epochs, an eclipse shows as a handful of epochs well below the rest. For one star's epochs (t_i, y_i), relative flux:

    r_i = y_i − median{ y_j : ``OWN_VISIT`` < |t_j − t_i| < w/2 }     (the trend from the neighbouring visits alone,
                                                                 w = ``WINDOW`` = 240 d; an epoch with fewer than
                                                                 ``MIN_NEIGHBOURS`` such epochs is skipped)
    s = 1.4826 · median |r − median r|                          (the robust scale)
    n₋ = #{ r_i < −k s },  n₊ = #{ r_i > k s }                  (``K`` k = 4)

Gaia sees a star in visits of a few transits over a couple of days, ~35 days apart: a window of a month holds little
but the star's own visit, and an eclipse covering the visit moves the visit's median with it. So each epoch is compared
with the other visits only (its own, within ``OWN_VISIT`` = 2 d, left out), over a window of 240 d (4–6 visits each
side: one eclipsed visit among them does not move their median). Planted eclipses of 20 ppt under 1 ppt of noise are all
found; dimmings of a few times the scatter are not (k = 4); a large-amplitude variable's own swings within the window raise
s and hide shallow eclipses in it.

Three things set an eclipse apart: its excursions are many, one-sided and deep beyond anything on the bright side.
With d₋ the third-deepest residual below and d₊ the third-largest above (both positive),

    ρ = d₋ / d₊,      p = Σ_{m ≥ n₋} C(n, m) 2⁻ⁿ  (n = n₋ + n₊: the chance of n₋ or more faint among n, if symmetric),

and a star is **clear** if n₋ ≥ 5, n₋ > 2 n₊ and ρ ≥ 4; a **candidate** if n₋ ≥ 3, n₋ > 2 n₊ and ρ ≥ 2
(``RULES``); with fewer than ``MIN_RESIDUALS`` residuals, neither. The same rule with the light curve turned upside down
(``mirror``) flags stars one-sided towards bright: no eclipse does that, so the mirror's count is the chance level.
On the pilots' 1 200 giants (2026-12-04) the rules flag 1 clear and 5 candidates, the mirror 3 and 9: large-amplitude variables have
heavy tails on both sides, and no excess of eclipses shows. A flag is a list to look at, its purity read against the
mirror's count, not a verdict.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``t``, ``y``        t_i, y_i    the epochs' times [d] and relative fluxes
``r``               r_i         the flux less its running median
``scale``           s           the residuals' robust scale
``n_low``           n₋          epochs more than k s below
``n_high``          n₊          epochs more than k s above
``deepest``         min r       the deepest residual [relative flux]
``ratio``           ρ           the third-deepest residual over the third-highest
``p``               p           the binomial tail of n₋ among n₋ + n₊
``flag``            —           0 none, 1 candidate, 2 clear (``FLAGS``)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A76, "One-sided dimming".
"""
from __future__ import annotations

import numpy as np

WINDOW = 240.0          # d: the neighbouring visits' window (study 125: 20-ppt eclipses all found, none in symmetric noise)
OWN_VISIT = 2.0         # d: epochs this close are the star's own visit, left out of its baseline
MIN_NEIGHBOURS = 3      # epochs of other visits within the window for a residual
MIN_RESIDUALS = 15
K = 4.0
RULES = {"clear": (5, 4.0), "candidate": (3, 2.0)}       # (n₋ at least, ρ at least), with n₋ > 2 n₊
FLAGS = {"none": 0, "candidate": 1, "clear": 2}


def residuals(t, y, window: float = WINDOW, min_neighbours: int = MIN_NEIGHBOURS,
              own_visit: float = OWN_VISIT) -> np.ndarray:
    """r_i (module docstring), in the epochs' given order; NaN where the other visits within the window hold too few
    epochs."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    r = np.full(t.size, np.nan)
    for i in range(t.size):
        d = np.abs(t - t[i])
        m = (d > own_visit) & (d < window / 2)
        if m.sum() >= min_neighbours:
            r[i] = y[i] - np.median(y[m])
    return r


def _flag(n_low: int, n_high: int, ratio: float) -> int:
    for name in ("clear", "candidate"):
        n_min, ratio_min = RULES[name]
        if n_low >= n_min and n_low > 2 * n_high and ratio >= ratio_min:
            return FLAGS[name]
    return FLAGS["none"]


def one_sided(t, y, k: float = K, window: float = WINDOW) -> dict:
    """n₋, n₊, s, the deepest residual, ρ, p, the flag and the mirror's flag of one star (module docstring)."""
    from scipy.stats import binom
    r = residuals(t, y, window)
    r = r[np.isfinite(r)]
    if r.size < MIN_RESIDUALS:
        return {"n_low": 0, "n_high": 0, "scale": np.nan, "deepest": np.nan, "ratio": np.nan, "p": 1.0,
                "flag": FLAGS["none"], "mirror": FLAGS["none"], "epochs": int(r.size)}
    s = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    n_low, n_high = int(np.sum(r < -k * s)), int(np.sum(r > k * s))
    d_low, d_high = float(np.sort(-r)[-3]), float(np.sort(r)[-3])
    ratio = d_low / d_high if d_high > 0 else np.inf
    p = float(binom.sf(n_low - 1, n_low + n_high, 0.5)) if n_low > 0 else 1.0
    return {"n_low": n_low, "n_high": n_high, "scale": s, "deepest": float(r.min()), "ratio": ratio, "p": p,
            "flag": _flag(n_low, n_high, ratio), "mirror": _flag(n_high, n_low, 1.0 / ratio if ratio > 0 else np.inf),
            "epochs": int(r.size)}
