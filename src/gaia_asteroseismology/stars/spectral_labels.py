"""The RVS and XP spectra's labels as measurements: each star's T_eff and [M/H] with the errors they deserve (PLAN
T1.23; the DR4 book's "RVS/XP labels"; thermometer v4).

The labels (Andy Casey's χ² fits of model spectra to each star's RVS and XP spectra, with Gaia's colours and parallax;
the file ``gaia_dr4_rvsxp_labels.parquet``, cut to our stars by ``labels-cut``) are T1's temperature and metallicity.
Against APOGEE DR17 in T1's band (25 781 stars, 2026-12-03):

* **T_eff**: the scatter is 24–34 K in every temperature bin, and does not follow the reported error: stars reporting
  12 K scatter by 36 K, stars reporting 46 K by 35 K (robust pulls 2.9 and 0.7). So every star takes one error,

      σ_T = ``TEFF_SD`` = 30 K,

  APOGEE's own stated errors (4–9 K) left in it (conservative). The scale is the synthetic grid's own: 41–124 K below
  APOGEE's, closer to GALAH's at the cool end, where the two surveys differ by ~150 K; an offset of the whole scale is a
  systematic of the population fit (register row), not of a star.
* **[M/H]**: robust pulls 1.21 against APOGEE, so σ_φ = max(``MH_INFLATION`` · σ_rep, ``MH_FLOOR``) = max(1.2 σ_rep,
  0.03 dex).
* **Which stars**: finite T_eff and [M/H] with positive errors, not contaminated, no spikes (0.16 % of the band; they
  read 101 K low). The "two modes" flag is set on 91 % of the band and behaves as the rest: no cut on it.

The labels already used Gaia's colours (all but 46 of the band's 929 504 stars) and its parallax (89 %): the thermometer
therefore takes this T_eff as given and fits only A₀ and L around it, never multiplying it by its own G, BP, RP
likelihood in T (``thermometer.fit_star``'s ``teff_obs``).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``teff``            T_obs       the labels' effective temperature [K]
``teff_sd``         σ_T         its error as used [K]
``mh``              φ_obs       the labels' [M/H] [dex]
``mh_sd``           σ_φ         its error as used [dex]
``usable``          —           the star's labels pass the cuts above
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B12, "Temperature and extinction, fitted together" ("With the
spectra's T_eff"); the DR4 runbook's "RVS/XP labels".
"""
from __future__ import annotations

import numpy as np

TEFF_SD = 30.0                  # K: every star's (the scatter against APOGEE, not the reported error)
MH_INFLATION, MH_FLOOR = 1.2, 0.03
COLUMNS = ("rvsxp_teff", "rvsxp_m_h", "rvsxp_m_h_err", "rvsxp_is_contaminated", "rvsxp_has_spikes")


def measurements(labels: dict) -> dict:
    """Per star (the rows of ``labels``, ``labels-cut``'s columns): T_obs, σ_T, φ_obs, σ_φ and ``usable`` (module
    docstring); NaN where not usable."""
    t = np.asarray(labels["rvsxp_teff"], float)
    m, me = np.asarray(labels["rvsxp_m_h"], float), np.asarray(labels["rvsxp_m_h_err"], float)
    bad = np.zeros(t.shape, bool)
    for flag in ("rvsxp_is_contaminated", "rvsxp_has_spikes"):
        if flag in labels:
            bad |= np.asarray(labels[flag]).astype(bool)
    usable = np.isfinite(t) & (t > 0) & np.isfinite(m) & np.isfinite(me) & (me > 0) & ~bad
    return {"teff": np.where(usable, t, np.nan), "teff_sd": np.where(usable, TEFF_SD, np.nan),
            "mh": np.where(usable, m, np.nan),
            "mh_sd": np.where(usable, np.maximum(MH_INFLATION * me, MH_FLOOR), np.nan), "usable": usable}
