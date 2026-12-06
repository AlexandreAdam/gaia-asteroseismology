"""DR4's common dimming: windows of the mission in which many stars' G fluxes dip at once, unmarked by DR4's flags
(found on the quiet stars, 2026-12-03; the DR4 runbook's instrument findings, register row C7).

In each window a share of the quiet stars' epochs lies more than 5 MAD below their median, against about 1 % elsewhere;
both fields of view dim together, deeper for fainter stars (7150–7156: 21–46 % of epochs, 7 ppt at G < 10.5, 12 ppt at
10.5–12, 45 ppt at 12–13.5). A star's light curve keeps them unless they are dropped, and they then read as coherent
residuals or as outliers, an instrument signature, not the star's.

Symbols
-------
==========================  ==========  ===============================================================
code                        math        meaning
==========================  ==========  ===============================================================
``DR4_COMMON_DIMMING_WINDOWS``  —           the windows, [lo, hi) in BJD − 2 450 000 (TCB)
``DR4_COMMON_BRIGHT_WINDOWS``  —        the bright-scatter window(s), the same units
``TIME_TO_BJD``             —           TCB days since 2010.0 plus this is BJD − 2 450 000
==========================  ==========  ===============================================================

Reference: design/dr4_runbook.md, the instrument findings; design/dr4_assumptions.md, row C7.
"""
from __future__ import annotations

import numpy as np

from ..conventions import TIME_REFERENCE_JD

# widened 2026-12-03 where the quiet stars' share of epochs more than 5 MAD below their median stays above ~2.5 % (against
# ~1 %) just outside: 6880.0–6881.0 at 2.5–7 %, 6896.5–6898.0 at 2.6–3.8 %, 6911.5–6912.0 at 2.7 % (half-day bins; the
# audit session's shared dimming of eclipse candidates at 6897.6, 6902.0, 6911.8); 6902–6911.5 stays below 2.5 %
DR4_COMMON_DIMMING_WINDOWS = ((6874.0, 6881.0), (6896.5, 6902.0), (6911.5, 6924.0), (7124.0, 7126.0), (7150.0, 7156.0))
DR4_COMMON_BRIGHT_WINDOWS = ((8001.0, 8011.0),)    # many stars scattering, mostly brighter (up to 4–9 % of epochs, ~10 mmag)
TIME_TO_BJD = TIME_REFERENCE_JD - 2_450_000.0          # 5197.5


def in_common_dimming(t) -> np.ndarray:
    """True for times (TCB days since 2010.0, the package's convention) inside a ``DR4_COMMON_DIMMING_WINDOWS`` window."""
    b = np.asarray(t, float) + TIME_TO_BJD
    out = np.zeros(b.shape, bool)
    for lo, hi in DR4_COMMON_DIMMING_WINDOWS:
        out |= (b >= lo) & (b < hi)
    return out


def in_common_windows(t) -> np.ndarray:
    """True for times inside any common window, the dips' and the bright scatter's (``DR4_COMMON_BRIGHT_WINDOWS``):
    the epochs the clean-up drops (``gaia_epochs.clean_file_from_batch``)."""
    b = np.asarray(t, float) + TIME_TO_BJD
    out = in_common_dimming(t)
    for lo, hi in DR4_COMMON_BRIGHT_WINDOWS:
        out |= (b >= lo) & (b < hi)
    return out
