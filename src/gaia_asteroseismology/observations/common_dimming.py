"""DR4's common windows: times of the mission in which many stars' G fluxes dim (or scatter bright) at once, unmarked by
DR4's flags (found on the quiet stars, 2026-12-03; the DR4 runbook's instrument findings, register row C7), in named
versions; every clean file records the version its clean-up dropped (T1.28 R5).

In each dimming window a share of the quiet stars' epochs lies more than 5 MAD below their median, against about 1 %
elsewhere; both fields of view dim together, deeper for fainter stars (7150–7156: 21–46 % of epochs, 7 ppt at G < 10.5,
12 ppt at 10.5–12, 45 ppt at 12–13.5). A star's light curve keeps them unless they are dropped, and they then read as
coherent residuals or as outliers, an instrument signature, not the star's.

**Versions.** ``dr4-w0``, the first windows, dropped by the clean-up from 2026-12-03 10:07 to 11:56 (``0a33cdf`` to
``ea86bfb``); ``dr4-w1``, three dimming windows widened (current). ``kept``: a file whose clean-up dropped none (before
2026-12-03 10:07, or ``--keep-common-windows``). A file that records none is read from its times
(``windows_from_times``): an epoch inside ``dr4-w0``'s windows means ``kept``; epochs inside ``dr4-w1``'s only,
``dr4-w0``; none inside either, ``dr4-w1``. An empty window proves something only when, kept, it would hold many epochs:
with n epochs over the mission's span T, a version's windows of total length W would hold about n W / T of them, and
below ``MIN_EXPECTED`` the answer is ``unknown`` (a single star's ~200 epochs expect ~4).

Symbols
-------
==============================  ==========  ===============================================================
code                            math        meaning
==============================  ==========  ===============================================================
``COMMON_WINDOWS``              —           version → (dimming windows, bright windows), [lo, hi) in BJD − 2 450 000
``CURRENT_WINDOWS``             —           the version the clean-up drops now (``dr4-w1``)
``KEPT``, ``UNKNOWN``           —           no window dropped; not recorded and not decidable from the times
``DR4_COMMON_DIMMING_WINDOWS``      —           the current version's dimming windows
``DR4_COMMON_BRIGHT_WINDOWS``   —           the current version's bright-scatter window(s)
``TIME_TO_BJD``                 —           TCB days since 2010.0 plus this is BJD − 2 450 000
``MIN_EXPECTED``                n W / T     epochs a version's windows must expect, kept, before an empty one decides
``MISSION_DAYS``                T           DR4's span, 2014-07-25 to 2020-01-20 [d]
==============================  ==========  ===============================================================

Reference: design/dr4_runbook.md, the instrument findings; design/dr4_assumptions.md, row C7;
design/single_source_of_truth.md, R5.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..conventions import TIME_REFERENCE_JD

# widened 2026-12-03 where the quiet stars' share of epochs more than 5 MAD below their median stays above ~2.5 % (against
# ~1 %) just outside: 6880.0–6881.0 at 2.5–7 %, 6896.5–6898.0 at 2.6–3.8 %, 6911.5–6912.0 at 2.7 % (half-day bins; the
# audit session's shared dimming of eclipse candidates at 6897.6, 6902.0, 6911.8); 6902–6911.5 stays below 2.5 %
DR4_COMMON_DIMMING_WINDOWS = ((6874.0, 6881.0), (6896.5, 6902.0), (6911.5, 6924.0), (7124.0, 7126.0), (7150.0, 7156.0))
DR4_COMMON_BRIGHT_WINDOWS = ((8001.0, 8011.0),)    # many stars scattering, mostly brighter (up to 4–9 % of epochs, ~10 mmag)
COMMON_WINDOWS = {
    "dr4-w0": (((6874.0, 6880.0), (6898.0, 6902.0), (6912.0, 6924.0), (7124.0, 7126.0), (7150.0, 7156.0)),
               DR4_COMMON_BRIGHT_WINDOWS),
    "dr4-w1": (DR4_COMMON_DIMMING_WINDOWS, DR4_COMMON_BRIGHT_WINDOWS),
}
CURRENT_WINDOWS = "dr4-w1"
KEPT, UNKNOWN = "kept", "unknown"
TIME_TO_BJD = TIME_REFERENCE_JD - 2_450_000.0          # 5197.5
MISSION_DAYS = 1975.0
MIN_EXPECTED = 20.0


def _windows(version: str):
    try:
        return COMMON_WINDOWS[version]
    except KeyError:
        raise ValueError(f"unknown common-windows version {version!r}: one of {sorted(COMMON_WINDOWS)}") from None


def _inside(b, windows) -> np.ndarray:
    out = np.zeros(b.shape, bool)
    for lo, hi in windows:
        out |= (b >= lo) & (b < hi)
    return out


def in_common_dimming(t, version: str = CURRENT_WINDOWS) -> np.ndarray:
    """True for times (TCB days since 2010.0, the package's convention) inside one of ``version``'s dimming windows."""
    return _inside(np.asarray(t, float) + TIME_TO_BJD, _windows(version)[0])


def in_common_windows(t, version: str = CURRENT_WINDOWS) -> np.ndarray:
    """True for times inside any of ``version``'s windows, the dimming windows and the bright scatter's: the epochs the clean-up
    drops (``gaia_epochs.clean_file_from_batch``)."""
    dimming, bright = _windows(version)
    b = np.asarray(t, float) + TIME_TO_BJD
    return _inside(b, dimming) | _inside(b, bright)


def windows_length(version: str) -> float:
    """W, the total length of ``version``'s windows [d]."""
    return float(sum(hi - lo for lo, hi in (*_windows(version)[0], *_windows(version)[1])))


def windows_from_times(t) -> str:
    """The version a file's clean-up dropped, read from its epochs' times (module docstring): ``kept``, ``dr4-w0``,
    ``dr4-w1`` or ``unknown``. ``t``: every epoch the file holds (NaN ignored)."""
    t = np.asarray(t, float).ravel()
    t = t[np.isfinite(t)]
    if np.any(in_common_windows(t, "dr4-w0")):
        return KEPT
    expected = t.size * windows_length("dr4-w0") / MISSION_DAYS
    if np.any(in_common_windows(t, "dr4-w1")):
        return "dr4-w0" if expected >= MIN_EXPECTED else UNKNOWN
    return "dr4-w1" if expected >= MIN_EXPECTED else UNKNOWN


def windows_of(attrs: Mapping, t) -> str:
    """The version a file's clean-up dropped: its recorded ``common_windows`` attribute, else read from its times."""
    v = attrs.get("common_windows")
    if v is not None:
        v = v.decode() if isinstance(v, bytes) else str(v)
        if v and v != "None":
            return v
    return windows_from_times(t)


def one_version(per_file: Mapping, what: str) -> str:
    """The one version a set of files dropped (``{version: files}``; ``unknown`` files do not count against it); raises if
    they dropped different windows: a fit or a stage reads files of one clean-up."""
    known = sorted(v for v in per_file if v != UNKNOWN)
    if len(known) > 1:
        raise ValueError(f"{what}: the files dropped different common windows ({dict(per_file)}); re-clean them with one "
                         f"version (observations.common_dimming)")
    return known[0] if known else UNKNOWN
