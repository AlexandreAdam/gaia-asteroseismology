"""The ESA commanded scanning law, through gaiaunlimited, as an alternative to the analytic NSL.

The commanded law gives the real transit times of the mission (with the DR3 photometry gap list
applied), truncated at the end of DR4. It needs gaiaunlimited and its
``full_operational_mission`` data file in ``$GAIAUNLIMITED_DATADIR``; ``commanded_law_available``
says whether that file is present.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``ra_deg``          α           ICRS right ascension [deg]
``dec_deg``         δ           ICRS declination [deg]
``t_end``           —           last time kept [TCB d since 2010.0]
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Simulation: Gaia sampling" (to be written in M6).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .data_gaps import T_DR4_END


def commanded_law_times(ra_deg, dec_deg, t_end=T_DR4_END):
    """FoV transits from the ESA commanded scan law (gaiaunlimited), DR4-truncated.

    Requires the 'full_operational_mission' file in $GAIAUNLIMITED_DATADIR.
    """
    from gaiaunlimited.scanninglaw import GaiaScanningLaw
    sl = GaiaScanningLaw("full_operational_mission", gaplist="dr3/Photometry")
    t1, t2 = sl.query(ra_deg, dec_deg)
    tt = np.sort(np.concatenate([t1, t2]))
    return tt[tt < t_end]


def commanded_law_available():
    d = Path(os.getenv("GAIAUNLIMITED_DATADIR", "~/.gaiaunlimited")).expanduser()
    return (d / "full_operational_mission.pkl").exists()
