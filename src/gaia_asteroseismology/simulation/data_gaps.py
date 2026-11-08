"""The Gaia mission timeline: data-release time ranges and the DR3 photometry gaps.

A transit at time t is in the published photometry only if t lies in the release's range and
outside every gap interval [g₀, g₁]. DR4 covers the Ecliptic Pole Scanning Law (EPSL, from
2014-07-25), then the Nominal Scanning Law (NSL, from 2014-08-22), until 2020-01-20. The DR3 gap
list (dead time, decontaminations, refocusing) comes with gaiaunlimited; DR4 gaps after DR3's
end are not yet public, so the samplers apply the DR3 list.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``T_EPSL_START``    —           start of EPSL, first DR3/DR4 data [TCB d since 2010.0]
``T_NSL_START``     —           start of the nominal scanning law [TCB d]
``T_DR3_END``       —           end of DR3 data [TCB d]
``T_DR4_END``       —           end of DR4 data [TCB d]
``gaps``            [g₀, g₁]    (k, 2) array of gap intervals [TCB d]
==================  ==========  ===============================================================

Reference: LaTeX math reference, section "Simulation: Gaia sampling" (to be written in M6).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from ..conventions import TIME_REFERENCE_JD, obmt_to_tcb

T_EPSL_START = obmt_to_tcb(1078.3795)   # 2014-07-25, start of EPSL (in DR3/DR4)
T_NSL_START = obmt_to_tcb(1192.13)      # 2014-08-22, start of nominal scanning law
T_DR3_END = obmt_to_tcb(5230.09)        # 2017-05-28
T_DR4_END = 2458868.5 - TIME_REFERENCE_JD   # 2020-01-20


def dr3_gaps(kind="Photometry"):
    """DR3 data gaps (TCB days) from the gap list shipped with gaiaunlimited; empty if absent."""
    spec = importlib.util.find_spec("gaiaunlimited")
    if spec is None:
        return np.empty((0, 2))
    path = Path(spec.origin).parent / "data" / "dr3" / f"{kind}.csv"
    rows = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=(0, 1))
    return obmt_to_tcb(rows)
