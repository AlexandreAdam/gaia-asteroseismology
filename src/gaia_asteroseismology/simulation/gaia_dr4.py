"""Gaia DR4 epochs of a star: the scanning law, the data gaps, and randomly lost transits.

``GaiaDR4Sampler`` implements the ``Sampler`` protocol. For a star at û it takes the
field-of-view transits of the Nominal Scanning Law over the DR4 range, removes those in the DR3
photometry gaps, and drops each remaining transit independently with probability p_loss:

    {t_k} = { t ∈ NSL transits of û :  t ∉ gaps,  U_k > p_loss },     U_k ~ Uniform(0, 1).

p_loss = 0.2 stands for dead time and flagged transits; it tunes the NSL to the ≈ 14 transits
per year of the real mission. It is a field, so other assumptions (e.g. a colleague's
simulations) can be mirrored. The sampler holds no random generator: ``rng`` drives the losses.

Symbols
-------
=========================  ==========  ========================================================
code                       math        meaning
=========================  ==========  ========================================================
``transit_loss``           p_loss      probability of losing a transit
``scanning_law``           —           ``NominalScanningLaw`` providing the transits
``gaps``                   [g₀, g₁]    data gaps removed [TCB d since 2010.0]
``precession_frequency``   f_prec      mean precession frequency of the spin axis [d⁻¹]
=========================  ==========  ========================================================

Reference: LaTeX math reference, section "Simulation: Gaia sampling" (to be written in M6).
"""
from __future__ import annotations

import numpy as np

from ..observations.epochs import Epochs
from ..observations.source import position_unit_vector
from .data_gaps import dr3_gaps
from .nominal_scanning_law import NominalScanningLaw, scan_angle

DEFAULT_TRANSIT_LOSS = 0.2
"""Fraction of transits lost (dead time, flags); tunes the NSL to ≈ 14 transits per year."""


class GaiaDR4Sampler:
    """DR4 epochs: NSL transits, DR3 photometry gaps, random transit losses.

    Follows the ``observations.Sampler`` protocol: holds no random generator; pass ``rng`` to
    :meth:`epochs`.
    """

    def __init__(self, transit_loss: float = DEFAULT_TRANSIT_LOSS):
        if not 0.0 <= transit_loss < 1.0:
            raise ValueError(f"transit_loss must be in [0, 1), got {transit_loss}")
        self.transit_loss = float(transit_loss)
        self.scanning_law = NominalScanningLaw()
        self.gaps = dr3_gaps("Photometry")
        law = self.scanning_law
        m = law.t > law.t_nsl
        self.precession_frequency = 1.0 / (2 * np.pi / np.mean(np.gradient(law.nu[m], law.t[m])))

    def epochs(self, position, rng, *, scan_angle: bool = False) -> Epochs:
        """Epochs of a ``Source`` or ecliptic unit vector; ``rng`` decides lost transits."""
        u = position_unit_vector(position)
        t, fov = self.scanning_law.transits(u, gaps=self.gaps, transit_loss=self.transit_loss,
                                            rng=rng)
        psi = _scan_angle(self.scanning_law, u, t) if scan_angle else None
        return Epochs(t, fov, psi)


_scan_angle = scan_angle   # the method's keyword argument shadows the function name
