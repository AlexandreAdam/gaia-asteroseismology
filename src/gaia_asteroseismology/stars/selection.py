"""T1's selection function, in one place: which stars the first paper measures, the same cut for simulated and real
stars (T1.1; lab notebook A30; design/single_source_of_truth.md, R6).

The first paper measures the seismic scaling relations of small-amplitude luminous giants. Its stars are selected on
quantities computed from the data alone, so that the selection can be applied to simulated stars exactly as to real
ones:

    S = { 10^{l_lo} ≤ L ≤ 10^{l_hi},  T_lo ≤ T_eff ≤ min(T_hi, T_hot(ℓ)),  G_lo ≤ G ≤ G_hi,  n_G ≥ n_min,  ŝ_G ≤ s_max },

    log₁₀ T_hot(ℓ) = t_h + k (ℓ − l_lo),   ℓ = log₁₀ L/L☉,

with n_G the number of G rows and ŝ_G the star's own scale in G, the robust per-star mixture fit of the encoder's inputs
(``amortized.input_mixture.fit_band``: the rows' spread less their noise, outliers discounted), an estimate of the
signal's rms A. **T1 is a band along the red giant branch** (adopted 2026-12-02; the DR4 book's dr29): ℓ in [2.0, 3.4]
(above the red clump, up to the branch's tip; the top raised from 3.2 on 2026-12-03, where a star's S/N reaches 1),
T_eff ≥ 3300 K and T_eff below the hot edge T_hot, 300 K hotter than the branch's ridge in MIST at [Fe/H] ~ N(−0.2, 0.3)
(fitted on ℓ 2.0–3.2; 420 K at 3.3): 4789 K at ℓ = 2.0 to 3681 K at 3.4 (t_h = 3.6802, k = −0.0816 dex per dex). Its
phases by MIST: the DR4 book's dr29 (the box before it, ``T1_BOX``: ℓ 2.5–3.7, 3300–5200 K, held 57 % RGB, 19 % early
AGB, 17 % core-helium burners, 7 % thermally pulsing AGB). A selection on the data x alone leaves each star's posterior
unchanged, p(θ | x, x ∈ S) = p(θ | x); it enters only the population fit, through p(S | θ, star), which simulated stars
give by injection.

**Versions** (``DOMAINS``): ``t1``, the band, the default of every task that selects or fits; ``t1-box``, the box before
2026-12-02, named explicitly by the runs made on it (study 62's head, the rehearsals before the band); ``none``, no cut,
named explicitly (an arm without the selection term). ``domain(name)`` resolves a name and refuses an empty one, so a run
file written before the default existed cannot silently change its cut. Its stars cannot import ``amortized``, so the
light-curve observables (n_G, ŝ_G) are computed there (``amortized.domain``); the cut itself is here, NumPy only, for
every reader: tasks, studies, figures.

**A simulated survey must cover the cut.** A population drawn over a narrower range of ℓ than the selection's cannot
stand for the stars the cut keeps near its edges: ``require_covered`` refuses it (a survey's luminosity table, its
range of ℓ, against the version).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``log_l``           l_lo, l_hi  range of log₁₀ L/L☉
``teff``            T_lo, T_hi  range of T_eff [K]
``hot``             t_h, k      the hot edge: log₁₀ T_hot at l_lo, and its slope in ℓ (None: no edge, a box)
``g``               G_lo, G_hi  range of the mean G magnitude
``min_rows``        n_min       fewest G rows
``max_scale``       s_max       largest ŝ_G [relative flux]
``DOMAINS``         —           the versions by name ("t1", "t1-box"; "none" resolves to no cut)
``DEFAULT``         —           the version tasks take unless told otherwise ("t1")
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A30, "T1's domain"; the model and the code (notes/model),
Chapter B7, "The training data".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Domain:
    """The cuts of T1's selection (module docstring)."""

    name: str = "t1"
    log_l: tuple = (2.0, 3.4)
    teff: tuple = (3300.0, 5200.0)
    g: tuple = (8.0, 13.0)
    min_rows: int = 30
    max_scale: float = 0.1
    hot: tuple | None = (3.6802, -0.0816)

    def hot_edge(self, log_l) -> np.ndarray:
        """T_hot(ℓ) [K], capped at T_hi (module docstring)."""
        ll = np.asarray(log_l, float)
        if self.hot is None:
            return np.full(ll.shape, self.teff[1])
        return np.minimum(10 ** (self.hot[0] + self.hot[1] * (ll - self.log_l[0])), self.teff[1])

    def inside(self, log_l, teff) -> np.ndarray:
        """Inside the cut in (ℓ, T_eff) [K] (module docstring)."""
        ll, t = np.asarray(log_l, float), np.asarray(teff, float)
        with np.errstate(invalid="ignore"):
            return (ll >= self.log_l[0]) & (ll <= self.log_l[1]) & (t >= self.teff[0]) & (t <= self.hot_edge(ll))

    def in_g(self, G) -> np.ndarray:
        """Inside the cut's G range."""
        G = np.asarray(G, float)
        return (G >= self.g[0]) & (G <= self.g[1])

    def selection_box(self, log_teff_sun: float) -> np.ndarray:
        """The cut as the population fit's selection (``exponent_fit.Survey.box``): (l_lo, l_hi, τ_lo, τ_hi at l_lo,
        slope), τ = log₁₀ T_eff − ``log_teff_sun``."""
        hot = (np.log10(self.teff[1]), 0.0) if self.hot is None else (min(self.hot[0], np.log10(self.teff[1])),
                                                                       self.hot[1])
        return np.array([*self.log_l, np.log10(self.teff[0]) - log_teff_sun, hot[0] - log_teff_sun, hot[1]])


T1 = Domain()
T1_BOX = Domain(name="t1-box", log_l=(2.5, 3.7), hot=None)    # T1's box until 2026-12-02 (study 62's head was trained on it)
DOMAINS = {"t1": T1, "t1-box": T1_BOX}
DEFAULT = "t1"
NONE = "none"


def domain(name: str) -> Domain | None:
    """The version ``name`` (``DOMAINS``), or None for ``"none"`` (no cut). An empty name raises: say which cut."""
    if name == NONE:
        return None
    if not name:
        raise ValueError(f"name the selection (--domain): one of {sorted(DOMAINS)} or {NONE!r} (no cut); "
                         f"the default is {DEFAULT!r}")
    if name not in DOMAINS:
        raise ValueError(f"selection {name!r}: one of {sorted(DOMAINS)} or {NONE!r}")
    return DOMAINS[name]


def require_covered(selection: Domain | None, log_l_range, what: str) -> None:
    """Refuse a simulated population drawn over ℓ ``log_l_range`` that does not cover the cut's ℓ range (module
    docstring); ``what`` names the population in the message."""
    if selection is None:
        return
    lo, hi = (float(x) for x in log_l_range)
    if lo > selection.log_l[0] + 1e-9 or hi < selection.log_l[1] - 1e-9:
        raise ValueError(f"{what} draws ℓ over {lo:g}–{hi:g}, which does not cover the selection {selection.name!r} "
                         f"(ℓ {selection.log_l[0]:g}–{selection.log_l[1]:g}): regenerate its luminosity table over the "
                         f"cut's range, or name the selection it does cover")
