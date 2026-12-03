"""T1's domain: the selection of stars on observables, the same for simulated and real stars (T1.1; lab notebook A30).

The first paper measures the seismic scaling relations of small-amplitude luminous giants. Its stars are selected on
quantities computed from the data alone, so that the selection can be applied to simulated stars exactly as to real
ones:

    S = { 10^{l_lo} ≤ L ≤ 10^{l_hi},  T_lo ≤ T_eff ≤ min(T_hi, T_hot(ℓ)),  G_lo ≤ G ≤ G_hi,  n_G ≥ n_min,  ŝ_G ≤ s_max },

    log₁₀ T_hot(ℓ) = t_h + k (ℓ − l_lo),   ℓ = log₁₀ L/L☉,

with n_G the number of G rows and ŝ_G the star's own scale in G, the robust per-star mixture fit of the encoder's inputs
(``input_mixture.fit_band``: the rows' spread less their noise, outliers discounted), an estimate of the signal's rms A. **T1 is a band along the red giant branch** (adopted 2026-12-02; the DR4 book's dr29):
ℓ in [2.0, 3.4] (above the red clump, up to the branch's tip; the top raised from 3.2 on 2026-12-03, where a star's
S/N reaches 1), T_eff ≥ 3300 K and T_eff below the hot edge T_hot, 300 K hotter than the branch's ridge in MIST at
[Fe/H] ~ N(−0.2, 0.3) (fitted on ℓ 2.0–3.2; 420 K at 3.3): 4789 K at ℓ = 2.0 to 3681 K at 3.4 (t_h = 3.6802,
k = −0.0816 dex per dex). Its phases by MIST: the DR4 book's dr29 (the box before it, ``T1_BOX``: ℓ 2.5–3.7,
3300–5200 K, held 57 % RGB, 19 % early AGB, 17 % core-helium burners, 7 % thermally pulsing AGB).
A selection on the data x alone leaves each star's posterior unchanged, p(θ | x, x ∈ S) = p(θ | x); it enters only the
population fit, through p(S | θ, star), which simulated stars give by injection.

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
``scale``           ŝ_G         the star's robust scale in G
``DOMAINS``         —           the domains by name, for tasks' options ("t1"; "t1-box", the box before 2026-12-02)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A30, "T1's domain"; the model and the code (notes/model),
Chapter B7, "The training data".
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .input_mixture import fit_band
from .stream import CONTEXT, VALUE_FEATURES, pack


@dataclass(frozen=True)
class Domain:
    """The cuts of T1's domain (module docstring)."""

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
        """Inside the domain in (ℓ, T_eff) [K] (module docstring)."""
        ll, t = np.asarray(log_l, float), np.asarray(teff, float)
        with np.errstate(invalid="ignore"):
            return (ll >= self.log_l[0]) & (ll <= self.log_l[1]) & (t >= self.teff[0]) & (t <= self.hot_edge(ll))

    def selection_box(self, log_teff_sun: float) -> np.ndarray:
        """The cut as the population fit's selection (``exponent_fit.Survey.box``): (l_lo, l_hi, τ_lo, τ_hi at l_lo,
        slope), τ = log₁₀ T_eff − ``log_teff_sun``."""
        hot = (np.log10(self.teff[1]), 0.0) if self.hot is None else (min(self.hot[0], np.log10(self.teff[1])),
                                                                       self.hot[1])
        return np.array([*self.log_l, np.log10(self.teff[0]) - log_teff_sun, hot[0] - log_teff_sun, hot[1]])


T1 = Domain()
T1_BOX = Domain(log_l=(2.5, 3.7), hot=None)      # T1's box until 2026-12-02 (study 62's head was trained on it)
DOMAINS = {"t1": T1, "t1-box": T1_BOX}


@jax.jit
def _g_scales(values, mask):
    col = {k: i for i, k in enumerate(VALUE_FEATURES)}
    rows = mask & (values[:, :, col["band_G"]] > 0.5)

    def one(v, r):
        _, scale, _ = fit_band(v[:, col["y"]], jnp.maximum(v[:, col["sigma"]], 1e-12), r)
        return scale

    return jax.vmap(one)(values, rows), jnp.sum(rows, axis=1)


def observables(stars, batch: int = 256) -> dict:
    """Each star's (``StarTokens``) L, T_eff, G, number of G rows and robust G scale ŝ_G, as arrays."""
    scale, n_g = [], []
    for start in range(0, len(stars), batch):
        b = pack(stars[start:start + batch])
        s, n = _g_scales(jnp.asarray(b["values"], jnp.float64), jnp.asarray(b["mask"]))
        scale.append(np.asarray(s))
        n_g.append(np.asarray(n))
    context = np.stack([s.context for s in stars]) if stars else np.zeros((0, len(CONTEXT)))
    return {"L": context[:, CONTEXT.index("L")], "Teff": context[:, CONTEXT.index("Teff")],
            "G": context[:, CONTEXT.index("G")], "n_g": np.concatenate(n_g) if n_g else np.zeros(0, int),
            "scale": np.concatenate(scale) if scale else np.zeros(0)}


def in_domain(obs: dict, domain: Domain = T1) -> np.ndarray:
    """Which stars, given their ``observables``, are in the domain (module docstring)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_l = np.log10(obs["L"])
    return ((log_l >= domain.log_l[0]) & (log_l <= domain.log_l[1])
            & (obs["Teff"] >= domain.teff[0]) & (obs["Teff"] <= domain.hot_edge(log_l))
            & (obs["G"] >= domain.g[0]) & (obs["G"] <= domain.g[1])
            & (obs["n_g"] >= domain.min_rows) & (obs["scale"] <= domain.max_scale))


def select(stars, domain: Domain = T1) -> list:
    """The stars in the domain."""
    keep = in_domain(observables(stars), domain)
    return [s for s, k in zip(stars, keep, strict=True) if k]
