"""T1's domain: the selection of stars on observables, the same for simulated and real stars (T1.1; lab notebook A30).

The first paper measures the seismic scaling relations of small-amplitude luminous giants. Its stars are selected on
quantities computed from the data alone, so that the selection can be applied to simulated stars exactly as to real
ones:

    S = { 10^{l_lo} ≤ L ≤ 10^{l_hi},  T_lo ≤ T_eff ≤ T_hi,  G_lo ≤ G ≤ G_hi,  n_G ≥ n_min,  ŝ_G ≤ s_max },

with n_G the number of G rows and ŝ_G the star's own scale in G, the robust per-star mixture fit of the encoder's inputs
(``input_mixture.fit_band``: the rows' spread less their noise, outliers discounted), an estimate of the signal's rms A.
A selection on the data x alone leaves each star's posterior unchanged, p(θ | x, x ∈ S) = p(θ | x); it enters only the
population fit, through p(S | θ, star), which simulated stars give by injection.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``log_l``           l_lo, l_hi  range of log₁₀ L/L☉
``teff``            T_lo, T_hi  range of T_eff [K]
``g``               G_lo, G_hi  range of the mean G magnitude
``min_rows``        n_min       fewest G rows
``max_scale``       s_max       largest ŝ_G [relative flux]
``scale``           ŝ_G         the star's robust scale in G
``DOMAINS``         —           the domains by name, for tasks' options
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

    log_l: tuple = (2.5, 3.7)
    teff: tuple = (3300.0, 5200.0)
    g: tuple = (8.0, 13.0)
    min_rows: int = 30
    max_scale: float = 0.1


T1 = Domain()
DOMAINS = {"t1": T1}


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
            & (obs["Teff"] >= domain.teff[0]) & (obs["Teff"] <= domain.teff[1])
            & (obs["G"] >= domain.g[0]) & (obs["G"] <= domain.g[1])
            & (obs["n_g"] >= domain.min_rows) & (obs["scale"] <= domain.max_scale))


def select(stars, domain: Domain = T1) -> list:
    """The stars in the domain."""
    keep = in_domain(observables(stars), domain)
    return [s for s, k in zip(stars, keep, strict=True) if k]
