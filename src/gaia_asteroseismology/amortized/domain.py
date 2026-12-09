"""T1's selection on a star's tokens: the light-curve observables the cut reads (n_G, ŝ_G), and the cut applied to
simulated stars (T1.1; lab notebook A30). The cut itself, its versions and its default live in ``stars.selection``
(design/single_source_of_truth.md, R6); this module only measures what it needs from the tokens:

    n_G = Σ_i [row i is in G],   ŝ_G = the robust per-star scale of the G rows (``input_mixture.fit_band``),

and keeps the stars inside, S as ``stars.selection`` defines it.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``n_g``             n_G         the number of G rows
``scale``           ŝ_G         the star's robust scale in G [relative flux]
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A30, "T1's domain"; the model and the code (notes/model),
Chapter B7, "The training data".
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..stars.selection import T1, Domain
from .input_mixture import fit_band
from .stream import CONTEXT, VALUE_FEATURES, pack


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
    return (domain.inside(log_l, obs["Teff"]) & domain.in_g(obs["G"])
            & (obs["n_g"] >= domain.min_rows) & (obs["scale"] <= domain.max_scale))


def select(stars, domain: Domain = T1) -> list:
    """The stars in the domain."""
    keep = in_domain(observables(stars), domain)
    return [s for s, k in zip(stars, keep, strict=True) if k]
