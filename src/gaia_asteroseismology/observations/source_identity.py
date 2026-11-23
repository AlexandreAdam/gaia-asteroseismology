"""Gaia DR3 → DR4 source identity: which DR4 source is each DR3 star, from DR4's ``dr3_neighbourhood`` table
(design/dr4_assumptions.md D1; the DR4 draft data model, §7.3).

DR4 keeps most source_ids, but not all: sources were merged, split or deleted, so a product keyed by DR3 source_id
(the December list, its dust priors, its infrared match) must be re-keyed before it is joined to DR4 data, never
joined on the old id by default. ``dr3_neighbourhood`` lists, for each DR4 source, the DR3 sources within 2″ of it
(DR4 positions moved back to J2016.0 by their proper motions), with their separation, G difference and DPAC's
``probable_match``:

    probable_match = (angular_distance < 60 mas) and (−0.25 ≤ G_DR4 − G_DR3 ≤ 0.35)

(asymmetric for the change of G's passband and zero point). It is a neighbourhood list, not a one-to-one match: a
source may have none, one or several. The mapping here keeps only unambiguous identities and never guesses:

==============  ==========================================================================================
status          a DR3 star is
==============  ==========================================================================================
``same``        one probable match, with the same source_id
``changed``     one probable match, with a different source_id
``ambiguous``   several probable matches (none chosen)
``conflict``    its one probable match is also the one probable match of another DR3 star (neither kept)
``none``        no probable match (gone, merged away, or moved beyond the criteria)
==============  ==========================================================================================

and ``rekey`` carries a DR3-keyed table onto DR4 source_ids, keeping the ``same`` and ``changed`` stars only, with the
counts of each status, so that the losses are reported, not silent.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``dr3_source_id``   —           a source's DR3 identifier
``source_id``       —           its DR4 identifier
``angular_distance``  —         separation between the DR3 and DR4 positions [mas]
``magnitude_difference``  —     G_DR4 − G_DR3 [mag]
``probable_match``  —           DPAC's flag (the criteria above)
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files"; the DR4 draft data
model (June 2026), §7.3 ``dr3_neighbourhood``.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

STATUSES = ("same", "changed", "ambiguous", "conflict", "none")
REQUIRED = ("source_id", "dr3_source_id", "probable_match")


def map_dr3_to_dr4(dr3_ids, neighbourhood: Mapping) -> dict:
    """For each DR3 source_id: its DR4 source_id (−1 unless ``same`` or ``changed``) and its status (module
    docstring), from the rows of ``dr3_neighbourhood`` (at least ``source_id``, ``dr3_source_id``,
    ``probable_match``). Returns {"dr4_source_id", "status", "counts"}."""
    missing = [c for c in REQUIRED if c not in neighbourhood]
    if missing:
        raise KeyError(f"dr3_neighbourhood lacks {missing}: the data model changed? (design/dr4_assumptions.md D1)")
    dr3_ids = np.asarray(dr3_ids, np.int64)
    probable = np.asarray(neighbourhood["probable_match"]).astype(bool)
    n_dr3 = np.asarray(neighbourhood["dr3_source_id"], np.int64)[probable]
    n_dr4 = np.asarray(neighbourhood["source_id"], np.int64)[probable]
    # how many probable matches each DR3 source has, and each DR4 source
    u3, c3 = np.unique(n_dr3, return_counts=True)
    u4, c4 = np.unique(n_dr4, return_counts=True)
    one3 = set(u3[c3 == 1].tolist())
    many3 = set(u3[c3 > 1].tolist())
    dr4_of = dict(zip(n_dr3.tolist(), n_dr4.tolist(), strict=True))      # meaningful where one3
    claims = dict(zip(u4.tolist(), c4.tolist(), strict=True))
    out_id = np.full(dr3_ids.size, -1, np.int64)
    status = np.empty(dr3_ids.size, dtype="<U9")
    for i, s in enumerate(dr3_ids.tolist()):
        if s in many3:
            status[i] = "ambiguous"
        elif s in one3:
            d = dr4_of[s]
            if claims[d] > 1:
                status[i] = "conflict"
            else:
                out_id[i] = d
                status[i] = "same" if d == s else "changed"
        else:
            status[i] = "none"
    counts = {k: int(np.sum(status == k)) for k in STATUSES}
    return {"dr4_source_id": out_id, "status": status, "counts": counts}


def rekey(table: Mapping, neighbourhood: Mapping, key: str = "source_id") -> tuple[dict, dict]:
    """A table keyed by DR3 source_id (column ``key``) carried onto DR4 source_ids: the rows whose star is ``same`` or
    ``changed``, their ``key`` replaced by the DR4 id and the old one kept as ``dr3_source_id``; with the counts of each
    status. Returns (table, counts)."""
    m = map_dr3_to_dr4(table[key], neighbourhood)
    keep = m["dr4_source_id"] >= 0
    out = {k: np.asarray(v)[keep] for k, v in table.items()}
    out["dr3_source_id"] = np.asarray(table[key], np.int64)[keep]
    out[key] = m["dr4_source_id"][keep]
    return out, m["counts"]
