"""The December 2 star list refined on the cluster, where study 50's query and SFD are (T1.7; study 50).

* ``star-list-refine --query-file Q --map-dir M``: the query's ``.npz`` (relative paths under the project's folder of
  the results root, beside the runs) refined by ``stars.star_list.refine`` with SFD from ``M`` (dustmaps' layout);
  writes ``list.npz`` (the kept stars, every column and the refinement's) and ``summary.json`` (the counts, the median
  zero point, the share with DR3 epoch photometry).

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``query_file``      —           study 50's query.npz
``map_dir``         —           the dust maps (SFD read)
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A34, "The fit: temperature and extinction together"; PLAN
T1.7.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .registry import task


@task("star-list-refine")
def star_list_refine(ctx, query_file: str = "", map_dir: str = ""):
    """The refined list (module docstring)."""
    from ..stars.dust_prior import DustMaps
    from ..stars.star_list import refine
    if not query_file or not map_dir:
        raise ValueError("star-list-refine needs --query-file and --map-dir")
    base = Path(ctx.output_root).parent
    query_file, map_dir = (Path(p) if Path(p).is_absolute() else base / p for p in (query_file, map_dir))
    with np.load(query_file, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    out, summary = refine(z, DustMaps(map_dir).reader("sfd"))
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    tmp = ctx.output_dir / "list.tmp.npz"
    np.savez(tmp, **out)
    tmp.replace(ctx.output_dir / "list.npz")
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(summary, flush=True)
    return summary
