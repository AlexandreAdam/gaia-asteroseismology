"""Gaia photometry in DR3's system for every pre-cut DR4 star, and a look at the stars DR3 did not have (study 105; the
runbook's D0, "New sources"; decided 2026-12-02).

The thermometer's G, BP, RP are DR3's (its relations' system; DR4's passbands refused, register B6, B7), joined by the
DR3 id to study 50's list. Two kinds of pre-cut star have none there: **B** (a DR3 match, not in the list: DR4 moved
them into the cuts) and **C** (no DR3 probable match: new in DR4, or a DR3 source split). This module gives them DR3's
system's magnitudes:

* ``dr3-photometry``: B's mean magnitudes read from the DR3 mirror by their DR3 ids (DR3's bulk files over pixel
  ranges, ``gaia_mirror``; or DR4's cell layout), task i the needed files i, i + N, …: ``dr3phot_<i>.npz``;
* ``dr3-neighbours``: C's every DR3 neighbour within 2″ (``Dr3Neighbourhood``'s rows, not only the probable match),
  task i over extract task i's cells: ``neighbours_<i>.npz``, to tell a split (a neighbour ESA did not match) from a new
  source (none);
* ``photometry-bridge``: the photometry file the thermometer reads. A from the list, B from ``dr3-photometry``, C
  **bridged**: on the stars with both (A and B), the offset of each band,

      Δ_b(G, c) = median over the bin (m_b^DR3 − m_b^DR4),   σ_b(G, c) = 1.4826 MAD over the bin,

  in bins of DR4's G and BP − RP (``G_EDGES``, ``COLOUR_EDGES``; at least ``MIN_PER_BIN`` stars, else the band's overall
  value), and for C m_b = m_b^DR4 + Δ_b with the error σ_b added in quadrature to the band's floor. Writes
  ``photometry.npz`` (DR4 source_id, the three magnitudes and errors, ``origin``: 1 list, 2 DR3 read, 3 bridged, 0
  none), ``bridge.npz`` (the offsets and scatters), ``new_sources.npz`` (C with its neighbours' count, the nearest's
  separation and G difference) and ``summary.json``.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``offset``          Δ_b         DR3's magnitude less DR4's in band b, a bin's median [mag]
``scatter``         σ_b         1.4826 times the bin's median absolute deviation [mag]
``origin``          —           1 study 50's list, 2 read from DR3, 3 bridged from DR4, 0 none
==================  ==========  ===============================================================

Reference: the lab notebook (notes/lab_notebook), Chapter A34, "Luminosities and temperatures: the design";
design/dr4_runbook.md, D0.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .registry import task

BANDS = ("phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag")
FLOOR = {"phot_g_mean_mag": 0.003, "phot_bp_mean_mag": 0.005, "phot_rp_mean_mag": 0.005}   # the thermometer's
G_EDGES = (7.5, 8.5, 9.5, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5)
COLOUR_EDGES = (0.85, 1.1, 1.3, 1.5, 1.8, 2.2, 2.8, 3.6, 10.0)
MIN_PER_BIN = 50
NEIGHBOUR_COLUMNS = ("source_id", "dr3_source_id", "angular_distance", "magnitude_difference", "probable_match")
ORIGIN = {"none": 0, "list": 1, "dr3": 2, "bridged": 3}
POSITION_MATCH_MAS = 1000.0   # the nearest DR3 neighbour within this, for stars ESA's rule left unmatched (2026-12-02:
                              # 7 010 of 7 012, median 0.32 mas away, |ΔG| ~ 0.4 mag: the same stars, their mean G changed)
DR3_MATCH = {"none": 0, "probable": 1, "position": 2}


def read_bridge(path) -> dict:
    """``bridge.npz`` back into ``fit_bridge``'s form (per band: offset, scatter, count)."""
    with np.load(path, allow_pickle=False) as f:
        return {b: {k: np.asarray(f[f"{b}_{k}"]) for k in ("offset", "scatter", "count")} for b in BANDS}


def identity_columns(pre: dict, photometry: dict, bridge: dict, new: dict) -> dict:
    """Per pre-cut star (in ``pre``'s order): ``dr3_source_id`` (ESA's probable match, else the nearest DR3 neighbour
    within ``POSITION_MATCH_MAS``), ``dr3_match`` (``DR3_MATCH``), ``dr3_separation_mas`` (the position match's, NaN
    otherwise) and ``g_change_dr3`` = |G_DR3 − G_DR4 − Δ_G| [mag] (Δ_G the bridge's offset at the star's G and colour;
    for a position match |ΔG| of the neighbourhood table): the change of the mean G between the releases, beyond the
    systems' offset (large-amplitude variability). NaN where there is no DR3 counterpart."""
    sid = np.asarray(pre["source_id"], np.int64)
    d3 = np.asarray(pre["dr3_source_id"], np.int64).copy()
    match = np.where(d3 >= 0, DR3_MATCH["probable"], DR3_MATCH["none"])
    sep = np.full(sid.size, np.nan)
    change = np.full(sid.size, np.nan)
    psid = np.asarray(photometry["source_id"], np.int64)
    order = np.argsort(psid)
    pos = np.clip(np.searchsorted(psid[order], sid), 0, max(psid.size - 1, 0))
    hit = psid[order][pos] == sid if psid.size else np.zeros(sid.size, bool)
    j = order[pos]
    origin = np.where(hit, np.asarray(photometry["origin"])[j], ORIGIN["none"])
    measured = hit & np.isin(origin, (ORIGIN["list"], ORIGIN["dr3"]))
    if measured.any():
        bridged, _ = apply_bridge({k: np.asarray(pre[k], float)[measured] for k in (*BANDS, "bp_rp")}, bridge)
        g3 = np.asarray(photometry["phot_g_mean_mag"], float)[j[measured]]
        change[measured] = np.abs(g3 - bridged["phot_g_mean_mag"])
    nsid = np.asarray(new.get("source_id", np.zeros(0)), np.int64)
    if nsid.size:
        no = np.argsort(nsid)
        npos = np.clip(np.searchsorted(nsid[no], sid), 0, nsid.size - 1)
        nh = (nsid[no][npos] == sid) & (d3 < 0)
        k = no[npos]
        near = np.asarray(new["nearest_separation"], float)[k]
        ok = nh & (np.asarray(new["neighbours"])[k] > 0) & (near <= POSITION_MATCH_MAS)
        d3[ok] = np.asarray(new["nearest_dr3_id"], np.int64)[k[ok]]
        match[ok] = DR3_MATCH["position"]
        sep[ok] = near[ok]
        change[ok] = np.abs(np.asarray(new["nearest_magnitude_difference"], float)[k[ok]])
    return {"dr3_source_id": d3, "dr3_match": match, "dr3_separation_mas": sep, "g_change_dr3": change}


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def _load(ctx, p, keys=None) -> dict:
    with np.load(_path(ctx, p), allow_pickle=False) as f:
        return {k: f[k] for k in (keys or f.files)}


def _save(path: Path, arrays: dict) -> None:
    part = path.with_name(path.stem + ".part.npz")
    np.savez(part, **{k: np.asarray(v) for k, v in arrays.items()})
    part.replace(path)


def missing_from_list(precut: dict, listed: np.ndarray) -> np.ndarray:
    """B's DR3 ids: the pre-cut stars' DR3 matches that study 50's list does not hold (sorted, unique)."""
    d = np.asarray(precut["dr3_source_id"], np.int64)
    return np.setdiff1d(np.unique(d[d >= 0]), np.asarray(listed, np.int64))


@task("dr3-photometry")
def dr3_photometry(ctx, sources: str = "", list_file: str = "", dr3_source: str = "", level: int = 8):
    """B's DR3 mean magnitudes from the DR3 mirror (module docstring)."""
    from ..observations import gaia_mirror as gm
    if not sources or not list_file or not dr3_source:
        raise ValueError("dr3-photometry needs --sources, --list-file and --dr3-source")
    out = ctx.output_dir
    summary_path = out / f"dr3phot_summary_{ctx.index:04d}.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    wanted = missing_from_list(_load(ctx, sources, ["dr3_source_id"]), _load(ctx, list_file, ["source_id"])["source_id"])
    columns = ["source_id", *BANDS]
    parts = []
    if gm.partitioned(dr3_source):
        units = gm.regions(dr3_source)[ctx.index::ctx.count]
        for cell in units:
            parts.append(gm.read_region(dr3_source, cell, columns, wanted))
    else:
        files = gm.files(dr3_source)
        ranges = [gm.healpix_range(f, level) for f in files]
        needed = [f for f, (lo, hi) in zip(files, ranges, strict=True)
                  if np.any((wanted >= lo) & (wanted < hi))]
        units = needed[ctx.index::ctx.count]
        for f in units:
            t = gm.read_table(f, columns)
            parts.append(gm.take(t, np.isin(np.asarray(t["source_id"], np.int64), wanted)))
    parts = [p for p in parts if len(p.get("source_id", ()))]
    rows = {c: np.concatenate([np.asarray(p[c]) for p in parts]) for c in columns} if parts else \
        {c: np.zeros(0) for c in columns}
    out.mkdir(parents=True, exist_ok=True)
    _save(out / f"dr3phot_{ctx.index:04d}.npz", rows)
    counts = {"wanted": int(wanted.size), "units": len(units), "found": int(len(rows["source_id"]))}
    summary_path.write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts), flush=True)
    return counts


@task("dr3-neighbours")
def dr3_neighbours(ctx, gaia_source: str = "", neighbourhood: str = "", from_stage: str = ""):
    """C's every DR3 neighbour within 2″, over extract task i's cells (module docstring)."""
    from ..observations import gaia_mirror as gm
    from .dr4_mirror import _tables
    if not gaia_source or not neighbourhood or not from_stage:
        raise ValueError("dr3-neighbours needs --gaia-source, --neighbourhood and --from-stage")
    out = ctx.output_dir
    summary_path = out / f"neighbours_summary_{ctx.index:04d}.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    stage = _path(ctx, from_stage)
    done = json.loads((stage / f"summary_{ctx.index:04d}.json").read_text())
    with np.load(stage / f"rows_{ctx.index:04d}.npz", allow_pickle=False) as f:
        keep = np.asarray(f["precut"], bool) & (np.asarray(f["dr3_source_id"], np.int64) < 0)
        new = np.asarray(f["source_id"], np.int64)[keep]
    cells = gm.regions(_tables(gaia_source)[0])[ctx.index::ctx.count]
    if len(cells) != done.get("files", len(cells)):
        raise ValueError(f"task {ctx.index}: {len(cells)} cells here, {done['files']} in the extract")
    nb = _tables(neighbourhood)
    parts = [gm.read_region(nb, c, NEIGHBOUR_COLUMNS, new) for c in cells] if new.size else []
    parts = [p for p in parts if len(p.get("source_id", ()))]
    rows = {c: np.concatenate([np.asarray(p[c]) for p in parts]) for c in NEIGHBOUR_COLUMNS} if parts else \
        {c: np.zeros(0) for c in NEIGHBOUR_COLUMNS}
    out.mkdir(parents=True, exist_ok=True)
    _save(out / f"neighbours_{ctx.index:04d}.npz", {"new": new, **rows})
    counts = {"new": int(new.size), "with_neighbour": int(np.unique(np.asarray(rows["source_id"], np.int64)).size),
              "rows": int(len(rows["source_id"]))}
    summary_path.write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts), flush=True)
    return counts


def _bin(g, c) -> np.ndarray:
    gi = np.clip(np.searchsorted(G_EDGES, g, side="right") - 1, 0, len(G_EDGES) - 2)
    ci = np.clip(np.searchsorted(COLOUR_EDGES, c, side="right") - 1, 0, len(COLOUR_EDGES) - 2)
    return gi * (len(COLOUR_EDGES) - 1) + ci


def fit_bridge(dr4: dict, dr3: dict) -> dict:
    """Each band's offset and scatter by (G, BP − RP) bin on the stars with both systems (module docstring): per band
    ``offset``, ``scatter``, ``count`` over the bins (flattened, G major), and the band's overall values."""
    g, c = np.asarray(dr4["phot_g_mean_mag"], float), np.asarray(dr4["bp_rp"], float)
    b = _bin(g, c)
    n_bins = (len(G_EDGES) - 1) * (len(COLOUR_EDGES) - 1)
    out = {}
    for band in BANDS:
        d = np.asarray(dr3[band], float) - np.asarray(dr4[band], float)
        ok = np.isfinite(d) & np.isfinite(g) & np.isfinite(c)
        overall = float(np.median(d[ok])) if ok.any() else 0.0
        spread = float(1.4826 * np.median(np.abs(d[ok] - overall))) if ok.any() else np.nan
        off, sc, cnt = np.full(n_bins, overall), np.full(n_bins, spread), np.zeros(n_bins, int)
        for k in range(n_bins):
            sel = ok & (b == k)
            cnt[k] = int(sel.sum())
            if cnt[k] >= MIN_PER_BIN:
                off[k] = float(np.median(d[sel]))
                sc[k] = float(1.4826 * np.median(np.abs(d[sel] - off[k])))
        out[band] = {"offset": off, "scatter": sc, "count": cnt, "overall": overall, "overall_scatter": spread}
    return out


def apply_bridge(dr4: dict, bridge: dict) -> tuple[dict, dict]:
    """DR3-system magnitudes and errors from DR4's (module docstring)."""
    b = _bin(np.asarray(dr4["phot_g_mean_mag"], float), np.asarray(dr4["bp_rp"], float))
    mags, errs = {}, {}
    for band in BANDS:
        mags[band] = np.asarray(dr4[band], float) + bridge[band]["offset"][b]
        errs[band] = np.hypot(FLOOR[band], bridge[band]["scatter"][b])
    return mags, errs


@task("photometry-bridge")
def photometry_bridge(ctx, sources: str = "", list_file: str = "", dr3_stage: str = "", dr3_count: int = 0,
                      neighbours_stage: str = "", neighbours_count: int = 0):
    """The thermometer's photometry for every pre-cut star, the bridge and the new sources (module docstring)."""
    if not sources or not list_file or not dr3_stage or dr3_count < 1:
        raise ValueError("photometry-bridge needs --sources, --list-file, --dr3-stage and --dr3-count")
    pre = _load(ctx, sources)
    sid = np.asarray(pre["source_id"], np.int64)
    d3 = np.asarray(pre["dr3_source_id"], np.int64)
    n = sid.size
    listed = _load(ctx, list_file, ["source_id", *BANDS])
    stage = Path(ctx.output_root) / dr3_stage
    read = []
    for i in range(dr3_count):
        if not (stage / f"dr3phot_summary_{i:04d}.json").exists():
            raise FileNotFoundError(f"{stage}: dr3-photometry task {i} not done")
        with np.load(stage / f"dr3phot_{i:04d}.npz", allow_pickle=False) as f:
            read.append({k: f[k] for k in f.files})
    read = {k: np.concatenate([np.asarray(p[k]) for p in read]) for k in read[0]}
    mags = {b: np.full(n, np.nan) for b in BANDS}
    origin = np.zeros(n, int)
    for table, code in ((listed, ORIGIN["list"]), (read, ORIGIN["dr3"])):
        ref = np.asarray(table["source_id"], np.int64)
        order = np.argsort(ref)
        pos = np.clip(np.searchsorted(ref[order], d3), 0, max(ref.size - 1, 0))
        hit = (d3 >= 0) & (origin == 0) & (ref[order][pos] == d3) if ref.size else np.zeros(n, bool)
        for b in BANDS:
            mags[b][hit] = np.asarray(table[b], float)[order][pos[hit]]
        origin[hit] = code
    errs = {b: np.where(origin > 0, FLOOR[b], np.nan) for b in BANDS}
    both = origin > 0
    bridge = fit_bridge({k: np.asarray(pre[k])[both] for k in (*BANDS, "bp_rp")}, {b: mags[b][both] for b in BANDS})
    todo = origin == 0
    bm, be = apply_bridge({k: np.asarray(pre[k])[todo] for k in (*BANDS, "bp_rp")}, bridge)
    for b in BANDS:
        mags[b][todo], errs[b][todo] = bm[b], be[b]
    origin[todo & np.isfinite(mags["phot_g_mean_mag"])] = ORIGIN["bridged"]
    out = ctx.output_dir
    out.mkdir(parents=True, exist_ok=True)
    _save(out / "photometry.npz", {"source_id": sid, **mags, **{f"{b}_error": errs[b] for b in BANDS},
                                   "origin": origin})
    _save(out / "bridge.npz", {"g_edges": np.array(G_EDGES), "colour_edges": np.array(COLOUR_EDGES),
                               **{f"{b}_{k}": np.asarray(v[k]) for b, v in bridge.items()
                                  for k in ("offset", "scatter", "count")}})
    summary = {"stars": n, "origin": {k: int(np.sum(origin == v)) for k, v in ORIGIN.items()},
               "dr3_read": int(len(read["source_id"])),
               "bridge": {b: {"overall": v["overall"], "overall_scatter": v["overall_scatter"],
                              "bins_fitted": int(np.sum(v["count"] >= MIN_PER_BIN))} for b, v in bridge.items()}}
    if neighbours_stage and neighbours_count:
        summary["new_sources"] = _new_sources(ctx, Path(ctx.output_root) / neighbours_stage, neighbours_count, pre)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return {"stars": n, **summary["origin"]}


def _new_sources(ctx, stage: Path, count: int, pre: dict) -> dict:
    """C's neighbours merged (module docstring): ``new_sources.npz`` and the counts (split: a DR3 neighbour within 2″
    that ESA did not match; new: none)."""
    news, rows = [], []
    for i in range(count):
        if not (stage / f"neighbours_summary_{i:04d}.json").exists():
            raise FileNotFoundError(f"{stage}: dr3-neighbours task {i} not done")
        with np.load(stage / f"neighbours_{i:04d}.npz", allow_pickle=False) as f:
            news.append(np.asarray(f["new"], np.int64))
            rows.append({k: f[k] for k in NEIGHBOUR_COLUMNS})
    new = np.unique(np.concatenate(news)) if news else np.zeros(0, np.int64)
    r = {k: np.concatenate([np.asarray(x[k]) for x in rows]) for k in NEIGHBOUR_COLUMNS} if rows else {}
    rs = np.asarray(r.get("source_id", np.zeros(0)), np.int64)
    count_n = np.zeros(new.size, int)
    nearest, dmag, nearest_id = np.full(new.size, np.nan), np.full(new.size, np.nan), np.full(new.size, -1, np.int64)
    if rs.size:
        order = np.lexsort((np.asarray(r["angular_distance"], float), rs))
        rs_o = rs[order]
        first = np.r_[True, rs_o[1:] != rs_o[:-1]]
        ids, counts = np.unique(rs_o, return_counts=True)
        k = np.searchsorted(new, ids)
        count_n[k] = counts
        nearest[k] = np.asarray(r["angular_distance"], float)[order][first]
        dmag[k] = np.asarray(r["magnitude_difference"], float)[order][first]
        nearest_id[k] = np.asarray(r["dr3_source_id"], np.int64)[order][first]
    sid = np.asarray(pre["source_id"], np.int64)
    pos = np.searchsorted(sid, new)
    g = np.asarray(pre["phot_g_mean_mag"], float)[np.clip(pos, 0, max(sid.size - 1, 0))] if sid.size else np.zeros(0)
    _save(ctx.output_dir / "new_sources.npz", {"source_id": new, "neighbours": count_n, "nearest_separation": nearest,
                                               "nearest_magnitude_difference": dmag, "nearest_dr3_id": nearest_id,
                                               "phot_g_mean_mag": g})
    return {"stars": int(new.size), "split": int(np.sum(count_n > 0)), "new": int(np.sum(count_n == 0))}
