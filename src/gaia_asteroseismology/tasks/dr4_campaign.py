"""The DR4 campaign's own steps: the list's DR4 identities and pre-cut, and the per-star stage's pilot (T1.18; audit D6;
study 82).

* ``dr4-list --list-file L --rows R --zero-point Z``: the December list L (study 50's ``list.npz``: DR3 source_ids,
  each star's SFD column ``a0_sfd``) and its DR4 rows R (study 81's ``list_rows.npz``: one row per DR3 star and DR4
  neighbour, ``dr3_neighbourhood``'s columns beside DR4's ``gaia_source`` and ``astrophysical_parameters``). Each
  listed star's unambiguous DR4 row (``source_identity.dr4_table_of``), keyed by its DR4 source_id, its ``a0_sfd``
  carried by its DR3 id; then the DR4 pre-cut (``stars.star_list.precut_dr4``: T1's G range and study 50's
  luminosity bound with DR4's parallax and the stated zero point Z [mas]). Writes ``sources.npz`` (every identified
  star), ``precut.npz`` (the kept ones, with ``m_g_bright``: the stars whose epochs are fetched, and the sources of
  ``epochs-to-clean``, ``dust-prior`` and ``metallicity-validation``), ``identity.npz`` (every listed star, its DR4 id or
  −1, its status) and ``summary.json`` (the counts at each step).

* ``pilot-select --clean D --batches K --instrument I``: the stage's pilot (decided 2026-11-28: the grid, at ~5
  A100-minutes a star, cannot cover T1's ~10⁵ stars before the NPE method), stars of the clean files ``D/clean_<k>.h5``
  (k < K; ``epoch_files.clean_file_of``) stratified in G epochs and S/N. Each star with G in T1's range and at least ``min_rows`` G
  rows gets, from its G rows in relative flux, the robust excess scale and S/N,

      ŝ = √max(0, (1.4826 MAD y)² − v),   v = median v_k,   S/N = ŝ / √v,

  v_k each row's noise under the star's instrument (I, ``InstrumentFit.instrument_for``, its ``noise_variance``:
  σ_k² + j² with the fitted jitter j, the calibrated scale or noise curve where I has one); ŝ stands in for T1's ŝ_G (the encoder's mixture fit), cut at
  ``max_scale``. The cells are (number of G epochs, S/N) (lab notebook A62: the sampling decides what a star can tell;
  WP12): ``epoch_strata``' edges (sparse < 55, typical 55–94, rich ≥ 95) by ``strata``' (study 55's five), ordered
  epoch-major as study 70 v2's; ``cell_counts`` stars drawn in each (125 sparse and typical, 150 rich: the rich
  oversampled), all of a cell that has fewer. ``epoch_strata`` empty: the S/N strata alone. With ``source_ids`` (named
  stars, study 127's calibration set) only those are eligible, and all of them are taken. Writes ``pilot.h5`` (their light curves, one clean file: ``hdf5_files.gather_stars``), ``pilot.npz``
  (source_id, S/N, ŝ, stratum), ``candidates.npz`` (every star whose ŝ was measured, the ``max_scale`` rejects included:
  source_id, G, BP − RP, G epochs, ŝ, S/N, its cell, −1 for a reject or outside the strata, ``over_scale``, ``drawn``;
  the pilot's cells against what DR4 offers) and ``summary.json`` (eligible and drawn per stratum). One job; it reads
  the K files once.

Symbols
-------
==================  ==========  ===============================================================
code                math        meaning
==================  ==========  ===============================================================
``zero_point``      ZP          the parallax zero point stated for the pre-cut [mas]
``scale``           ŝ           a star's robust excess scale in G [relative flux]
``snr``             S/N         ŝ over the noise per epoch
``v``               v           the noise variance per epoch, reported and jitter
``strata``          —           the S/N strata's edges
``epoch_strata``    —           the edges of the number of G epochs
``cell_counts``     —           stars drawn per (epoch, S/N) cell, epoch-major
==================  ==========  ===============================================================

Reference: the model and the code (notes/model), Chapter B1, "Light curves, sources and files"; PLAN T1.18.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..stars.selection import DEFAULT, T1
from ..stars.selection import domain as selection_of
from ..validation.held_out_sky import HELD_OUT
from .registry import task

STRATA = "0,0.1,0.3,1,3,1e9"            # study 55's S/N strata
EPOCH_STRATA = "0,55,95,1e9"             # G epochs: sparse, typical, rich (study 70 v2, A62)
CELL_COUNTS = ",".join(["125"] * 10 + ["150"] * 5)   # epoch-major: 2000 stars, the rich oversampled


def _path(ctx, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else Path(ctx.output_root).parent / p


def _save(path: Path, arrays: dict) -> None:
    part = path.with_name(path.stem + ".part.npz")
    np.savez(part, **arrays)
    part.replace(path)


@task("dr4-list")
def dr4_list(ctx, list_file: str = "", rows: str = "", zero_point: str = ""):
    """The list's DR4 identities and pre-cut (module docstring)."""
    from ..observations.source_identity import dr4_table_of
    from ..stars.star_list import precut_dr4
    if not list_file or not rows or zero_point == "":
        raise ValueError("dr4-list needs --list-file, --rows and --zero-point (stated, never assumed: register C2)")
    with np.load(_path(ctx, list_file), allow_pickle=False) as f:
        dr3_ids, a0 = np.asarray(f["source_id"], np.int64), np.asarray(f["a0_sfd"], float)
    with np.load(_path(ctx, rows), allow_pickle=False) as f:
        joined = {k: f[k] for k in f.files}
    table, identity = dr4_table_of(dr3_ids, joined)
    order = np.argsort(dr3_ids)
    table["a0_sfd"] = a0[order[np.searchsorted(dr3_ids[order], table["dr3_source_id"])]]
    keep, reasons, m = precut_dr4(table, table["a0_sfd"], float(zero_point))
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    _save(ctx.output_dir / "sources.npz", table)
    _save(ctx.output_dir / "precut.npz", {**{k: v[keep] for k, v in table.items()}, "m_g_bright": m[keep]})
    _save(ctx.output_dir / "identity.npz", {k: v for k, v in identity.items() if k != "counts"})
    summary = {"listed": int(dr3_ids.size), "rows": int(joined["source_id"].size), "identity": identity["counts"],
               "identified": int(table["source_id"].size), "precut": reasons, "zero_point": float(zero_point)}
    (ctx.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return {"identified": summary["identified"], "kept": reasons["kept"]}


def excess_scale(y, variance) -> tuple[float, float]:
    """(ŝ, S/N) of one star's G rows in relative flux (module docstring); ``variance``: each row's noise, the star's
    ``InstrumentModel.noise_variance`` (design/single_source_of_truth.md, R3)."""
    y = np.asarray(y, float)
    v = float(np.median(variance))
    r = 1.4826 * float(np.median(np.abs(y - np.median(y))))
    s = float(np.sqrt(max(r * r - v, 0.0)))
    return s, s / np.sqrt(v)


def pilot_cells(snr, n_g, edges, epoch_edges) -> np.ndarray:
    """Each star's cell (module docstring): epoch stratum × number of S/N strata + S/N stratum; −1 outside the edges."""
    edges, epoch_edges = np.asarray(edges, float), np.asarray(epoch_edges, float)
    s_bin = np.searchsorted(edges, np.asarray(snr, float), side="right") - 1
    e_bin = np.searchsorted(epoch_edges, np.asarray(n_g, float), side="right") - 1
    ok = (s_bin >= 0) & (s_bin < edges.size - 1) & (e_bin >= 0) & (e_bin < epoch_edges.size - 1)
    return np.where(ok, e_bin * (edges.size - 1) + s_bin, -1)


@task("pilot-select")
def pilot_select(ctx, clean: str = "", batches: int = 0, instrument: str = "", strata: str = STRATA,
                 epoch_strata: str = EPOCH_STRATA, cell_counts: str = CELL_COUNTS, max_scale: float = T1.max_scale,
                 min_rows: int = T1.min_rows, seed: int = 0, thermometer: str = "", hold_out_sky: str = HELD_OUT,
                 source_ids: str = "", domain: str = DEFAULT):
    """The stage's pilot (module docstring). ``source_ids`` (a comma list; study 127's named stars): only those stars
    are eligible, the others skipped unread (counted ``not_listed``), and every eligible one is taken, whatever
    ``cell_counts`` says. ``hold_out_sky`` (DR4's held-out sky by default, ``held_out_sky.HELD_OUT``;
    Alexandre, 2026-12-03; ``none`` takes every star, the unveil's own pilot): its stars are skipped before anything is measured on them (counted ``held_out``), so the
    pilot fits none of them and nothing of theirs is written. With ``thermometer`` (``thermometer-summary``'s ``thermometer.npz``;
    decided 2026-12-02), only stars the thermometer fitted (status 0) inside ``domain``'s (ℓ, T_eff) cut are eligible
    (``stars.selection.domain``: ``t1``, the band, by default; ``t1-box``; ``none``, no cut in (ℓ, T_eff); an empty name
    raises); the others counted (``no_thermometer``, ``outside_box``). The selection's name is recorded."""
    box = None
    selection = selection_of(domain)
    if thermometer:
        with np.load(_path(ctx, thermometer), allow_pickle=False) as f:
            th_sid, th_status = np.asarray(f["source_id"], np.int64), np.asarray(f["status"])
            th_ell, th_teff = np.asarray(f["ell"], float), 10 ** np.asarray(f["tau"], float)
        fitted_ok = th_status == 0
        inside = fitted_ok & (selection.inside(th_ell, th_teff) if selection is not None else True)
        box = {"fitted": set(th_sid[fitted_ok].tolist()), "inside": set(th_sid[inside].tolist())}
    from ..observations.hdf5_files import gather_stars, read_lightcurves, write_clean
    from ..star_inference.instrument_fit import InstrumentFit
    from .epoch_files import clean_file_of
    if not clean or batches <= 0 or not instrument:
        raise ValueError("pilot-select needs --clean, --batches and --instrument")
    edges = np.array([float(x) for x in strata.split(",")])
    e_edges = np.array([float(x) for x in epoch_strata.split(",")]) if epoch_strata else np.array([0.0, np.inf])
    n_cells = (e_edges.size - 1) * (edges.size - 1)
    counts_per_cell = [int(x) for x in cell_counts.split(",")]
    if len(counts_per_cell) != n_cells:
        raise ValueError(f"cell_counts has {len(counts_per_cell)} values for {n_cells} cells (epoch-major)")
    fitted = InstrumentFit.from_npz(_path(ctx, instrument))
    directory = _path(ctx, clean)
    rec = {"file": [], "star": [], "source_id": [], "snr": [], "scale": [], "n_g": [], "G": [], "bp_rp": [],
           "over_scale": []}
    listed = {int(x) for x in source_ids.split(",") if x.strip()} if source_ids else None
    counts = {"files": 0, "stars": 0, "outside_g": 0, "few_rows": 0, "no_instrument": 0, "over_scale": 0,
              **({"no_thermometer": 0, "outside_box": 0} if box is not None else {}),
              "held_out": 0,
              **({"not_listed": 0, "listed": len(listed)} if listed is not None else {})}
    from ..validation.held_out_sky import leave_out
    paths = {}
    for k in range(batches):
        path = clean_file_of(directory, k)
        if path is None:
            continue
        paths[k] = path
        counts["files"] += 1
        lcf = read_lightcurves(path)
        held = leave_out(np.array([s.source_id for s in lcf.sources], np.int64), hold_out_sky)
        for j, (lc, src) in enumerate(zip(lcf.lightcurves, lcf.sources, strict=True)):
            counts["stars"] += 1
            if listed is not None and int(src.source_id) not in listed:
                counts["not_listed"] += 1
                continue
            if held[j]:                                        # the held-out lune: never measured, never fitted
                counts["held_out"] += 1
                continue
            if not T1.in_g(src.G):
                counts["outside_g"] += 1
                continue
            if box is not None:                                  # T1's (ℓ, T_eff) box from the thermometer
                if int(src.source_id) not in box["fitted"]:
                    counts["no_thermometer"] += 1
                    continue
                if int(src.source_id) not in box["inside"]:
                    counts["outside_box"] += 1
                    continue
            g = lc.in_band("G")
            if len(g) < min_rows:
                counts["few_rows"] += 1
                continue
            try:
                inst = fitted.instrument_for(src.source_id, src.G, src.bp_rp)
            except ValueError:
                counts["no_instrument"] += 1
                continue
            g = g.to("relative_flux")
            s, snr = excess_scale(g.value, inst.noise_variance(g.error, np.zeros(len(g), int)))
            over = s > max_scale
            counts["over_scale"] += int(over)
            for name, v in (("file", k), ("star", j), ("source_id", src.source_id), ("snr", snr), ("scale", s),
                            ("n_g", len(g)), ("G", src.G), ("bp_rp", src.bp_rp), ("over_scale", over)):
                rec[name].append(v)
    rec = {k: np.asarray(v) for k, v in rec.items()}
    candidates = dict(rec)                                  # every star the scale was measured for (``candidates.npz``)
    keep = ~rec["over_scale"].astype(bool) if rec["source_id"].size else np.zeros(0, bool)
    rec = {k: v[keep] for k, v in rec.items()}
    stratum = pilot_cells(rec["snr"], rec["n_g"], edges, e_edges)
    ok = stratum >= 0
    rng = np.random.default_rng(seed)
    chosen = []
    for c in range(n_cells):
        q = np.flatnonzero(stratum == c)
        chosen.append(q if listed is not None else np.sort(rng.choice(q, min(counts_per_cell[c], q.size), replace=False)))
    chosen = np.concatenate(chosen) if chosen else np.zeros(0, int)
    if not chosen.size:
        raise ValueError(f"no eligible star for the pilot ({counts})")
    files = sorted(set(rec["file"][chosen].tolist()))
    by_file = np.concatenate([chosen[rec["file"][chosen] == k] for k in files])     # pilot.h5's order
    lcf = gather_stars([(paths[k], rec["star"][chosen[rec["file"][chosen] == k]]) for k in files])
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    part = ctx.output_dir / "pilot.part.h5"
    write_clean(part, lcf, producer="pilot-select (T1.18's pilot)",
                provenance={"selection": json.dumps({"strata": strata, "epoch_strata": epoch_strata,
                                                     "cell_counts": cell_counts, "seed": seed, "max_scale": max_scale,
                                                     "min_rows": min_rows, "thermometer": thermometer,
                                                     "domain": domain,
                                                     "hold_out_sky": hold_out_sky,
                                                     "source_ids": len(listed) if listed is not None else 0})})
    part.replace(ctx.output_dir / "pilot.h5")
    _save(ctx.output_dir / "pilot.npz", {"source_id": rec["source_id"][by_file], "snr": rec["snr"][by_file],
                                         "scale": rec["scale"][by_file], "n_g": rec["n_g"][by_file],
                                         "cell": stratum[by_file]})
    cand_cell = np.full(candidates["source_id"].size, -1)
    cand_cell[np.flatnonzero(keep)] = stratum
    drawn = np.zeros(candidates["source_id"].size, bool)
    drawn[np.flatnonzero(keep)[chosen]] = True
    _save(ctx.output_dir / "candidates.npz", {"source_id": candidates["source_id"], "G": candidates["G"],
                                              "bp_rp": candidates["bp_rp"], "n_g": candidates["n_g"],
                                              "scale": candidates["scale"], "snr": candidates["snr"],
                                              "cell": cand_cell, "over_scale": candidates["over_scale"].astype(bool),
                                              "drawn": drawn})
    counts.update({"eligible_per_cell": np.bincount(stratum[ok], minlength=n_cells).tolist(),
                   "drawn_per_cell": np.bincount(stratum[chosen], minlength=n_cells).tolist(),
                   "pilot": int(chosen.size), "strata": strata, "epoch_strata": epoch_strata,
                   "cell_counts": cell_counts})
    (ctx.output_dir / "summary.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts), flush=True)
    return {"pilot": counts["pilot"], "eligible": int(ok.sum())}
