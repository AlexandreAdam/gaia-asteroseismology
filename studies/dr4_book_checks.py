"""The DR4 result book's checks (``studies/85_dr4_book.py``): the figures that decide, at each of the runbook's go/no-go
points, whether a step worked and which part of the data to run first. Each figure draws what the simulation or the
rehearsal predicts beside what DR4 gives (a line or a grey band), so the reading is "inside the band: go".

  D0, the list (every candidate, before any GPU work)
    dr11  the ledger: the identities (on the mirror path, DR4 stars with or without a DR3 match) and the pre-cut.
    dr12  the candidates on the sky: stars per pixel, and their mean number of G-band observations.
    dr13  G-band observations against ecliptic latitude, with the pilot's epoch cells (55, 95) marked.
  D1, instrument, thermometer, pilot
    dr02  (in study 85) the jitter by G and colour, with its references; beside it the quiet stars' colours against
          the giants'.
    dr14  the thermometer: its statuses, χ² against its expected distribution, the stars in T1's (T_eff, L) box.
    dr15  the metallicity sources against APOGEE and GALAH: offset and robust scatter by T_eff.
    dr16  the pilot's cells: eligible and drawn stars, the share inside T1's box.
    dr24  every candidate pilot-select measured: S/N against the drawn; the share with no excess variance and the
          share over the excess cut, by G and colour (a check of the jitter on the giants themselves).
    dr34  crowding and blends in the jitter: the sky factor against source density (both instrument fits); study 109's
          quiet stars with and without the giants' scan-angle columns.
    dr35  what DR4 says of the stars that are not quiet: its variability, non-single-star and environment flags by
          study 108's kind and for study 110's eclipse candidates (study 111).
  D2, the per-star stage
    dr17  the flagged share by cell before and after rung 1, and each retried star's k̂ at the two draw counts.
    dr18  the faint-star pull: log ν_max less the textbook scaling (−log L + 3.5 log T_eff + const) in G bins.
    dr19  ν_max against Gaia's sampling frequencies (aliases would pile up on them).
    dr20  the LSP flag by cell and the stars' LSP periods against the prior's 300-day edge.
    dr21  the fit's quality: the best draw's −2 log L per G-band row against G, colour and ecliptic latitude (a stand-in
          while the posterior predictive p-values are not computed).
  D2b, the law
    dr22  each of the law's fits: iterations against the limit, converged or not.
  Ordering
    dr23  where to spend the GPU: G bins × epoch cells, each cell's stars in the list, expected A100-hours, flagged share
          and pull.

Inputs are the runs' own files (study 85's ``SOURCES``); a figure whose input is missing is skipped.
"""
from __future__ import annotations

import json

import numpy as np

T1_G = (8.0, 13.0)       # amortized.domain.T1's G range (no JAX import here); its band in (ℓ, T_eff): plot_style.T1_BAND
EPOCH_EDGES = (55, 95)                                               # study 83's PILOT_EPOCH_STRATA (A62)
EPOCH_NAMES = ("Sparse ($<55$)", "Typical (55--94)", "Rich ($\\geq 95$)")
CCDS_PER_TRANSIT = 9.0                                              # AF1–AF9: phot_g_n_obs counts CCD observations
SPAN_DR4_OVER_DR3 = 66.0 / 34.0                                      # months of data: the dry run's DR3 counts scaled
COOL_TEFF = 3750.0                                                   # A48: the coolest giants reported apart
LSP_EDGE_DAYS = 300.0                                                # the LSP prior's fast edge (A61, decision 4)
SPIN_PER_DAY, PRECESSION_DAYS, YEAR_DAYS = 4.0, 63.0, 365.25         # Gaia's spin (6 h), precession, the year
THERMO_STATUS = ("fitted", "no_Ks", "no_parallax", "no_gaia", "failed", "off_grid", "grid_edge")   # tasks.thermometer.STATUS order
LEDGER_WORDS = {"same": "Same id", "changed": "Id changed", "ambiguous": "Ambiguous", "conflict": "Conflict",
                "none": "No match", "dr3_matched": "Matched in DR3", "no_dr3": "No DR3 match", "outside_g": "Outside T1's G", "too_faint": "Too faint ($M_G$)", "kept": "Kept"}
THERMO_WORDS = {"fitted": "Fitted", "no_Ks": "No $K_s$", "no_parallax": "No parallax", "no_gaia": "No Gaia row",
                "failed": "Fit failed", "off_grid": "Off the grid", "grid_edge": "At the grid's edge"}


# ---- shared helpers ----------------------------------------------------------------------------------------------
def lookup(source_id, table_ids, values, fill=np.nan):
    """``values`` at each ``source_id`` (by ``table_ids``), ``fill`` where absent."""
    table_ids = np.asarray(table_ids, np.int64)
    order = np.argsort(table_ids)
    s = np.asarray(source_id, np.int64)
    out = np.full(s.shape, fill, float)
    if table_ids.size:
        i = np.clip(np.searchsorted(table_ids[order], s), 0, table_ids.size - 1)
        found = table_ids[order][i] == s
        out[found] = np.asarray(values, float)[order][i][found]
    return out


def ecliptic_latitude(source_id) -> np.ndarray:
    """|β| in degrees from the source_id's level-12 pixel (good to 0.01°), for files without ``ecl_lat``."""
    import astropy.units as u
    import healpy as hp
    from astropy.coordinates import SkyCoord
    ra, dec = hp.pix2ang(4096, np.asarray(source_id, np.int64) // 2**35, nest=True, lonlat=True)
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).barycentrictrueecliptic
    return np.abs(c.lat.deg)


def transits(n_obs, dry: bool) -> np.ndarray:
    """G-band transits (epochs) estimated from ``phot_g_n_obs`` (CCD observations, nine a transit); for the dry run's
    DR3 counts, scaled to DR4's 66 months."""
    return np.asarray(n_obs, float) / CCDS_PER_TRANSIT * (SPAN_DR4_OVER_DR3 if dry else 1.0)


def epoch_cell(n_g) -> np.ndarray:
    """0, 1, 2: sparse, typical, rich."""
    return np.searchsorted(np.asarray(EPOCH_EDGES), np.asarray(n_g, float), side="right")


def g_bins(g, k: int = 4) -> np.ndarray:
    """Equal-count edges in G (k bins, brightest first)."""
    g = np.asarray(g, float)
    return np.nanquantile(g[np.isfinite(g)], np.linspace(0, 1, k + 1))


def binned_band(x, y, edges, q=(5, 50, 95), min_n=5):
    """The percentiles ``q`` of y in each x bin (NaN where fewer than ``min_n``)."""
    out = np.full((len(edges) - 1, len(q)), np.nan)
    k = np.digitize(x, edges) - 1
    for j in range(len(edges) - 1):
        v = y[(k == j) & np.isfinite(y)]
        if v.size >= min_n:
            out[j] = np.percentile(v, q)
    return out


def stage_status(st) -> np.ndarray:
    return np.char.decode(np.asarray(st["status"]).astype("S8"))


def weighted_median(x, log_w):
    w = np.exp(log_w - np.max(log_w))
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def textbook_residual(numax_log10, ell, tau, keep):
    """log ν_max less (−log L + 3.5 log T_eff), the constant the kept stars' median: the textbook scaling
    (ν_max ∝ g/√T_eff ∝ M T_eff^3.5 / L at fixed mass)."""
    r = np.asarray(numax_log10, float) - (-np.asarray(ell, float) + 3.5 * np.asarray(tau, float))
    ok = keep & np.isfinite(r)
    return r - (np.median(r[ok]) if ok.any() else 0.0)


def heat(ax, grid, row_labels, col_labels, fmt="{:.0f}", cmap="Blues", label="", vmin=None, vmax=None, texts=None):
    """A small annotated heat map, rows top to bottom; ``texts`` (a grid of strings) replaces the formatted values."""
    import matplotlib.pyplot as plt
    g = np.asarray(grid, float)
    im = ax.imshow(g, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    finite = g[np.isfinite(g)]
    mid = (np.nanmax(finite) + np.nanmin(finite)) / 2 if finite.size else 0
    for (i, j), v in np.ndenumerate(g):
        if np.isfinite(v):
            ax.text(j, i, texts[i][j] if texts is not None else fmt.format(v), ha="center", va="center", fontsize=10,
                    color="white" if v > mid and finite.size and np.nanmax(finite) > np.nanmin(finite) else "black")
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.minorticks_off()
    if label:
        plt.colorbar(im, ax=ax, label=label, fraction=0.05, pad=0.03)
    return im


# ---- D0: the list --------------------------------------------------------------------------------------------------
def list_figures(P, nums, save, dry):
    import matplotlib.pyplot as plt
    import plot_style as ps
    W, C = ps.WIDTH, ps.COLOURS
    if P["list_summary"].exists():                                                  # dr11: the ledger
        s = json.loads(P["list_summary"].read_text())
        ident, pre = s.get("identity", {}), s.get("precut", {})
        fig, ax = plt.subplots(1, 2, figsize=(W, 2.8))
        for a, d, title, colour in ((ax[0], ident, "Identity", C[0]),
                                    (ax[1], pre, "Pre-cut (DR4 stars)", C[1])):
            keys = list(d)
            a.barh(range(len(keys)), [max(d[k], 0.8) for k in keys], color=colour)
            for i, k in enumerate(keys):
                a.text(max(d[k], 0.8), i, f" {d[k]:,}", va="center", fontsize=10)
            a.set_yticks(range(len(keys)), [LEDGER_WORDS.get(k, k.replace("_", " ")) for k in keys])
            a.set(xscale="log", xlabel="Number of stars", title=title,
                  xlim=(0.5, 30 * max(max(d.values(), default=1), 1)))
            a.minorticks_off()
            a.invert_yaxis()
        save(fig, "dr11_ledger.pdf")
        n = max(sum(ident.values()), 1)
        unclear = sum(v for k, v in ident.items() if k in ("ambiguous", "none", "conflict", "no_dr3"))
        nums.update(drbListed=f"{s.get('listed', 0):,}".replace(",", r"\,"),
                    drbIdentified=f"{s.get('identified', 0):,}".replace(",", r"\,"),
                    drbUnclearPercent=f"{100 * unclear / n:.1f}",
                    drbKept=f"{pre.get('kept', 0):,}".replace(",", r"\,"))
    if not P["precut"].exists():
        return
    with np.load(P["precut"]) as z:
        cols = {k: np.asarray(z[k]) for k in ("source_id", "phot_g_n_obs", "ecl_lat", "phot_g_mean_mag", "bp_rp",
                                              "parallax", "parallax_error", "dr3_source_id") if k in z.files}
    sid = cols["source_id"].astype(np.int64)
    g = cols["phot_g_mean_mag"].astype(float)
    if dry:                                                   # DR3's December query: T1's G range stands for the cut
        keep = (g >= T1_G[0]) & (g <= T1_G[1])
        cols = {k: v[keep] for k, v in cols.items()}
        sid, g = sid[keep], g[keep]
    n_obs = transits(cols["phot_g_n_obs"], dry)
    # dr12: the candidates on the sky
    level_n, level_m = 6, 5
    counts = np.bincount((sid // 2**35) >> (2 * (12 - level_n)), minlength=12 * 4**level_n).astype(float)
    area = 41253.0 / counts.size                                                    # deg² a pixel
    fig = plt.figure(figsize=(W, 2 * 0.62 * W))                 # one map a row, each the page's width
    ps.sky_map(fig, 211, np.where(counts > 0, counts / area, np.nan), r"Candidates per deg$^2$", cmap="cividis",
               log=True)
    ps.sky_map(fig, 212, ps.pixel_means(sid, n_obs, level_m), "Mean number of G-band transits", cmap="viridis")
    save(fig, "dr12_sky_candidates.pdf")
    # dr13: G observations against ecliptic latitude
    beta = np.abs(cols["ecl_lat"].astype(float)) if "ecl_lat" in cols else ecliptic_latitude(sid)
    edges = np.linspace(0, 90, 19)
    band = binned_band(beta, n_obs, edges)
    centre = 0.5 * (edges[1:] + edges[:-1])
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1.6, 1]})
    ax[0].fill_between(centre, band[:, 0], band[:, 2], color=C[0], alpha=0.3, lw=0, label="5--95 per cent")
    ax[0].plot(centre, band[:, 1], color=C[0], label="Median")
    for e in EPOCH_EDGES:
        ax[0].axhline(e, color="0.3", ls="--", lw=1.2)
        ax[1].axvline(e, color="0.3", ls="--", lw=1.2)
    ax[0].set(xlabel=r"Ecliptic latitude $|\beta|$ [deg]", ylabel="G-band transits", xlim=(0, 90))
    ax[0].legend(loc="upper left")
    ax[1].hist(n_obs[np.isfinite(n_obs)], np.arange(0, np.nanpercentile(n_obs, 99.5) + 5, 5), color=C[0])
    ax[1].set(xlabel="G-band transits", ylabel="Number of stars")
    save(fig, "dr13_epochs_latitude.pdf")
    if "parallax" in cols:
        colour_magnitude_figure(cols, nums, save)
    if "dr3_source_id" in cols and not dry:
        new_sources_figure(cols, nums, save)
    cell = epoch_cell(n_obs)
    nums.update(drbListCandidates=f"{sid.size:,}".replace(",", r"\,"), drbObsMedian=f"{np.nanmedian(n_obs):.0f}",
                drbObsFive=f"{np.nanpercentile(n_obs, 5):.0f}", drbObsNinetyFive=f"{np.nanpercentile(n_obs, 95):.0f}",
                drbSparsePercent=f"{100 * np.mean(cell == 0):.0f}", drbRichPercent=f"{100 * np.mean(cell == 2):.0f}")


def colour_magnitude_figure(cols, nums, save):
    """dr25: the list's colour–magnitude diagram (M_G from the parallax, no extinction removed) where ϖ/σ_ϖ > 5, and the
    G distribution of all the stars and of those with no DR3 probable match (×100)."""
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import plot_style as ps
    g, c = cols["phot_g_mean_mag"].astype(float), cols["bp_rp"].astype(float)
    plx, err = cols["parallax"].astype(float), cols["parallax_error"].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        good = (plx / err > 5) & np.isfinite(c)
        mg = g + 5 * np.log10(np.where(plx > 0, plx, np.nan)) - 10
    fig, ax = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})
    h = ax[0].hist2d(c[good], mg[good], bins=(220, 220), range=((0.8, 4.5), (-6, 4)), cmap="magma_r",
                     norm=mcolors.LogNorm(), rasterized=True)
    fig.colorbar(h[3], ax=ax[0], label="Stars per pixel")
    ax[0].invert_yaxis()
    ax[0].set(xlabel=r"$G_{\rm BP}-G_{\rm RP}$ [mag]", ylabel=r"$M_G$ [mag], no extinction removed")
    edges = np.arange(8, 13.05, 0.1)
    ax[1].hist(g, edges, color=ps.COLOURS[0], histtype="step", lw=1.6, label="All")
    if "dr3_source_id" in cols:
        new = cols["dr3_source_id"].astype(np.int64) < 0
        ax[1].hist(g[new], edges, color=ps.COLOURS[1], histtype="step", lw=1.6, weights=np.full(new.sum(), 100.0),
                   label=r"No DR3 match $\times 100$")
    ax[1].set(xlabel=r"$G$ [mag]", ylabel="Stars per 0.1 mag", yscale="log")
    ax[1].legend(loc="upper left")
    save(fig, "dr25_cmd.pdf")
    nums.update(drbCmdStars=f"{int(good.sum()):,}".replace(",", r"\,"))


def new_sources_figure(cols, nums, save):
    """dr26: the stars with no DR3 probable match on the sky (level-4 pixels): their number, and per thousand of the
    pixel's stars."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    sid = cols["source_id"].astype(np.int64)
    new = cols["dr3_source_id"].astype(np.int64) < 0
    level = 4
    pix = (sid // 2**35) >> (2 * (12 - level))
    n_all = np.bincount(pix, minlength=12 * 4**level)
    n_new = np.bincount(pix[new], minlength=12 * 4**level)
    fig = plt.figure(figsize=(ps.WIDTH, 3.6))
    ps.sky_map(fig, 121, np.where(n_new > 0, n_new, np.nan), "Stars with no DR3 match a pixel", cmap="cividis",
               log=True)
    ps.sky_map(fig, 122, np.where(n_all > 0, 1000 * n_new / np.maximum(n_all, 1), np.nan),
               r"Per thousand of the pixel's stars", cmap="cividis", latitude_label=False)
    save(fig, "dr26_sky_new_sources.pdf")
    nums.update(drbNoDrThree=f"{int(new.sum()):,}".replace(",", r"\,"),
                drbNoDrThreePerThousand=f"{1000 * new.mean():.1f}")


HR_ISOCHRONES = ((1.0, 0.0), (3.0, -0.25), (10.0, -0.75))     # (age in Gyr, [Fe/H]): young solar to old metal-poor


def parameters_figure(P, nums, save):
    """dr27: the list on an HR diagram from DR4's own parameters (FLAME's luminosity against GSP-Phot's T_eff; before
    the thermometer's), a density on a logarithmic scale with grey dashed isochrones and T1's box; and the
    metallicities of GSP-Phot and GSP-Spec (the thermometer's ladder takes GSP-Spec first)."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    if not P.get("parameters") or not P["parameters"].exists():
        return
    with np.load(P["parameters"]) as z:
        cols = {k: np.asarray(z[k], float) for k in ("teff_gspphot", "lum_flame", "mh_gspphot", "mh_gspspec")
                if k in z.files}
    teff, lum = cols["teff_gspphot"], cols["lum_flame"]
    with np.errstate(invalid="ignore", divide="ignore"):
        log_l = np.log10(lum)
    ok = np.isfinite(teff) & np.isfinite(log_l)
    fig, ax = ps.hr_figure()                         # one HR diagram, square, full width (2026-12-03)
    ps.hr_axes(ax, teff_range=(3000, 6000), log_l_range=(0.5, 4.5))
    ps.hr_density(ax, teff[ok], log_l[ok], bins=(200, 200))
    ps.hr_isochrones(ax, HR_ISOCHRONES)
    ps.t1_outline(ax)
    save(fig, "dr27_hr_dr4.pdf")
    fig, ax = plt.subplots(figsize=(ps.WIDTH, 3.0))   # dr27b: the metallicities, apart
    edges = np.arange(-2.5, 0.81, 0.05)
    for key, word, colour in (("mh_gspphot", "GSP-Phot", ps.COLOURS[0]), ("mh_gspspec", "GSP-Spec", ps.COLOURS[1])):
        v = cols.get(key)
        if v is not None:
            ax.hist(v[np.isfinite(v)], edges, histtype="step", lw=1.6, color=colour, label=word)
    ax.set(xlabel=r"[M/H] [dex]", ylabel="Stars per 0.05 dex", yscale="log")
    ax.legend(loc="upper left")
    save(fig, "dr27b_metallicity.pdf")
    inside = ok & ps.t1_inside(teff, log_l)
    spec, phot = cols.get("mh_gspspec", np.full(teff.size, np.nan)), cols.get("mh_gspphot", np.full(teff.size, np.nan))
    both = inside & np.isfinite(spec) & np.isfinite(phot)          # GSP-Phot against GSP-Spec in T1's band (2026-12-02)
    diff = (phot - spec)[both]
    med = float(np.median(diff)) if diff.size else np.nan
    nums.update(drbBandWithSpec=f"{int(np.sum(inside & np.isfinite(spec))):,}".replace(",", r"\,"),
                drbPhotMinusSpec=f"{med:+.2f}",
                drbPhotMinusSpecSpread=f"{1.4826 * np.median(np.abs(diff - med)):.2f}" if diff.size else "--")
    nums.update(drbHrStars=f"{int(ok.sum()):,}".replace(",", r"\,"),
                drbHrInside=f"{int(inside.sum()):,}".replace(",", r"\,"),
                drbFehPhotMedian=f"{np.nanmedian(cols.get('mh_gspphot', np.nan)):+.2f}",
                drbFehSpecMedian=f"{np.nanmedian(cols.get('mh_gspspec', np.nan)):+.2f}")


PHASES = {2: "RGB", 3: "Core-He burning", 4: "Early AGB", 5: "Thermally pulsing AGB"}


def phase_maps(t_edges, l_edges):
    """Each evolutionary phase's star counts on (log T_eff, ℓ) pixels from MIST's isochrones: constant star formation
    from 0.1 to 12.6 Gyr, [Fe/H] ~ N(−0.2, 0.3) (the population model's), a Kroupa IMF (m^−2.3), each isochrone point
    weighted by IMF × Δm_init × Δage. {phase: counts}."""
    import plot_style as ps
    tr = ps.mist_tracks()
    la = np.round(tr["log_age"], 2)
    ages = np.unique(la)
    dage = np.gradient(10 ** ages)
    out = {p: np.zeros((len(t_edges) - 1, len(l_edges) - 1)) for p in PHASES}
    for f in np.unique(tr["feh"]):
        w_f = np.exp(-0.5 * ((f + 0.2) / 0.3) ** 2)
        if w_f < 1e-3:
            continue
        for a, da in zip(ages, dage, strict=True):
            s = (tr["feh"] == f) & (la == a)
            if a > 10.1 or s.sum() < 2:
                continue
            o = np.argsort(tr["m_init"][s])
            m = tr["m_init"][s][o]
            w = w_f * da * m ** -2.3 * np.abs(np.gradient(m))
            ph, lt, ll = tr["phase"][s][o], tr["log_teff"][s][o], tr["log_l"][s][o]
            for p in out:
                k = ph == p
                out[p] += np.histogram2d(lt[k], ll[k], (t_edges, l_edges), weights=w[k])[0]
    return out


def phases_by_luminosity(parameters=None, lo=2.0, hi=3.8, step=0.1):
    """The populations along the branch (2026-12-03, for the law's mixture terms; the runbook's §2): per slice of ℓ, each
    MIST phase's share below T1's hot edge (extended past the band's top) and above 3300 K, and DR4's stars there
    (FLAME's ℓ, GSP-Phot's T_eff, from the slim ``parameters`` file if given). Rows (ℓ_lo, ℓ_hi, {phase: %}, n_DR4).
    ``python -c "import dr4_book_checks as b; b.phases_by_luminosity('../data/runs/dr4-mirror-slim-ap-v0/slim/precut.npz')"``"""
    from gaia_asteroseismology.amortized.domain import T1
    t_edges, l_edges = np.linspace(np.log10(3000), np.log10(6000), 121), np.round(np.arange(lo, hi + step / 2, step), 3)
    maps = phase_maps(t_edges, l_edges)
    tc = 0.5 * (t_edges[1:] + t_edges[:-1])
    log_l = teff = None
    if parameters:
        with np.load(parameters) as z:
            teff = np.asarray(z["teff_gspphot"], float)
            with np.errstate(invalid="ignore", divide="ignore"):
                log_l = np.log10(np.asarray(z["lum_flame"], float))
    rows = []
    for i in range(len(l_edges) - 1):
        hot = np.log10(float(T1.hot_edge(0.5 * (l_edges[i] + l_edges[i + 1]))))
        keep = (tc <= hot) & (tc >= np.log10(3300))
        tot = {PHASES[k]: float(m[keep, i].sum()) for k, m in maps.items()}
        s = sum(tot.values()) or 1.0
        n = None
        if log_l is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                n = int(np.sum((log_l >= l_edges[i]) & (log_l < l_edges[i + 1]) & (teff >= 3300) & (np.log10(teff) <= hot)))
        rows.append((float(l_edges[i]), float(l_edges[i + 1]), {k: 100 * v / s for k, v in tot.items()}, n))
        print(f"{l_edges[i]:.1f}–{l_edges[i + 1]:.1f}", "  ".join(f"{k} {v:3.0f} %" for k, v in rows[-1][2].items()),
              f"DR4 {n}" if n is not None else "")
    return rows


FOLDS = 8           # the cross-validation's folds (``held_out_sky.fold_by_sky``: balanced patches, study 130)
FOLD_WORDS = ("One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight")


def held_out_sky_figure(P, nums, save):
    """dr31: the held-out rule and the cross-validation on the sky (Alexandre, 2026-12-02/03; the runbook's D2): T1's
    band stars (FLAME's ℓ, GSP-Phot's T_eff, as dr29: the pool the pilot is drawn from), a random 40 000 of them. Black:
    the held-out sky (``held_out_sky.held_out_by_sky``: the lune, ecliptic longitude 96°–168° pole to pole, the network's
    test lune at its eastern end, and the bulge wedge, 262.3°–271.3°), scored once, after the model is frozen. Colours:
    the cross-validation's folds (``fold_by_sky``: patches of the sky dealt within environment strata, study 130,
    Alexandre 2026-12-06), named in a legend under the map (no labels on it: Alexandre, 2026-12-03). Each fold k fits on
    the other folds and scores fold k; the held-out sky is in no fold. Numbers: the stars in the lune and in each fold,
    and each fold's shares of the inner Galaxy and of the dense sky (``drbFold<k>Stars``, ``…Share``, ``…Inner``,
    ``…Dense``). Positions from each source_id's level-12 pixel."""
    import astropy.units as u
    import healpy as hp
    import matplotlib.pyplot as plt
    import plot_style as ps
    from astropy.coordinates import SkyCoord
    from matplotlib.lines import Line2D

    from gaia_asteroseismology.validation.held_out_sky import (
        bulge_wedge,
        fold_by_sky,
        held_out_by_sky,
        held_out_lune,
    )
    if not P.get("parameters") or not P["parameters"].exists():
        return
    with np.load(P["parameters"]) as z:
        sid = np.asarray(z["source_id"], np.int64)
        teff, lum = np.asarray(z["teff_gspphot"], float), np.asarray(z["lum_flame"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        band = ps.t1_inside(teff, np.log10(lum))
    sid = sid[band]
    test = held_out_by_sky(sid, "test")
    fold = fold_by_sky(sid, FOLDS)
    west, width = held_out_lune()

    def gal_xy(c):
        g = c.galactic
        return np.radians(-((g.l.deg + 180) % 360 - 180)), np.radians(g.b.deg)

    rng = np.random.default_rng(0)
    pick = rng.choice(sid.size, size=min(40_000, sid.size), replace=False)
    ra, dec = hp.pix2ang(2**12, sid[pick] // ps.GAIA_ID_SHIFT, nest=True, lonlat=True)
    x, y = gal_xy(SkyCoord(ra=ra * u.deg, dec=dec * u.deg))
    colours = ps.CATEGORY_COLOURS                                   # no orange: kept from the lune
    fig = plt.figure(figsize=(ps.WIDTH, 4.4))
    ax = ps.sky_axes(fig, 111)
    t, f = test[pick], fold[pick]
    for k in range(FOLDS):
        m = (f == k) & ~t
        ax.scatter(x[m], y[m], s=1.0, color=colours[k], alpha=0.8, rasterized=True, lw=0)
    ax.scatter(x[t], y[t], s=0.9, color="k", alpha=0.7, rasterized=True, lw=0)
    handles = [Line2D([], [], ls="", marker="o", ms=9, color="k", label="Held out (lune and bulge wedge)")]
    handles += [Line2D([], [], ls="", marker="o", ms=9, color=colours[k], label=f"Fold {k + 1}") for k in range(FOLDS)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=11,
              handletextpad=0.3, columnspacing=1.2)
    save(fig, "dr31_held_out_sky.pdf")

    def big(n):
        return f"{int(n):,}".replace(",", r"\,")
    lune, bulge = held_out_by_sky(sid, "lune"), held_out_by_sky(sid, "bulge")
    bw, bwid = bulge_wedge()
    nums.update(drbHeldStars=big(test.sum()), drbTrainStars=big((~test).sum()), drbHeldShare=f"{100 * test.mean():.1f}",
                drbHeldLon=f"{west:.0f}--{(west + width) % 360:.0f}", drbLuneStars=big(lune.sum()),
                drbLuneShare=f"{100 * lune.mean():.1f}", drbBulgeStars=big(bulge.sum()),
                drbBulgeShare=f"{100 * bulge.mean():.1f}", drbBulgeLon=f"{bw:.1f}--{(bw + bwid) % 360:.1f}")
    from gaia_asteroseismology.validation.held_out_sky import DENSE_SKY, INNER_GALAXY
    ra_all, dec_all = hp.pix2ang(2**12, sid // ps.GAIA_ID_SHIFT, nest=True, lonlat=True)
    g = SkyCoord(ra=ra_all * u.deg, dec=dec_all * u.deg).galactic
    inner = (np.abs((g.l.deg + 180) % 360 - 180) < INNER_GALAXY[0]) & (np.abs(g.b.deg) < INNER_GALAXY[1])
    p6 = sid // ps.GAIA_ID_SHIFT >> 12
    dense = np.bincount(p6)[p6] / (41252.96 / (12 * 4**6)) > DENSE_SKY
    for k in range(FOLDS):
        m = fold == k
        w = FOLD_WORDS[k]
        nums[f"drbFold{w}Stars"] = big(m.sum())
        nums[f"drbFold{w}Share"] = f"{100 * np.mean(m):.1f}"
        nums[f"drbFold{w}Inner"] = f"{100 * inner[m].mean():.0f}"
        nums[f"drbFold{w}Dense"] = f"{100 * dense[m].mean():.0f}"
        print(k + 1, nums[f"drbFold{w}Stars"], nums[f"drbFold{w}Share"], nums[f"drbFold{w}Inner"], nums[f"drbFold{w}Dense"])


def instrument_figures(P, nums, save):
    """dr32, dr33: DR4's instrument fits on its quiet stars (``instrument_fit``, A46): the refit the bright run read
    (``dr4-bright-grid-v0/instrument``: the star-excess model on, G split at 10.8 and 11.6), and the first fit
    (``dr4-campaign-v0/instrument``, r1) beside it, the before. dr32, the excess white noise j₀ per (G, colour) bin with
    its error and the outlier rate ε (refit filled, first fit open and dashed); dr33, the sky factor e^η per HEALPix
    level-4 pixel (j = j₀(b) e^η), first fit and refit on one scale, and the refit's calibration drift d(t) in G."""
    import json

    import matplotlib.pyplot as plt
    import plot_style as ps
    if not P.get("instrument_map") or not P["instrument_map"].exists():
        return
    fits = {}
    for key in ("instrument_map", "instrument_refit"):
        if P.get(key) and P[key].exists():
            with np.load(P[key]) as z:
                fits[key] = {k: z[k] for k in z.files}
    first = fits["instrument_map"]
    f = fits.get("instrument_refit", first)
    c_edges = f["colour_edges"]
    labels = [rf"$G_{{BP}}-G_{{RP}}<{c_edges[1]:g}$", rf"{c_edges[1]:g}--{c_edges[2]:g}", rf"$>{c_edges[2]:g}$"]
    fig, ax = plt.subplots(1, 2, figsize=(ps.WIDTH, 3.4))
    for fit, filled in ((first, False), (f, True)) if f is not first else ((f, True),):
        g_edges = fit["g_edges"]
        gc = 0.5 * (g_edges[1:] + g_edges[:-1])
        for c in range(fit["j0"].shape[1]):
            j, e, n = fit["j0"][:, c], fit["j0_error"][:, c], fit["n_bin"][:, c]
            ok = np.isfinite(j) & (n >= 20)
            dx = 0.08 * (c - 1)
            style = dict(color=ps.COLOURS[c], ls="-" if filled else "--", alpha=1.0 if filled else 0.55,
                         mfc=ps.COLOURS[c] if filled else "none")
            ax[0].errorbar(gc[ok] + dx, 1e3 * j[ok], 1e3 * j[ok] * np.nan_to_num(e[ok]), fmt="o", capsize=3,
                           label=labels[c] if filled else None, **style)
            ax[1].plot(gc[ok] + dx, 100 * fit["eps"][ok, c], "o", **style)
    if f is not first:
        ax[0].plot([], [], "ko-", label="Refit")
        ax[0].plot([], [], "o--", color="k", mfc="none", alpha=0.55, label="First fit")
    ax[0].set(xlabel="G magnitude", ylabel=r"Excess white noise $j_0$ [ppt]", ylim=(0, None))
    ax[0].legend(fontsize=8, loc="upper left", ncol=1)
    ax[1].set(xlabel="G magnitude", ylabel=r"Outlier rate $\varepsilon$ [\%]", ylim=(0, None))
    save(fig, "dr32_instrument_jitter.pdf")
    maps = [(first, "First fit", (0.5, 2.0)), (f, "Refit", (2 / 3, 1.5))] if f is not first else [(f, "", (0.5, 2.0))]
    fig = plt.figure(figsize=(ps.WIDTH, 3.3 * len(maps) + 3.0))
    rows = len(maps) + 1
    for k, (fit, title, (lo, hi)) in enumerate(maps):        # the refit's own, narrower range: its contrast
        ps.sky_map(fig, 100 * rows + 10 + k + 1, np.where(fit["n_pixel"] > 0, np.exp(fit["eta"]), np.nan),
                   r"Sky factor of the jitter $e^{\eta}$", cmap=ps.DIVERGING, log=True, centre=1.0, vmin=lo, vmax=hi,
                   title=title or None)
    ax = fig.add_subplot(rows, 1, rows)
    t = ps.bjd(0.5 * (f["drift_edges"][1:] + f["drift_edges"][:-1]))
    ax.errorbar(t, 1e3 * f["drift"], 1e3 * f["drift_error"], fmt="o", ms=3, color=ps.COLOURS[0], capsize=0)
    ax.axhline(0, color="0.5", lw=1)
    ax.set_ylabel(r"Calibration drift $d(t)$ in $G$ [ppt]")
    ps.time_axis(ax)
    save(fig, "dr33_instrument_sky_drift.pdf")
    summary = json.loads(P["instrument"].read_text()) if P.get("instrument") and P["instrument"].exists() else {}

    def stats(fit):
        j = fit["j0"][np.isfinite(fit["j0"]) & (fit["n_bin"] >= 20)]
        eta = fit["eta"][fit["n_pixel"] > 0]
        return j, eta

    j, eta = stats(f)
    nums.update(drbInsStars=f"{int(summary.get('stars', f['n_bin'].sum())):,}".replace(",", r"\,"),
                drbInsJitterMedian=f"{1e3 * np.median(j):.2f}", drbInsJitterMax=f"{1e3 * j.max():.1f}",
                drbInsEtaRms=f"{np.std(eta):.2f}", drbInsSkyLow=f"{np.exp(eta.min()):.2f}",
                drbInsSkyHigh=f"{np.exp(eta.max()):.2f}", drbInsDriftRms=f"{1e3 * float(np.std(f['drift'])):.3f}",
                drbInsHotPixels=str(int(np.sum(np.exp(eta) > 2))), drbInsPixels=str(int(eta.size)))
    j1, eta1 = stats(first)
    nums.update(drbInsFirstJitterMedian=f"{1e3 * np.median(j1):.2f}", drbInsFirstEtaRms=f"{np.std(eta1):.2f}",
                drbInsFirstSkyHigh=f"{np.exp(eta1.max()):.1f}",
                drbInsFirstHotPixels=str(int(np.sum(np.exp(eta1) > 2))),
                drbInsFeatureJitter=f"{1e3 * float(np.nanmax(first['j0'])):.1f}")
    g = f["g_edges"]
    feature = np.flatnonzero(np.isclose(g[:-1], 10.8) & np.isclose(g[1:], 11.6))
    if feature.size:                                     # the refit's own bin for the G≈11 feature
        b = int(feature[0])
        nums.update(drbInsFeatureEps=f"{100 * np.nanmedian(f['eps'][b]):.1f}",
                    drbInsFeatureJitterRefit=f"{1e3 * np.nanmedian(f['j0'][b]):.2f}")
    red = (g[1:] <= 10.5) & (g[:-1] >= 8.5)              # the reddest bright bins (17–18 % in the first fit)
    if red.any() and f["eps"].shape[1] > 2:
        e = 100 * f["eps"][red, 2]
        nums.update(drbInsRedBrightEps=f"{np.nanmin(e):.1f}--{np.nanmax(e):.1f}")
    if "variable" in f:
        v = np.asarray(f["variable"], float)
        nums.update(drbInsVariableLow=f"{100 * np.nanmin(v):.0f}", drbInsVariableHigh=f"{100 * np.nanmax(v):.0f}")


def crowding_figure(P, nums, save):
    """dr34, crowding and blends in the jitter (the instrument chapter): (a) each sky pixel's e^η against its pre-cut
    stars per deg², the first fit (open) and the refit (filled), binned medians; (b) study 109's quiet stars, the rms of
    their own best jitter without and with the giants' scan-angle columns (cos/sin 2kψ, k = 1…3, per field of view), by
    G and density tercile; (c) the share preferring the columns (log Bayes factor > 3). Numbers: e^η by |b| and towards
    the inner Galaxy, both fits; η's rank correlations with density (all, densest third) and with the epochs."""
    import importlib.util
    from pathlib import Path

    import matplotlib.pyplot as plt
    import plot_style as ps
    import study_support as support
    from scipy.stats import spearmanr
    if not (P.get("instrument_map") and P["instrument_map"].exists() and P.get("precut") and P["precut"].exists()):
        return
    with np.load(P["precut"]) as z:
        pix = np.asarray(z["source_id"], np.int64) >> 51                    # level-4 nested pixel (2^(35 + 2·8))
        b, l, n_obs = (np.asarray(z[k], float) for k in ("b", "l", "phot_g_n_obs"))
    npix = 12 * 4**4
    count = np.bincount(pix, minlength=npix).astype(float)
    with np.errstate(invalid="ignore"):
        abs_b = np.bincount(pix, np.abs(b), npix) / count
        sin_l = np.bincount(pix, np.sin(np.radians(l)), npix) / count
        cos_l = np.bincount(pix, np.cos(np.radians(l)), npix) / count
    lon = np.degrees(np.arctan2(sin_l, cos_l)) % 360
    epochs = np.full(npix, np.nan)
    order = np.argsort(pix)
    splits = np.split(n_obs[order], np.cumsum(np.bincount(pix, minlength=npix))[:-1])
    for p_, v in enumerate(splits):
        if v.size:
            epochs[p_] = np.median(v)
    density = count / (41252.96 / npix)                                    # stars per deg²
    fits = {}
    for key, word in (("instrument_map", "First"), ("instrument_refit", "Refit")):
        if P.get(key) and P[key].exists():
            with np.load(P[key]) as z:
                fits[word] = (np.asarray(z["eta"], float), np.asarray(z["n_pixel"], float))
    from matplotlib.ticker import FuncFormatter, NullFormatter
    fig = plt.figure(figsize=(ps.WIDTH, 7.2))
    grid = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.34)
    ax, ae = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1], sharey=None)
    epochs_g = epochs / 9.0                                                # phot_g_n_obs counts CCD transits (9 a transit)
    for word, (eta, n_pix) in fits.items():
        ok = n_pix >= 30
        filled = word == "Refit"
        style = dict(color=ps.COLOURS[0] if filled else "0.35", ms=5, lw=2, mfc=None if filled else "none")
        for axis, x, edges in ((ax, density, np.geomspace(3, 1500, 12)), (ae, epochs_g, np.linspace(40, 160, 13))):
            k = np.digitize(x[ok], edges)
            med = [np.median(np.exp(eta[ok][k == i])) if np.sum(k == i) >= 10 else np.nan for i in range(1, edges.size)]
            centre = np.sqrt(edges[1:] * edges[:-1]) if axis is ax else 0.5 * (edges[1:] + edges[:-1])
            axis.scatter(x[ok], np.exp(eta[ok]), s=2, color=ps.COLOURS[0] if filled else "0.6",
                         alpha=0.25 if filled else 0.2, rasterized=True)
            axis.plot(centre, med, "o-" if filled else "o--", label="Refit" if filled else "First fit", **style)
        q = np.quantile(density[ok], [1 / 3, 2 / 3])
        tercile = np.digitize(density, q)
        rho_t = [spearmanr(epochs[ok & (tercile == t)], eta[ok & (tercile == t)]).statistic for t in range(3)]
        rho_all = spearmanr(density[ok], eta[ok]).statistic
        dense = ok & (density >= np.nanquantile(density[ok], 2 / 3))
        rho_dense = spearmanr(density[dense], eta[dense]).statistic
        rho_epochs = spearmanr(epochs[ok], eta[ok]).statistic
        nums.update({f"drbCrowd{word}RhoAll": f"{rho_all:.2f}", f"drbCrowd{word}RhoDense": f"{rho_dense:.2f}",
                     f"drbCrowd{word}RhoEpochs": f"{rho_epochs:.2f}", f"drbCrowd{word}Pixels": str(int(ok.sum())),
                     f"drbCrowd{word}RhoEpochsFixed": f"{min(rho_t):.2f} to {max(rho_t):.2f}"})
        for lo, hi, w in ((0, 5, "BZero"), (5, 10, "BFive"), (10, 20, "BTen"), (20, 40, "BTwenty"), (40, 90, "BForty")):
            m = ok & (abs_b >= lo) & (abs_b < hi)
            nums[f"drbCrowd{word}{w}"] = f"{np.median(np.exp(eta[m])):.2f}"
            if word == "Refit":
                nums[f"drbCrowdDensity{w}"] = f"{np.median(density[m]):.0f}"
                nums[f"drbCrowdEpochs{w}"] = f"{np.median(epochs_g[m]):.0f}"
        inner = ok & (abs_b < 10) & ((lon < 30) | (lon > 330))
        anti = ok & (abs_b < 10) & (lon > 150) & (lon < 210)
        nums.update({f"drbCrowd{word}Inner": f"{np.median(np.exp(eta[inner])):.2f}",
                     f"drbCrowd{word}Anti": f"{np.median(np.exp(eta[anti])):.2f}"})
        if word == "Refit":
            nums.update(drbCrowdDensityInner=f"{np.median(density[inner]):.0f}",
                        drbCrowdDensityAnti=f"{np.median(density[anti]):.0f}")
    for axis in (ax, ae):
        axis.axhline(1, color="0.5", lw=1)
        axis.set(yscale="log", ylim=(0.5, 2.5))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_yticks([0.5, 0.7, 1, 1.5, 2])
    ax.set(xscale="log", xlabel=r"Pre-cut stars per deg$^2$", ylabel=r"Sky factor $e^{\eta}$")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ae.set(xlabel="G epochs a star (pixel's median)", xlim=(40, 160))
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("(a) Against crowding", fontsize=12)
    ae.set_title("(b) Against the scanning law", fontsize=12)
    path = support.DATA / "quiet_blend_test.npz"
    if path.exists():                                                       # study 109's quiet stars
        spec = importlib.util.spec_from_file_location("s109", Path(__file__).parent / "109_quiet_blend_test.py")
        s109 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(s109)
        res = dict(np.load(path))
        per = s109.per_star_summary(res)
        gl = [f"{s109.G_BINS[g]:g}--{s109.G_BINS[g + 1]:g}" for g in range(len(s109.G_BINS) - 1)]
        x = np.arange(len(gl))
        a1, a2 = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
        for d, name in enumerate(("Sparse", "Middle", "Dense")):
            dx = 0.12 * (d - 1)
            none = [1e3 * per[(d, g)]["rms_none"] for g in range(len(gl))]
            mix = [1e3 * per[(d, g)]["rms_mix"] for g in range(len(gl))]
            want = [100 * per[(d, g)]["want"] for g in range(len(gl))]
            a1.plot(x + dx, none, "o--", color=ps.COLOURS[d], mfc="none", ms=6)
            a1.plot(x + dx, mix, "o-", color=ps.COLOURS[d], ms=6, label=f"{name} sky")
            a2.plot(x + dx, want, "o-", color=ps.COLOURS[d], ms=6, label=f"{name} sky")
            nums[f"drbBlend{name}Density"] = f"{np.median([per[(d, g)]['density'] for g in range(len(gl))]):.0f}"
        drop = [1 - per[k]["rms_mix"] / per[k]["rms_none"] for k in per]
        nums.update(drbBlendStars=f"{res['source_id'].size:,}".replace(",", r"\,"),
                    drbBlendRmsDropLow=f"{100 * min(drop):.0f}", drbBlendRmsDropHigh=f"{100 * max(drop):.0f}",
                    drbBlendWantLow=f"{100 * min(v['want'] for v in per.values()):.1f}",
                    drbBlendWantHigh=f"{100 * max(v['want'] for v in per.values()):.1f}")
        a1.plot([], [], "o--", color="k", mfc="none", label="Without")
        a1.plot([], [], "o-", color="k", label="With columns")
        a1.set(xticks=x, xticklabels=gl, xlabel="G magnitude", ylabel="rms of the stars' jitter [ppt]")
        handles, labels = a1.get_legend_handles_labels()
        a1.legend(handles[3:], labels[3:], fontsize=9, loc="lower left")
        a2.legend(fontsize=9, loc="upper left")
        a1.set_title("(c) Quiet stars' jitter", fontsize=12)
        a2.set(xticks=x, xticklabels=gl, xlabel="G magnitude", ylabel=r"Stars preferring the columns [\%]",
               ylim=(0, None))
        a2.set_title("(d) Who wants a scan-angle term", fontsize=12)
    save(fig, "dr34_crowding_blends.pdf")


KIND_WORDS = (("variable", "Variable"), ("excursions", "Excursions"), ("glitch", "Glitch"),
              ("two-state", "TwoState"))       # study 108's kinds; its "dips" are study 110's eclipse candidates
NSS_BITS = ((1, "Astrometric"), (2, "Spectroscopic"), (4, "Eclipsing"), (8, "Pair"))   # non_single_star, as read


def catalogue_figure(P, nums, save):
    """dr35, what DR4 says of the stars that are not quiet (study 111's ``AllSourceFlags`` rows, study 108's kinds,
    study 110's eclipse candidates): by kind, the share DR4 flags as possibly variable (``phot_variable_flag``), as a
    non-single star (``non_single_star`` > 0) and in a crowded environment (``sea_env_flag`` > 0). Numbers: the counts,
    each kind's shares, the eclipse candidates' non-single bits, the tables that hold any of the stars."""
    import json

    import matplotlib.pyplot as plt
    import plot_style as ps
    import study_support as support
    if not (P.get("catalogue_flags") and P["catalogue_flags"].exists()):
        return
    f = dict(np.load(P["catalogue_flags"], allow_pickle=False))
    with np.load(support.DATA / "dr4_quiet_outliers.npz") as z:
        kinds = dict(zip(z["source_id"].tolist(), z["kind"].tolist(), strict=True))
    eb = set()
    if (support.DATA / "eb_candidates" / "eb_candidates.npz").exists():
        with np.load(support.DATA / "eb_candidates" / "eb_candidates.npz") as z:
            eb = set(z["source_id"].tolist())
    sid = np.asarray(f["source_id"], np.int64)
    kind = np.array([kinds.get(int(s), "") for s in sid])
    candidate = np.array([int(s) in eb for s in sid])
    variable = np.asarray(f["phot_variable_flag"]).astype(str) == "POSSIBLE"
    nss_word = np.asarray(f["non_single_star"], np.int64)
    nss, crowded = nss_word > 0, np.nan_to_num(np.asarray(f["sea_env_flag"], float)) > 0
    groups = [("All", np.ones(sid.size, bool), "All"), ("Eclipse candidates", candidate, "Eclipse")] + \
             [(word.replace("TwoState", "Two-state"), kind == k, word) for k, word in KIND_WORDS]
    shares = {w: (100 * variable[m].mean(), 100 * nss[m].mean(), 100 * crowded[m].mean()) for _, m, w in groups}
    fig, ax = plt.subplots(figsize=(ps.WIDTH, 3.4))
    x = np.arange(len(groups))
    for j, (label, colour) in enumerate((("Possibly variable (DR4)", ps.COLOURS[0]),
                                         ("Non-single star (DR4)", ps.COLOURS[2]),
                                         ("Crowded environment (DR4)", ps.COLOURS[4]))):
        ax.bar(x + 0.27 * (j - 1), [shares[w][j] for _, _, w in groups], 0.26, color=colour, label=label)
    ax.set_xticks(x, [f"{name}\n({m.sum():,})".replace(",", r"\,") for name, m, _ in groups], fontsize=10)
    ax.set(ylabel=r"Share of the stars [\%]", ylim=(0, 100))
    ax.legend(fontsize=9, loc="upper right")
    save(fig, "dr35_dr4_flags.pdf")
    fmt = lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}"     # noqa: E731
    nums.update(drbCatStars=f"{sid.size:,}".replace(",", r"\,"), drbCatEclipse=f"{candidate.sum():,}",
                drbCatPossible=f"{variable.sum():,}".replace(",", r"\,"))
    for _, m, w in groups:
        v, n, c = shares[w]
        nums.update({f"drbCat{w}N": f"{m.sum():,}".replace(",", r"\,"), f"drbCat{w}Var": fmt(v),
                     f"drbCat{w}Nss": fmt(n), f"drbCat{w}Env": fmt(c)})
    for bit, word in NSS_BITS:
        nums[f"drbCatAll{word}"] = f"{int(((nss_word & bit) > 0).sum()):,}".replace(",", r"\,")
        nums[f"drbCatEclipse{word}"] = str(int(((nss_word[candidate] & bit) > 0).sum()))
    if P.get("catalogue_summary") and P["catalogue_summary"].exists():
        tables = json.loads(P["catalogue_summary"].read_text())
        nums.update(drbCatTables=str(len(tables)), drbCatVariSummary=f"{tables.get('VariSummary', {}).get('stars', 0):,}"
                    .replace(",", r"\,"))


def rgb_band_figure(P, nums, save):
    """dr29: T1's band, which favours the red giant branch (adopted 2026-12-02), on two HR diagrams with the same axes.
    Left: DR4's stars (FLAME's luminosity, GSP-Phot's T_eff, as dr27) with the box before (dashed) and the band (solid). Right: MIST's
    RGB share per pixel (its 50 % contour), the same outlines. dr30: each phase's share on its own panel, around the band. The numbers:
    each phase's share inside the box and the band (MIST), and DR4's stars in each."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    if not P.get("parameters") or not P["parameters"].exists():
        return
    with np.load(P["parameters"]) as z:
        teff, lum = np.asarray(z["teff_gspphot"], float), np.asarray(z["lum_flame"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_l = np.log10(lum)
    ok = np.isfinite(teff) & np.isfinite(log_l)
    t_edges, l_edges = np.linspace(np.log10(3000), np.log10(6000), 121), np.linspace(0.5, 4.5, 161)
    maps = phase_maps(t_edges, l_edges)
    tot = sum(maps.values())
    from scipy.ndimage import (
        gaussian_filter,  # the shares drawn from maps smoothed over ~2 pixels: the
    )
    smooth = {p: gaussian_filter(m, 1.2) for p, m in maps.items()}   # isochrones' grid otherwise stripes them
    stot = sum(smooth.values())
    tc, lc = 10 ** (0.5 * (t_edges[1:] + t_edges[:-1])), 0.5 * (l_edges[1:] + l_edges[:-1])
    TT, LL = np.meshgrid(tc, lc, indexing="ij")
    (l0, l1), (b0, b1) = ps.T1_BOX["log_l"], ps.T1_BOX["teff"]
    in_box = (LL >= l0) & (LL <= l1) & (TT >= b0) & (TT <= b1)
    in_band = ps.t1_inside(TT, LL)
    share = {name: {PHASES[p]: float(maps[p][m].sum() / tot[m].sum()) for p in PHASES}
             for name, m in (("box", in_box), ("band", in_band))}
    band_l = ps.T1_BAND["log_l"]
    rgb_kept = float(maps[2][in_band].sum() / maps[2][(LL >= band_l[0]) & (LL <= band_l[1])].sum())

    def outlines(a):
        a.add_patch(plt.Rectangle((b0, l0), b1 - b0, l1 - l0, fill=False, ec="k", ls="--", lw=1.5, zorder=4))
        ps.t1_outline(a, colour=ps.COLOURS[1], ls="-", lw=2.2)

    fig, ax = ps.hr_figure()                         # dr29a: DR4's stars and the band, square, full width
    ps.hr_axes(ax, teff_range=(3000, 6000), log_l_range=(0.5, 4.5))
    ps.hr_density(ax, teff[ok], log_l[ok], bins=(200, 200))
    outlines(ax)
    ax.plot([], [], color=ps.COLOURS[1], lw=2.2, label="T1's band")
    ax.plot([], [], color="k", ls="--", lw=1.5, label="The box before")
    ax.legend(loc="upper left", fontsize=9, frameon=True)
    ax.set_title("Gaia DR4 (GSP-Phot, FLAME)")
    save(fig, "dr29a_band_dr4.pdf")
    fig, ax = ps.hr_figure()                         # dr29b: MIST's RGB share and the band
    ps.hr_axes(ax, teff_range=(3000, 6000), log_l_range=(0.5, 4.5))
    populated = stot > stot.max() * 1e-5
    with np.errstate(invalid="ignore", divide="ignore"):
        rgb_share = np.where(populated, 100 * smooth[2] / stot, np.nan)
    mesh = ax.pcolormesh(10 ** t_edges, l_edges, rgb_share.T, cmap=ps.SEQUENTIAL, vmin=0, vmax=100, shading="flat",
                         rasterized=True, zorder=1)
    ax.contour(tc, lc, np.nan_to_num(rgb_share).T, levels=[50], colors="w", linewidths=1.2, zorder=2)
    outlines(ax)
    ax.plot([], [], color="w", lw=1.2, label=r"RGB 50\,\%")
    ax.plot([], [], color=ps.COLOURS[1], lw=2.2, label="T1's band")
    ax.plot([], [], color="k", ls="--", lw=1.5, label="The box before")
    ax.legend(loc="upper left", fontsize=9, frameon=True, facecolor="0.85")
    fig.colorbar(mesh, ax=ax, label="RGB share of the stars [\\%]", pad=0.02)
    ax.set_title("MIST: share of RGB stars")
    save(fig, "dr29b_band_mist.pdf")

    # dr30: each phase's share, so that where the phases mix is seen (2026-12-03), around the band
    fig = plt.figure(figsize=(ps.WIDTH, 6.9))      # four square panels at full width (2026-12-03)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.05], wspace=0.08, hspace=0.14)
    axs = np.array([[fig.add_subplot(gs[i, j]) for j in range(2)] for i in range(2)])
    for a, (p, name) in zip(axs.flat, PHASES.items(), strict=True):
        ps.hr_axes(a, teff_range=(3000, 5600), log_l_range=(1.5, 4.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            sh = np.where(populated, 100 * smooth[p] / stot, np.nan)
        mesh = a.pcolormesh(10 ** t_edges, l_edges, sh.T, cmap=ps.SEQUENTIAL_LIGHT, vmin=0, vmax=100, shading="flat",
                            rasterized=True, zorder=1)
        a.contour(tc, lc, np.nan_to_num(sh).T, levels=[20], colors=ps.COLOURS[0], linewidths=1.0, zorder=2)
        ps.t1_outline(a, colour=ps.COLOURS[1], ls="-", lw=2.0)
        a.set_title(name)
    for a in axs[0]:
        a.set_xlabel("")
        a.tick_params(labelbottom=False)
    for a in axs[:, 1]:
        a.set_ylabel("")
        a.tick_params(labelleft=False)
    axs[0, 0].plot([], [], color=ps.COLOURS[0], lw=1.0, label=r"20\,\% contour")
    axs[0, 0].plot([], [], color=ps.COLOURS[1], lw=2.0, label="T1's band")
    axs[0, 0].legend(loc="upper left", fontsize=8, frameon=True)
    fig.colorbar(mesh, cax=fig.add_subplot(gs[:, 2]), label="Share of the stars in the pixel [\\%]")
    save(fig, "dr30_phase_shares.pdf")

    def pct(x):
        return f"{100 * x:.0f}"
    band_dr4 = ok & ps.t1_inside(teff, log_l)
    box_dr4 = ok & (log_l >= l0) & (log_l <= l1) & (teff >= b0) & (teff <= b1)
    nums.update(drbBoxRgb=pct(share["box"]["RGB"]), drbBoxHe=pct(share["box"]["Core-He burning"]),
                drbBoxEagb=pct(share["box"]["Early AGB"]), drbBoxTpagb=pct(share["box"]["Thermally pulsing AGB"]),
                drbBandRgb=pct(share["band"]["RGB"]), drbBandHe=pct(share["band"]["Core-He burning"]),
                drbBandEagb=pct(share["band"]["Early AGB"]),
                drbBandTpagb=pct(share["band"]["Thermally pulsing AGB"]), drbBandRgbKept=pct(rgb_kept),
                drbBandStars=f"{int(band_dr4.sum()):,}".replace(",", r"\,"),
                drbBoxStars=f"{int(box_dr4.sum()):,}".replace(",", r"\,"))


def hr_compare_figure(P, nums, save):
    """dr28: the same stars on two HR diagrams, Gaia's (FLAME's luminosity against GSP-Phot's T_eff, as dr27) and our
    thermometer's (ℓ, T_eff; the stars it fitted), on the same axes with the isochrones and T1's box; the numbers: the
    stars in the box by each scale, and our T_eff less GSP-Phot's (median and robust spread)."""
    import plot_style as ps
    if not (P.get("parameters") and P["parameters"].exists() and P["thermometer"].exists()):
        return
    with np.load(P["thermometer"]) as z:
        th = {k: np.asarray(z[k]) for k in ("source_id", "ell", "tau", "status")}
    with np.load(P["parameters"]) as z:
        gp = {k: np.asarray(z[k]) for k in ("source_id", "teff_gspphot", "lum_flame")}
    fitted = th["status"].astype(int) == 0
    sid = th["source_id"].astype(np.int64)[fitted]
    t_ours, l_ours = 10 ** th["tau"].astype(float)[fitted], th["ell"].astype(float)[fitted]
    gsid = gp["source_id"].astype(np.int64)
    order = np.argsort(gsid)
    pos = np.clip(np.searchsorted(gsid[order], sid), 0, max(gsid.size - 1, 0))
    hit = gsid[order][pos] == sid
    t_gaia = np.where(hit, gp["teff_gspphot"].astype(float)[order][pos], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        l_gaia = np.where(hit, np.log10(gp["lum_flame"].astype(float)[order][pos]), np.nan)
    for t, ll, title, name in ((t_gaia, l_gaia, "Gaia DR4 (GSP-Phot, FLAME)", "dr28a_hr_gaia.pdf"),
                               (t_ours, l_ours, "Our thermometer", "dr28b_hr_ours.pdf")):
        ok = np.isfinite(t) & np.isfinite(ll)
        fig, ax = ps.hr_figure()                     # each its own square, full width (2026-12-03)
        ps.hr_axes(ax, teff_range=(3000, 6000), log_l_range=(0.5, 4.5))
        ps.hr_density(ax, t[ok], ll[ok], bins=(200, 200))
        ps.hr_isochrones(ax, HR_ISOCHRONES)
        ps.t1_outline(ax)
        ax.set_title(title)
        save(fig, name)

    def inside(t, ll):
        return np.isfinite(t) & np.isfinite(ll) & ps.t1_inside(t, ll)
    both = np.isfinite(t_gaia)
    d = (t_ours - t_gaia)[both]
    nums.update(drbHrOursStars=f"{int(fitted.sum()):,}".replace(",", r"\,"),
                drbHrOursInside=f"{int(inside(t_ours, l_ours).sum()):,}".replace(",", r"\,"),
                drbHrGaiaInside=f"{int(inside(t_gaia, l_gaia).sum()):,}".replace(",", r"\,"),
                drbHrBothInside=f"{int((inside(t_ours, l_ours) & inside(t_gaia, l_gaia)).sum()):,}".replace(",", r"\,"),
                drbTeffOffset=f"{np.nanmedian(d):+.0f}" if d.size else "--",
                drbTeffSpread=f"{1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d))):.0f}" if d.size else "--")


RX_SOURCES = (("rvsxp_teff", "RVS/XP"), ("rvsxp_rvs_teff", "RVS only"), ("rvsxp_xp_teff", "XP only"))
RX_METALS = (("gspspec", "GSP-Spec, clean"), ("rvsxp_m_h", "RVS/XP"), ("rvsxp_rvs_m_h", "RVS only"),
             ("rvsxp_xp_m_h", "XP only"))
RX_WORDS = {"ours": "Ours", "gspphot": "Phot", "rvsxp_teff": "Rx", "rvsxp_rvs_teff": "Rvs", "rvsxp_xp_teff": "Xp",
            "gspspec": "Spec", "rvsxp_m_h": "Rx", "rvsxp_rvs_m_h": "Rvs", "rvsxp_xp_m_h": "Xp"}


def _by_id(sid, table_sid):
    """Each of ``sid``'s row in ``table_sid`` (−1 where absent)."""
    order = np.argsort(table_sid)
    pos = np.clip(np.searchsorted(table_sid[order], sid), 0, max(table_sid.size - 1, 0))
    return np.where(table_sid[order][pos] == sid, order[pos], -1)


def rvsxp_figures(P, nums, save):
    """dr38 and dr39 (2026-12-03, Alexandre: "an HR diagram with [thermometer v3] and also the RVS T_eff, we're probably
    going to use that"; "there is RVS metallicity, which is probably much better than GSP"): the RVS and XP spectra
    fits' labels (``dr4-rvsxp-labels-v0``, study 83) beside our thermometer. dr38a/b: the HR diagram with our T_eff and
    with RVS/XP's, both at our ℓ (computed with our T_eff's bolometric correction); dr38c: RVS/XP's T_eff less ours, the
    median in each pixel. dr39: [M/H] against APOGEE DR17 and GALAH DR4 (``stars.metallicity``'s readers and cuts) by
    the reference's T_eff, for clean GSP-Spec (the thermometer's) and RVS/XP's three solutions; dr40: T_eff the same way,
for our thermometer, GSP-Phot and RVS/XP's three solutions. Numbers ``drbRx…``:
    T_eff and [M/H] offsets and robust spreads against the surveys, in T1's band."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    import study_support as support
    from scipy.stats import binned_statistic_2d

    from gaia_asteroseismology.stars import metallicity as mt
    if not (P.get("rvsxp") and P["rvsxp"].exists() and P["thermometer"].exists() and P["precut"].exists()):
        return
    with np.load(P["thermometer"]) as z:
        th = {k: np.asarray(z[k]) for k in ("source_id", "ell", "tau", "status", "feh_measured", "feh_source")}
    with np.load(P["rvsxp"]) as z:
        lab = {k: np.asarray(z[k]) for k in ("source_id", *(c for c, _ in RX_SOURCES), *(c for c, _ in RX_METALS[1:]))}
    with np.load(P["precut"]) as z:
        pre = {k: np.asarray(z[k]) for k in ("source_id", "dr3_source_id")}
    fitted = th["status"].astype(int) == 0
    sid = th["source_id"].astype(np.int64)[fitted]
    ell = th["ell"].astype(float)[fitted]
    t_ours = 10 ** th["tau"].astype(float)[fitted]
    row = _by_id(sid, lab["source_id"].astype(np.int64))
    have = row >= 0
    col = {c: np.where(have, lab[c].astype(float)[np.maximum(row, 0)], np.nan) for c in lab if c != "source_id"}
    t_rx = col["rvsxp_teff"]
    for t, title, name in ((t_ours, "Our thermometer (v3)", "dr38a_hr_thermometer_v3.pdf"),
                           (t_rx, r"RVS/XP $T_{\rm eff}$, our luminosity", "dr38b_hr_rvsxp.pdf")):
        ok = np.isfinite(t) & np.isfinite(ell)
        fig, ax = ps.hr_figure()
        ps.hr_axes(ax, teff_range=(3000, 6000), log_l_range=(0.5, 4.5))
        ps.hr_density(ax, t[ok], ell[ok], bins=(200, 200))
        ps.hr_isochrones(ax, HR_ISOCHRONES)
        ps.t1_outline(ax)
        ax.set_title(title)
        save(fig, name)
    ok = np.isfinite(t_rx) & np.isfinite(ell)
    t_edges = np.geomspace(3000, 6000, 121)
    l_edges = np.linspace(0.5, 4.5, 121)
    med, _, _, _ = binned_statistic_2d(t_rx[ok], ell[ok], (t_rx - t_ours)[ok], "median", [t_edges, l_edges])
    cnt, _, _, _ = binned_statistic_2d(t_rx[ok], ell[ok], None, "count", [t_edges, l_edges])
    med[cnt < 10] = np.nan
    fig, ax = ps.hr_figure()
    ps.hr_axes(ax, teff_range=(3000, 6000), log_l_range=(0.5, 4.5))
    mesh = ax.pcolormesh(t_edges, l_edges, med.T, cmap=ps.DIVERGING, vmin=-250, vmax=250, shading="flat")
    fig.colorbar(mesh, ax=ax, label=r"RVS/XP $T_{\rm eff}$ less ours [K]")
    ps.t1_outline(ax)
    ax.set_title(r"RVS/XP less our $T_{\rm eff}$ (median a pixel)")
    save(fig, "dr38c_hr_rvsxp_less_ours.pdf")
    band = ps.t1_inside(t_ours, ell)
    d = (t_rx - t_ours)[band & np.isfinite(t_rx)]
    nums.update(drbRxStars=f"{int(have.sum()):,}".replace(",", r"\,"), drbRxFitted=f"{int(fitted.sum()):,}".replace(",", r"\,"),
                drbRxLessOurs=f"{np.median(d):+.0f}", drbRxLessOursSpread=f"{1.4826 * np.median(np.abs(d - np.median(d))):.0f}")
    # the T_eff and [M/H] against the surveys, matched by DR3 id, in T1's band (by our T_eff and ℓ)
    dr3 = np.where((r := _by_id(sid, pre["source_id"].astype(np.int64))) >= 0,
                   pre["dr3_source_id"].astype(np.int64)[np.maximum(r, 0)], -1)
    gsp_spec = np.where(th["feh_source"].astype(int)[fitted] == 1, th["feh_measured"].astype(float)[fitted], np.nan)
    teffs = {"ours": t_ours, **{c: col[c] for c, _ in RX_SOURCES}}
    if P.get("parameters") and P["parameters"].exists():
        with np.load(P["parameters"]) as z:
            gp = {k: np.asarray(z[k]) for k in ("source_id", "teff_gspphot")}
        g = _by_id(sid, gp["source_id"].astype(np.int64))
        teffs["gspphot"] = np.where(g >= 0, gp["teff_gspphot"].astype(float)[np.maximum(g, 0)], np.nan)
    metals = {"gspspec": gsp_spec, **{c: col[c] for c, _ in RX_METALS[1:]}}
    surveys = support.DATA / "reference_surveys"
    refs = {"Apogee": mt.read_apogee(surveys / "allStarLite-dr17-synspec_rev1.fits"),
            "Galah": mt.read_galah(surveys / "galah_dr4_allstar_240705.fits")}
    mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))  # noqa: E731
    bins = ((3300, 3700), (3700, 4000), (4000, 4300), (4300, 4600), (4600, 4900), (4900, 5300))
    fig, ax = plt.subplots(2, 2, figsize=(ps.WIDTH, 0.8 * ps.WIDTH), sharex=True)
    fig_t, ax_t = plt.subplots(2, 2, figsize=(ps.WIDTH, 0.8 * ps.WIDTH), sharex=True)     # dr40: the same for T_eff
    t_labels = {"ours": "Our thermometer (v3)", "gspphot": "GSP-Phot", **dict(RX_SOURCES)}
    t_colours = {"ours": "k", "gspphot": ps.COLOURS[4], "rvsxp_teff": ps.COLOURS[1], "rvsxp_rvs_teff": ps.COLOURS[2],
                 "rvsxp_xp_teff": ps.COLOURS[3]}
    for j, (word, ref) in enumerate(refs.items()):
        k = _by_id(dr3, ref.source_id.astype(np.int64))
        m = (k >= 0) & band
        t_ref = np.where(k >= 0, ref.teff[np.maximum(k, 0)], np.nan)
        m_ref = np.where(k >= 0, ref.m[np.maximum(k, 0)], np.nan)
        nums[f"drbRx{word}N"] = f"{int(m.sum()):,}".replace(",", r"\,")
        for name, t in teffs.items():
            dd = (t - t_ref)[m & np.isfinite(t)]
            if dd.size > 20:
                nums[f"drbRxTeff{RX_WORDS[name]}{word}"] = f"{np.median(dd):+.0f}"
                nums[f"drbRxTeff{RX_WORDS[name]}{word}Sd"] = f"{mad(dd):.0f}"
            x, off, sd = [], [], []
            for lo, hi in bins:
                sel = m & np.isfinite(t) & (t_ref >= lo) & (t_ref < hi)
                if sel.sum() > 20:
                    e = (t - t_ref)[sel]
                    x.append(0.5 * (lo + hi))
                    off.append(np.median(e))
                    sd.append(mad(e))
            style = {"lw": 2.2, "ls": "--"} if name == "ours" else {}
            ax_t[0, j].plot(x, off, "o-", color=t_colours[name], label=t_labels[name], **style)
            ax_t[1, j].plot(x, sd, "o-", color=t_colours[name], **style)
        ax_t[0, j].axhline(0, color="0.5", lw=1)
        ax_t[0, j].set_title(f"Against {ref.name}")
        ax_t[1, j].set_xlabel(r"Reference $T_{\rm eff}$ [K]")
        ax_t[1, j].set_ylim(bottom=0)
        for c, (name, label) in enumerate(RX_METALS):
            v = metals[name]
            dd = (v - m_ref)[m & np.isfinite(v)]
            if dd.size > 20:
                nums[f"drbRxMetal{RX_WORDS[name]}{word}"] = f"{np.median(dd):+.2f}"
                nums[f"drbRxMetal{RX_WORDS[name]}{word}Sd"] = f"{mad(dd):.2f}"
                nums[f"drbRxMetal{RX_WORDS[name]}Cover"] = f"{100 * np.mean(np.isfinite(v[band])):.0f}"
            x, off, sd = [], [], []
            for lo, hi in bins:
                sel = m & np.isfinite(v) & (t_ref >= lo) & (t_ref < hi)
                if sel.sum() > 20:
                    e = (v - m_ref)[sel]
                    x.append(0.5 * (lo + hi))
                    off.append(np.median(e))
                    sd.append(mad(e))
            ax[0, j].plot(x, off, "o-", color=ps.COLOURS[c], label=label)
            ax[1, j].plot(x, sd, "o-", color=ps.COLOURS[c])
        ax[0, j].axhline(0, color="0.5", lw=1)
        ax[0, j].set_title(f"Against {ref.name}")
        ax[1, j].set_xlabel(r"Reference $T_{\rm eff}$ [K]")
    ax[0, 0].set_ylabel(r"[M/H] offset [dex]")
    ax[1, 0].set_ylabel("Robust scatter [dex]")
    ax[1, 0].set_ylim(bottom=0)
    ax[1, 1].set_ylim(bottom=0)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    save(fig, "dr39_metallicity_rvsxp.pdf")
    ax_t[0, 0].set_ylabel(r"$T_{\rm eff}$ offset [K]")
    ax_t[1, 0].set_ylabel("Robust scatter [K]")
    fig_t.legend(*ax_t[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    save(fig_t, "dr40_teff_rvsxp.pdf")


# ---- D1 ------------------------------------------------------------------------------------------------------------
def thermometer_figure(P, nums, save):
    import matplotlib.pyplot as plt
    import plot_style as ps
    from scipy import stats
    W, C = ps.WIDTH, ps.COLOURS
    if not P["thermometer"].exists():
        return
    with np.load(P["thermometer"]) as z:
        t = {k: np.asarray(z[k]) for k in z.files if k != "cov"}
    status = t["status"].astype(int)
    fig, ax2 = plt.subplots(1, 2, figsize=(W, 3.1), gridspec_kw={"wspace": 0.62})
    hr_fig, hr_ax = ps.hr_figure()                  # dr14b: the HR diagram, square, full width (2026-12-03)
    ax = [ax2[0], ax2[1], hr_ax]
    counts = [int(np.sum(status == i)) for i in range(len(THERMO_STATUS))]
    ax[0].barh(range(len(counts)), [max(n, 0.8) for n in counts], color=C[0])   # a log axis: the zeros as stubs
    for i, n in enumerate(counts):
        ax[0].text(max(n, 1), i, f" {n:,}".replace(",", r"\,"), va="center", fontsize=9)
    ax[0].set_yticks(range(len(counts)), [THERMO_WORDS[k] for k in THERMO_STATUS], fontsize=10)
    ax[0].set(xscale="log", xlabel="Number of stars", xlim=(0.8, 50 * max(max(counts), 1)))
    ax[0].minorticks_off()
    ax[0].invert_yaxis()
    fitted = status == 0
    if "chi2" in t and np.isfinite(t["chi2"][fitted]).any():
        dof = np.maximum(t["n_bands"][fitted] - 3, 1)      # the offset ĉ, T_eff and A₀ fitted (the best grid point)
        pit = stats.chi2.cdf(t["chi2"][fitted], dof)
        ax[1].hist(pit[np.isfinite(pit)], np.linspace(0, 1, 11), color=C[1])
        ax[1].axhline(np.isfinite(pit).sum() / 10, color="k", ls="--", lw=1.2)
        ax[1].set(xlabel=r"$\chi^2$ quantile ($n_{\rm bands}-3$ dof)", ylabel="Number of stars")
        nums.update(drbThermoChiTail=f"{100 * np.mean(pit[np.isfinite(pit)] > 0.99):.1f}")
    else:
        ax[1].text(0.5, 0.5, r"no $\chi^2$ in this file", ha="center", va="center", transform=ax[1].transAxes)
        ax[1].set_axis_off()
    teff = 10 ** t["tau"].astype(float)
    ell = t["ell"].astype(float)
    ok = fitted & np.isfinite(teff) & np.isfinite(ell)
    cool = teff < COOL_TEFF
    ps.hr_axes(ax[2], teff_range=(3000, 6000), log_l_range=(0.5, 4.5))   # every HR diagram: log spacing, kelvin ticks
    if ok.sum() > 2000:
        ps.hr_density(ax[2], teff[ok], ell[ok], bins=(200, 160))
    else:
        ax[2].scatter(teff[ok & ~cool], ell[ok & ~cool], s=8, color=C[0], label="Kept")
        ax[2].scatter(teff[ok & cool], ell[ok & cool], s=8, color=C[3], label=rf"$T_{{\rm eff}}<{COOL_TEFF:.0f}$ K")
        ax[2].legend(loc="upper left", fontsize=9)
    ps.t1_outline(ax[2])
    save(fig, "dr14_thermometer.pdf")
    save(hr_fig, "dr14b_thermometer_hr.pdf")
    inside = ok & ps.t1_inside(teff, ell)
    nums.update(drbThermoStars=str(status.size), drbThermoFitted=str(int(fitted.sum())),
                drbThermoInside=str(int(inside.sum())), drbThermoCool=str(int(np.sum(ok & cool))))


METAL_SOURCES = (("mh_gspspec", "GSP-Spec"), ("mh_gspspec_clean", "GSP-Spec, clean flags"), ("mh_gspphot", "GSP-Phot"))
METAL_BINS = (("3300-4000", 3650), ("4000-4500", 4250), ("4500-5200", 4850))


def metallicity_figure(P, nums, save):
    import matplotlib.pyplot as plt
    import plot_style as ps
    W, C = ps.WIDTH, ps.COLOURS
    if not P["metallicity"].exists():
        return
    s = json.loads(P["metallicity"].read_text())
    refs = sorted({r for v in s["sources"].values() for r in v["against"]})
    fig, ax = plt.subplots(2, len(refs), figsize=(W, 4.6), sharex=True, squeeze=False)
    for j, ref in enumerate(refs):
        for c, (name, label) in enumerate(METAL_SOURCES):
            if name not in s["sources"] or ref not in s["sources"][name]["against"]:
                continue
            d = s["sources"][name]["against"][ref]
            x = [m for b, m in METAL_BINS if b in d]
            ax[0, j].plot(x, [d[b]["offset"] for b, _ in METAL_BINS if b in d], "o-", color=C[c],
                          label=f"{label} ({100 * s['sources'][name]['coverage']:.0f}\\%)")
            ax[1, j].plot(x, [d[b]["scatter"] for b, _ in METAL_BINS if b in d], "o-", color=C[c])
        ax[0, j].axhline(0, color="0.5", lw=1)
        ax[0, j].set_title(f"Against {ref.upper()}")
        ax[1, j].set_xlabel(r"Reference $T_{\rm eff}$ [K]")
    ax[0, 0].set_ylabel("Offset [dex]")
    ax[1, 0].set_ylabel("Robust scatter [dex]")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0),
               title="Source (its coverage of the list)")
    save(fig, "dr15_metallicity.pdf")
    nums.update(drbMetalList=f"{s.get('list', 0):,}".replace(",", r"\,"))
    src = s["sources"]
    if "mh_gspspec_clean" in src:                       # the source the thermometer uses (v2, 2026-12-03)
        clean = src["mh_gspspec_clean"]
        nums.update(drbMetalCleanCoverage=f"{100 * clean['coverage']:.0f}")
        for ref, word in (("apogee", "Apogee"), ("galah", "Galah")):
            d = clean["against"].get(ref, {})
            if "all" in d:
                nums.update({f"drbMetalClean{word}N": f"{d['all']['n']:,}".replace(",", r"\,"),
                             f"drbMetalClean{word}Offset": f"{d['all']['offset']:+.2f}",
                             f"drbMetalClean{word}Scatter": f"{d['all']['scatter']:.2f}",
                             f"drbMetalClean{word}Pull": f"{d['all']['pull']:.1f}"})
            for b, w in (("3300-4000", "Cool"), ("4500-5200", "Warm")):
                if b in d:
                    nums[f"drbMetalClean{word}{w}Offset"] = f"{d[b]['offset']:+.2f}"
                    nums[f"drbMetalClean{word}{w}N"] = f"{d[b]['n']:,}".replace(",", r"\,")
    if "mh_gspphot" in src and "all" in src["mh_gspphot"]["against"].get("apogee", {}):
        d = src["mh_gspphot"]["against"]["apogee"]["all"]
        nums.update(drbMetalPhotApogeeOffset=f"{d['offset']:+.2f}", drbMetalPhotApogeeScatter=f"{d['scatter']:.2f}",
                    drbMetalPhotApogeePull=f"{d['pull']:.1f}")


def pilot_figure(P, nums, save):
    import matplotlib.pyplot as plt
    import plot_style as ps
    W = ps.WIDTH
    if not (P["pilot"].exists() and P["pilot_summary"].exists()):
        return
    s = json.loads(P["pilot_summary"].read_text())
    snr_edges = [float(v) for v in str(s.get("strata", "0,1e9")).split(",")]
    ep_edges = [float(v) for v in str(s.get("epoch_strata", "0,1e9")).split(",")]
    n_s, n_e = len(snr_edges) - 1, len(ep_edges) - 1
    eligible = np.reshape(s["eligible_per_cell"], (n_e, n_s))
    drawn = np.reshape(s["drawn_per_cell"], (n_e, n_s))
    with np.load(P["pilot"]) as z:
        sid, cell, scale, g_snr = (np.asarray(z[k]) for k in ("source_id", "cell", "scale", "snr"))
    inside_share = np.full((n_e, n_s), np.nan)
    if P["thermometer"].exists():
        with np.load(P["thermometer"]) as z:
            ell = lookup(sid, z["source_id"], z["ell"])
            teff = 10 ** lookup(sid, z["source_id"], z["tau"])
        inside = ps.t1_inside(teff, ell)
        for c in range(n_e * n_s):
            m = cell == c
            if m.any():
                inside_share[c // n_s, c % n_s] = 100 * np.mean(inside[m])
        nums.update(drbPilotInsidePercent=f"{100 * np.mean(inside):.0f}")
    rows = [f"{ep_edges[i]:g}--{ep_edges[i + 1]:g}" if ep_edges[i + 1] < 1e8 else rf"$\geq {ep_edges[i]:g}$"
            for i in range(n_e)]
    cols = [f"{snr_edges[i]:g}--{snr_edges[i + 1]:g}" if snr_edges[i + 1] < 1e8 else rf"$\geq{snr_edges[i]:g}$"
            for i in range(n_s)]
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.2 + 0.35 * n_e), sharey=True)
    heat(ax[0], eligible, rows, cols, cmap="Blues")
    heat(ax[1], drawn, rows, cols, cmap="Greens")
    heat(ax[2], inside_share, rows, cols, cmap="RdYlGn", vmin=0, vmax=100)
    for a, title in zip(ax, ("Eligible stars", "Drawn for the pilot", r"Inside T1's box [\%]"), strict=True):
        a.set_title(title)
        a.set_xlabel("Signal-to-noise ratio")
        a.tick_params(axis="x", labelrotation=45 if n_s > 2 else 0)
    ax[0].set_ylabel("G-band epochs")
    save(fig, "dr16_pilot_cells.pdf")
    nums.update(drbPilotZeroExcessPercent=f"{100 * np.mean(np.asarray(scale) == 0):.0f}",
                drbOverScale=str(s.get("over_scale", "")), drbFewRows=str(s.get("few_rows", "")))


def candidates_figure(P, nums, save):
    """dr24: every star pilot-select measured (``pilot/candidates.npz``): the S/N of all of them against the drawn, and
    by G and colour the share with no excess variance (ŝ_G = 0: the light curve's variance below its errors and the
    jitter) and the share rejected for too large an excess (ŝ_G > max_scale). Too many zeros: the jitter j₀ is too high;
    none, and stars piled just above zero: too low."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    W, C = ps.WIDTH, ps.COLOURS
    if not P["candidates"].exists():
        return
    with np.load(P["candidates"]) as z:
        c = {k: np.asarray(z[k]) for k in z.files}
    g, colour, scale, snr = (c[k].astype(float) for k in ("G", "bp_rp", "scale", "snr"))
    drawn, over = c["drawn"].astype(bool), c["over_scale"].astype(bool)
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.9), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    pos = snr[np.isfinite(snr) & (snr > 0)]
    if pos.size:
        bins = np.geomspace(max(pos.min(), 1e-3), pos.max(), 40)
        ax[0].hist(pos, bins, color=C[0], alpha=0.5, label=f"All ({pos.size:,})".replace(",", r"\,"))
        ax[0].hist(snr[drawn & (snr > 0)], bins, histtype="step", lw=2, color=C[1], label="Drawn")
        ax[0].set(xscale="log", yscale="log", xlabel="Signal-to-noise ratio", ylabel="Number of stars")
        ax[0].set_ylim(top=ax[0].get_ylim()[1] * 30)
        ax[0].legend(loc="upper right", fontsize=9)
    edges = np.array([8.0, 9.0, 10.0, 11.0, 12.0, 13.0])
    centre = 0.5 * (edges[1:] + edges[:-1])
    colour_bins = ((None, 1.3, r"$G_{BP}-G_{RP}<1.3$"), (1.3, 1.8, "1.3--1.8"), (1.8, None, r"$>1.8$"))
    for j, (lo, hi, lab) in enumerate(colour_bins):
        m = (colour >= (lo if lo is not None else -np.inf)) & (colour < (hi if hi is not None else np.inf))
        k = np.digitize(g, edges) - 1
        zero = [100 * np.mean(scale[m & (k == i) & ~over] == 0) if np.sum(m & (k == i) & ~over) >= 20 else np.nan
                for i in range(len(centre))]
        rej = [100 * np.mean(over[m & (k == i)]) if np.sum(m & (k == i)) >= 20 else np.nan for i in range(len(centre))]
        ax[1].plot(centre, zero, "o-", color=C[j], label=lab)
        ax[2].plot(centre, rej, "o-", color=C[j])
    ax[1].set(xlabel="G magnitude", ylabel=r"No excess variance [\%]")
    fig.legend(*ax[1].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.66, 0.0), ncol=3, fontsize=9)
    ax[2].set(xlabel="G magnitude", ylabel=r"Excess above the cut [\%]")
    save(fig, "dr24_candidates.pdf")
    nums.update(drbCandidates=f"{g.size:,}".replace(",", r"\,"),
                drbCandZeroPercent=f"{100 * np.mean(scale[~over] == 0):.0f}",
                drbCandOverPercent=f"{100 * np.mean(over):.1f}")


# ---- D2: the per-star stage ----------------------------------------------------------------------------------------
def read_stage(path):
    """A stage file for the book's figures, **without the held-out lune's stars** (the runbook's D2: every look uses the
    stars outside it; ``held_out_sky.held_out_by_sky``) unless ``DR4_BOOK_UNVEIL=1`` (after the model is frozen). Only the
    per-star rows are dropped: their cells and draws are reached by each row's own start and count, so the others' stay
    valid. The number dropped is in ``stage["attrs"]["held_out_hidden"]``."""
    import os

    from gaia_asteroseismology.star_inference import star_stage as ss
    from gaia_asteroseismology.validation.held_out_sky import held_out_by_sky
    stage = ss.read(path)
    st = stage.get("stars")
    if os.environ.get("DR4_BOOK_UNVEIL") == "1" or not st or "source_id" not in st:
        return stage
    keep = ~held_out_by_sky(np.asarray(st["source_id"], np.int64), "test")
    stage["stars"] = {k: np.asarray(v)[keep] for k, v in st.items()}
    stage["attrs"] = {**stage.get("attrs", {}), "held_out_hidden": int((~keep).sum())}
    return stage


def _stage(path):
    return read_stage(path) if path.exists() else None


def _pilot_cols(P, sid):
    """Each stage star's pilot cell, S/N and G epochs (NaN where absent)."""
    if not P["pilot"].exists():
        return {k: np.full(len(sid), np.nan) for k in ("cell", "snr", "n_g")}
    with np.load(P["pilot"]) as z:
        return {k: lookup(sid, z["source_id"], z[k]) for k in ("cell", "snr", "n_g")}


def stage_figures(P, nums, save):
    import matplotlib.pyplot as plt
    import plot_style as ps

    from gaia_asteroseismology.conventions import per_day_to_microhertz
    from gaia_asteroseismology.star_inference import star_stage as ss
    W, C = ps.WIDTH, ps.COLOURS
    after, before = _stage(P["stars"]), _stage(P["stars_rung0"])
    if after is None:
        return
    st = after["stars"]
    sid = np.asarray(st["source_id"], np.int64)
    status = stage_status(st)
    flagged = np.isin(status, ("flagged", "failed"))
    pil = _pilot_cols(P, sid)
    cell_e = epoch_cell(pil["n_g"])
    # dr17: flagged share by epoch cell and S/N, before and after rung 1; the retried stars' k̂
    if before is not None:
        b = before["stars"]
        b_flag = lookup(sid, b["source_id"], np.isin(stage_status(b), ("flagged", "failed")).astype(float))
        b_khat = lookup(sid, b["source_id"], b["k_hat"])
        rung = np.asarray(st["rung"], int)
        fig, ax = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1.3, 1]})
        snr = pil["snr"]
        snr_edges = np.array([0, 0.3, 1, 3, np.inf])
        k = np.digitize(snr, snr_edges) - 1
        labels = ["$<0.3$", "0.3--1", "1--3", r"$>3$"]
        x = np.arange(len(labels))
        for j, (f, lab) in enumerate(((b_flag, "4096 draws"), (flagged.astype(float), "After rung 1"))):
            share = [100 * np.nanmean(f[k == i]) if np.any(k == i) else np.nan for i in range(len(labels))]
            ax[0].bar(x + 0.38 * (j - 0.5), share, 0.38, color=C[j], label=lab)
        ax[0].set_xticks(x, labels)
        ax[0].minorticks_off()
        ax[0].set(xlabel="Signal-to-noise ratio", ylabel=r"Flagged or failed [\%]")
        ax[0].legend(loc="upper left")
        r = rung == 1
        kh = np.asarray(st["k_hat"], float)
        ax[1].scatter(b_khat[r], kh[r], s=18, color=C[3])
        lim = [min(np.nanmin(b_khat[r], initial=0), -0.2), max(np.nanmax(b_khat[r], initial=1.5), 1.5)]
        ax[1].plot(lim, lim, color="0.5", lw=1)
        ax[1].axhline(0.7, color="k", ls="--", lw=1)
        ax[1].axvline(0.7, color="k", ls="--", lw=1)
        ax[1].set(xlabel=r"$\hat k$ at 4096 draws", ylabel=r"$\hat k$ at 16384 draws", xlim=lim, ylim=lim)
        save(fig, "dr17_flags.pdf")
        nums.update(drbFlaggedBefore=str(int(np.nansum(b_flag))), drbFlaggedAfter=str(int(flagged.sum())),
                    drbRecovered=str(int(np.sum(r & ~flagged))))
    # dr18: the faint-star pull
    if P["thermometer"].exists():
        with np.load(P["thermometer"]) as z:
            ell, tau = lookup(sid, z["source_id"], z["ell"]), lookup(sid, z["source_id"], z["tau"])
        numax = np.asarray(st["numax_50"], float)
        res = textbook_residual(numax, ell, tau, ~flagged)
        g = np.asarray(st["G"], float)
        edges = g_bins(g[np.isfinite(g)], 4)
        kb = np.clip(np.digitize(g, edges[1:-1]), 0, 3)
        fig, ax = plt.subplots(figsize=(0.7 * W, 3.0))
        for j, (mask, lab, colour) in enumerate(((~flagged, "Kept", C[0]), (flagged, "Flagged or failed", C[3]))):
            med, lo, hi = [], [], []
            for i in range(4):
                v = res[mask & (kb == i) & np.isfinite(res)]
                if v.size >= 3:
                    m, e = np.median(v), 1.2533 * np.std(v) / np.sqrt(v.size)
                else:
                    m, e = np.nan, np.nan
                med.append(m)
                lo.append(e)
            ax.errorbar(np.arange(4) + 0.12 * (j - 0.5), med, lo, fmt="o", capsize=4, color=colour, label=lab)
            ax.scatter(kb[mask] + 0.12 * (j - 0.5) + np.random.default_rng(1).uniform(-0.08, 0.08, mask.sum()),
                       res[mask], s=6, color=colour, alpha=0.3)
        ax.axhline(0, color="0.5", lw=1)
        ax.set_xticks(range(4), [f"{edges[i]:.1f}--{edges[i + 1]:.1f}" for i in range(4)])
        ax.minorticks_off()
        ax.set(xlabel="G magnitude (equal-count bins)",
               ylabel=r"$\log_{10}\nu_{\max}$ less the" + "\n" + r"textbook scaling [dex]")
        ax.legend(loc="best")
        save(fig, "dr18_faint_pull.pdf")
        kept_bins = [res[~flagged & (kb == i) & np.isfinite(res)] for i in range(4)]
        err = [1.2533 * np.std(v) / np.sqrt(v.size) if v.size >= 3 else np.nan for v in kept_bins]
        diff = (np.median(kept_bins[3]) - np.median(kept_bins[0])) if kept_bins[0].size and kept_bins[3].size else np.nan
        sig = diff / np.hypot(err[0], err[3])
        nums.update(drbPullFaintSigma=f"{sig:+.1f}" if np.isfinite(sig) else "--",
                    drbPullFaint=f"{np.median(kept_bins[3]) - np.median(kept_bins[0]):+.2f}"
                    if kept_bins[0].size and kept_bins[3].size else "--")
    # dr19: ν_max against Gaia's sampling frequencies
    numax_uhz = per_day_to_microhertz(10 ** np.asarray(st["numax_50"], float))
    ok = np.isfinite(numax_uhz) & ~flagged
    fig, ax = plt.subplots(figsize=(W, 2.9))
    lo, hi = per_day_to_microhertz(1 / 400.0), per_day_to_microhertz(10.0)
    ax.hist(numax_uhz[ok], np.geomspace(max(np.nanmin(numax_uhz[ok]) * 0.8, lo), min(np.nanmax(numax_uhz[ok]) * 1.2, hi),
                                        40), color=C[0], label="Stars' median $\\nu_{\\max}$")
    lines = [(1 / YEAR_DAYS, "1/yr")] + [(n / PRECESSION_DAYS, f"{n}/63 d" if n == 1 else None) for n in range(1, 13)]
    lines += [(n * SPIN_PER_DAY, "spin" if n == 1 else None) for n in (1, 2)]
    xlim = (max(np.nanmin(numax_uhz[ok]) * 0.7, lo), min(np.nanmax(numax_uhz[ok]) * 1.4, hi))
    for f, lab in lines:
        uhz = per_day_to_microhertz(f)
        if xlim[0] <= uhz <= xlim[1]:
            ax.axvline(uhz, color=C[3] if lab == "spin" else "0.35", ls=":", lw=1.4, zorder=0,
                       label={"1/63 d": "Precession, $n$/63 d", "1/yr": "One year"}.get(lab, lab))
    ax.set(xscale="log", xlabel=r"$\nu_{\max}$ [$\mu$Hz]", ylabel="Number of stars", xlim=xlim)
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    save(fig, "dr19_aliases.pdf")
    # dr20: the LSP flag and the LSP periods
    period = np.full(sid.size, np.nan)
    for i in range(sid.size):
        d = ss.star_draws(after, i)
        if d["z"].shape[0]:
            lw = d["log_l"] + d["log_pi"] - d["log_q"]
            fin = np.isfinite(lw)
            if fin.any():
                period[i] = 1.0 / 10 ** weighted_median(d["z"][fin, 5], lw[fin])
    lsp_flag = np.asarray(st["lsp_flag"], bool) if "lsp_flag" in st else np.zeros(sid.size, bool)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
    share = [100 * np.mean(lsp_flag[cell_e == e]) if np.any(cell_e == e) else np.nan for e in range(3)]
    ax[0].bar(range(3), share, color=C[2])
    ax[0].set_xticks(range(3), ["Sparse", "Typical", "Rich"])
    ax[0].minorticks_off()
    ax[0].set(xlabel="Epoch cell", ylabel=r"Flagged as LSP capture [\%]")
    p = period[np.isfinite(period)]
    if p.size:
        ax[1].hist(p, np.geomspace(min(p.min() * 0.8, 0.7 * LSP_EDGE_DAYS), p.max() * 1.2, 30), color=C[4])
        ax[1].axvline(LSP_EDGE_DAYS, color="k", ls="--", lw=1.4)
        ax[1].text(LSP_EDGE_DAYS * 1.05, 0.97, "prior's\nfast edge", transform=ax[1].get_xaxis_transform(),
                   va="top", fontsize=10)
        ax[1].set(xscale="log", xlabel="Long secondary period [days]", ylabel="Number of stars")
        from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator, ScalarFormatter
        ax[1].xaxis.set_major_locator(FixedLocator([200, 300, 500, 1000, 2000]))
        ax[1].xaxis.set_major_formatter(ScalarFormatter())
        ax[1].xaxis.set_minor_locator(NullLocator())
        ax[1].xaxis.set_minor_formatter(NullFormatter())
    save(fig, "dr20_lsp.pdf")
    nums.update(drbLspFlagged=str(int(lsp_flag.sum())),
                drbLspAtEdge=str(int(np.sum(np.isfinite(period) & (period < 1.1 * LSP_EDGE_DAYS)))))
    # dr21: the fit's quality, the best draw's −2 log L per G-band row
    best = np.full(sid.size, np.nan)
    for i in range(sid.size):
        d = ss.star_draws(after, i)
        if d["log_l"].size:
            best[i] = np.nanmax(d["log_l"])
    per_row = -2 * best / pil["n_g"]
    beta = ecliptic_latitude(sid)
    colour = np.asarray(st["bp_rp"], float)
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.8), sharey=True)
    for a, x, lab in ((ax[0], np.asarray(st["G"], float), "G magnitude"),
                      (ax[1], colour, r"$G_{BP}-G_{RP}$"), (ax[2], beta, r"Ecliptic latitude $|\beta|$ [deg]")):
        a.scatter(x[~flagged], per_row[~flagged], s=10, color=C[0], label="Kept")
        a.scatter(x[flagged], per_row[flagged], s=10, color=C[3], label="Flagged or failed")
        fin = np.isfinite(x) & np.isfinite(per_row) & ~flagged
        if fin.sum() >= 12:
            e = np.nanquantile(x[fin], np.linspace(0, 1, 5))
            band = binned_band(x[fin], per_row[fin], e, q=(25, 50, 75), min_n=3)
            a.plot(0.5 * (e[1:] + e[:-1]), band[:, 1], "k-", lw=2)
        a.set_xlabel(lab)
    ax[0].set_ylabel(r"$-2\log L$ of the best draw" + "\nper G-band row")
    ax[0].legend(loc="best", fontsize=9)
    save(fig, "dr21_fit_quality.pdf")
    nums.update(drbPerRowMedian=f"{np.nanmedian(per_row[~flagged]):.2f}")


# ---- D2b and ordering ----------------------------------------------------------------------------------------------
def convergence_figure(P, nums, save, maxiter: int):
    import matplotlib.pyplot as plt
    import plot_style as ps
    W, C = ps.WIDTH, ps.COLOURS
    law = P["law"]
    rows = []
    for arm in ("fit", "fit-nosel", "fit-contam", *(f"fit-g{k}" for k in range(1, 7))):
        f = law / arm / "fit.json"
        if f.exists():
            fc = json.loads(f.read_text()).get("fit_cells", {})
            rows.append((arm, int(fc.get("iterations", 0)), bool(fc.get("converged"))))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(0.7 * W, 0.3 * len(rows) + 1.2))
    for i, (arm, it, conv) in enumerate(rows):
        ax.barh(i, it, color=C[1] if conv else C[3])
    ax.axvline(maxiter, color="k", ls="--", lw=1.4)
    ax.text(maxiter, len(rows) - 0.4, " limit", va="top", fontsize=10)
    words = {"fit": "Baseline", "fit-nosel": "No selection term", "fit-contam": "Contamination",
             "fit-g1": "G bin 1 (brightest)"}
    ax.set_yticks(range(len(rows)), [words.get(a, a.replace("fit-g", "G bin ")) for a, _, _ in rows])
    ax.minorticks_off()
    ax.invert_yaxis()
    ax.set(xlabel="Optimiser iterations")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C[1], label="Converged"), Patch(color=C[3], label="Not converged")],
              loc="lower right")
    save(fig, "dr22_convergence.pdf")
    nums.update(drbFitsConverged=str(sum(c for *_, c in rows)), drbFitsRun=str(len(rows)))


def spend_figure(P, nums, save, dry):
    """dr23: G bins × epoch cells. The list's stars in each (from the pre-cut), the stage's median A100-seconds a star,
    so the expected A100-hours for the whole cell, its flagged share and its pull."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    W = ps.WIDTH
    stage = _stage(P["stars"])
    if stage is None:
        return
    st = stage["stars"]
    sid = np.asarray(st["source_id"], np.int64)
    flagged = np.isin(stage_status(st), ("flagged", "failed"))
    g = np.asarray(st["G"], float)
    pil = _pilot_cols(P, sid)
    e = epoch_cell(pil["n_g"])
    sec = np.asarray(st["seconds"], float)
    edges = np.array([8.0, 10.5, 11.5, 12.25, 13.0])                       # fixed G bins: brightest first
    kb = np.clip(np.digitize(g, edges[1:-1]), 0, 3)
    n_list = np.full((4, 3), np.nan)
    if P["precut"].exists():
        with np.load(P["precut"]) as z:
            lg, lo = np.asarray(z["phot_g_mean_mag"], float), transits(z["phot_g_n_obs"], dry)
        inside = (lg >= T1_G[0]) & (lg <= T1_G[1])
        lk, le = np.clip(np.digitize(lg[inside], edges[1:-1]), 0, 3), epoch_cell(lo[inside])
        n_list = np.array([[np.sum((lk == i) & (le == j)) for j in range(3)] for i in range(4)], float)
    med_sec = np.array([[np.nanmedian(sec[(kb == i) & (e == j)]) if np.any((kb == i) & (e == j)) else np.nan
                         for j in range(3)] for i in range(4)])
    pooled = np.nanmedian(sec)
    hours = n_list * np.where(np.isfinite(med_sec), med_sec, pooled) / 3600
    flag = np.array([[100 * np.mean(flagged[(kb == i) & (e == j)]) if np.any((kb == i) & (e == j)) else np.nan
                      for j in range(3)] for i in range(4)])
    rows = [f"{edges[i]:g}--{edges[i + 1]:g}" for i in range(4)]
    cols = ["Sparse", "Typical", "Rich"]
    fig, ax = plt.subplots(1, 3, figsize=(W, 3.0), sharey=True)
    heat(ax[0], n_list / 1e3, rows, cols, fmt="{:.0f}", cmap="Blues")
    heat(ax[1], hours, rows, cols, fmt="{:.0f}", cmap="Oranges")
    counts = [[f"{int(np.sum(flagged[(kb == i) & (e == j)]))}/{int(np.sum((kb == i) & (e == j)))}"
               for j in range(3)] for i in range(4)]
    heat(ax[2], flag, rows, cols, cmap="Reds", vmin=0, vmax=60, texts=counts)
    for a, title in zip(ax, (r"Stars in the list [$10^3$]", "A100-hours for all", "Flagged / in the stage"), strict=True):
        a.set_title(title)
        a.set_xlabel("Epoch cell")
    ax[0].set_ylabel("G magnitude")
    save(fig, "dr23_spend.pdf")
    nums.update(drbSpendHours=f"{np.nansum(hours):,.0f}".replace(",", r"\,"),
                drbSpendSeconds=f"{pooled:.0f}")


def build_checks(P, nums, save, dry, maxiter):
    """Every check figure (module docstring), inside study 85's style."""
    list_figures(P, nums, save, dry)
    parameters_figure(P, nums, save)
    hr_compare_figure(P, nums, save)
    rvsxp_figures(P, nums, save)
    rgb_band_figure(P, nums, save)
    held_out_sky_figure(P, nums, save)
    instrument_figures(P, nums, save)
    crowding_figure(P, nums, save)
    catalogue_figure(P, nums, save)
    thermometer_figure(P, nums, save)
    metallicity_figure(P, nums, save)
    pilot_figure(P, nums, save)
    candidates_figure(P, nums, save)
    stage_figures(P, nums, save)
    convergence_figure(P, nums, save, maxiter)
    spend_figure(P, nums, save, dry)
