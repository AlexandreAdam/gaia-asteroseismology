"""
Study 118: the network's pilot's first posteriors on DR4, star by star (2026-12-03, Alexandre: "if there are posterior
fits I want to download them and plot the light curves and the corner plot in the dr4 book").

The network's pilot (``dr4-npe-pilot-v0``, study 83) fits each pilot star by NPE-IS: study 62's head proposes K = 4 096
draws z = (x, u, log₁₀ Q, s, log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L) [x = log₁₀ ν_max, u = log₁₀ ν_max/Δν, d⁻¹], each weighted
to the exact likelihood,

    w_k ∝ L(z_k) π(z_k) / q(z_k)         (``star_stage.draw_log_weights``),

with each draw's amplitude estimate Â (``a_hat``). Every draw is stored, so the posterior is the weighted draws
themselves (no cells, unlike study 112's grid). For each star:

    corner       ν_max, Δν, Q, s, the LSP's period 1/ν_L and amplitude σ_L [µHz, d, ppt] under the weights w (blue,
                 each draw's dot sized by w), over the head's proposal q, the same draws unweighted (grey)
    GP           at the heaviest draw z* and its Â: the conditional mean and standard deviation of the signal (template
                 + LSP) given the G epochs, noise from the stage's recorded instrument (``star_plots.with_noise``), as study 112's
    expected     ν_max,exp = 3090 µHz × 1.2 (T_eff / 5772 K)^3.5 / (L / L☉), the pilot's (L, T_eff) (thermometer v2)

And the proposal against the posterior, on DR4 and on the rehearsal's pilot r2 (study 66: simulated stars under DR4's
conditions, ``REHEARSAL``): per star the weighted mean of each z less the head's median, the posterior's width in
x and the share of the proposal's draws within two of those widths of its mean, the effective draws, k̂, the share
not flagged and the G rows' median error (numbers ``npfDr…``, ``npfReh…``).

An approximation for the eye, like ``star_plots``: one band, no band offsets, outliers or blend terms. The common-dimming
windows are shaded (dropped from this run's light curves, widened, study 110).

Outputs: ``data/npe_pilot_first_look/png/NNN_<source_id>.png`` for every star, ordered by log₁₀(ν_max / ν_max,exp),
and ``index.csv``; for the DR4 book ``figures/dr36_npe_pilot_numax.pdf`` (every star's ν_max against the expected, and
the effective draws) and ``figures/dr37_npe_star_<k>.pdf`` (``BOOK_STARS`` stars, half flagged, across the ν_max range:
light curve, periodogram, corner); numbers ``npf``. Reads the star stage's shards
``data/runs/dr4-npe-pilot-v0/stars/shard_*.h5`` (or the merge when there) and the pilot's ``pilot.h5``, ``pilot.npz``.

Usage: ``python studies/118_npe_pilot_first_look.py [N]`` (N: only the first N sheets).

Reference: the DR4 book, "The network's pilot: first posteriors"; the DR4 runbook (design/dr4_runbook.md).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402
import study_support as support  # noqa: E402

look = importlib.import_module("112_bright_first_look")      # the GP, the corner and the shading, shared

RUN = support.DATA / "runs" / "dr4-npe-pilot-v0"
PILOT = RUN / "pilot"
OUT = support.DATA / "npe_pilot_first_look"
BOOK_STARS = 6
WORKERS = 6


def shards() -> list[Path]:
    merged = RUN / "merge" / "stars.h5"
    return [merged] if merged.exists() else sorted((RUN / "stars").glob("shard_*.h5"))


def weighted(draws):
    """The draws with finite weight, their normalised weights and the heaviest one's index."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    lw = ss.draw_log_weights(draws)
    ok = np.isfinite(lw)
    w = np.exp(lw[ok] - lw[ok].max())
    return ok, w / w.sum(), int(np.argmax(lw))


def wquantile(v, w, q):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return np.interp(np.asarray(q) * c[-1], c, v[o])


def corner_columns(z):
    """ν_max, Δν [µHz], Q, s, the LSP's period P_L [d] and amplitude σ_L [ppt], all but s in log₁₀ (said in the
    corner's title: short labels, so the 6 × 6 corner stays legible)."""
    return ([np.log10(look.uhz(z[:, 0])), np.log10(look.uhz(z[:, 0] - z[:, 1])), z[:, 2], z[:, 3],
             -z[:, 5], z[:, 4] + np.log10(ps.PPT)],
            [r"$\nu_{\max}$", r"$\Delta\nu$", r"$Q$", r"$s$", r"$P_L$", r"$\sigma_L$"])


def corner_two(fig, spec, prop, post, w, labels, truths):
    """A corner of the network's proposal (grey, the draws unweighted) under the posterior (blue, the draws weighted
    to the exact likelihood): where the head looked against where the likelihood is."""
    n = len(post)
    sub = spec.subgridspec(n, n, hspace=0.08, wspace=0.08)
    rng = []
    for a, b in zip(prop, post, strict=True):
        lo, hi = np.percentile(np.r_[a, b], (0.5, 99.5))
        rng.append((lo - 0.05 * (hi - lo + 1e-6), hi + 0.05 * (hi - lo + 1e-6)))
    for r in range(n):
        for c in range(r + 1):
            ax = fig.add_subplot(sub[r, c])
            if r == c:
                ax.hist(prop[c], bins=40, range=rng[c], density=True, color="0.6", histtype="step", lw=1.2)
                ax.hist(post[c], bins=40, range=rng[c], weights=w, density=True, color=ps.COLOURS[0],
                        histtype="stepfilled", alpha=0.45)
                ax.set_yticks([])
            else:
                h, xe, ye = np.histogram2d(prop[c], prop[r], bins=30, range=[rng[c], rng[r]])
                ax.contour(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), h.T,
                           levels=np.percentile(h[h > 0], (50, 85)) if (h > 0).sum() > 4 else 2,
                           colors="0.55", linewidths=0.8)
                ax.scatter(post[c], post[r], s=60 * w / w.max(), color=ps.COLOURS[0], alpha=0.6, lw=0)
                ax.set_ylim(rng[r])
            if truths[c] is not None:
                ax.axvline(truths[c], color=ps.COLOURS[3], lw=1.3)
            ax.set_xlim(rng[c])
            ax.tick_params(labelsize=8)
            if r == n - 1:
                ax.set_xlabel(labels[c], fontsize=10)
            else:
                ax.set_xticklabels([])
            if c == 0 and r > 0:
                ax.set_ylabel(labels[r], fontsize=10)
            elif c > 0:
                ax.set_yticklabels([])


def sheet(stage, i, lc, info, path, book: bool = False):
    """One star's page: light curve (whole and densest 60 days) with the GP, periodogram with the model, corner."""
    import matplotlib.pyplot as plt
    import star_plots as sp
    from matplotlib.ticker import FuncFormatter, NullFormatter

    from gaia_asteroseismology.conventions import microhertz_to_per_day
    from gaia_asteroseismology.star_inference import star_stage as ss
    st = stage["stars"]
    row = {k: (v[i].decode() if isinstance(v[i], bytes) else v[i]) for k, v in st.items()}
    jitter = float(row["jitter"])
    lc = sp.with_noise(lc, stage["attrs"], int(row["source_id"]), row["G"], row["bp_rp"])
    d = ss.star_draws(stage, i)
    ok, w, best = weighted(d)
    z = d["z"][ok]
    a_best = float(d["a_hat"][best]) if np.isfinite(d["a_hat"][best]) and d["a_hat"][best] > 0 else np.nan
    g = lc["band"] == 0
    t, y = lc["t"][g], lc["y"][g]
    if np.isfinite(a_best):
        fit = {"z": d["z"][best], "amplitude": a_best, "mean": float(y.mean())}
    else:                                                 # no Â stored: Q, s, A by maximum likelihood (study 112)
        zb = d["z"][best]
        fit = look.fit_nuisances(lc, zb[0], zb[1], zb[4:])
    t_full = np.linspace(t.min() - 5, t.max() + 5, 40000)
    lo_w, hi_w = look.densest_window(t)
    t_zoom = np.linspace(lo_w, hi_w, 4000)
    full, zoom, at = (look.predict(lc, fit, tt) for tt in (t_full, t_zoom, t))
    off = ps.PPT
    q = wquantile(look.uhz(z[:, 0]), w, (0.16, 0.5, 0.84))
    with ps.style():
        fig = plt.figure(figsize=(18, 13))
        outer = fig.add_gridspec(3, 2, width_ratios=[1.3, 1.2], height_ratios=[1, 1, 1.1], hspace=0.38, wspace=0.16)
        for k, (tt, pr, ttl) in enumerate(((t_full, full, "Whole mission"), (t_zoom, zoom, "Densest 60 days"))):
            ax = fig.add_subplot(outer[k, 0])
            look.shade_windows(ax)
            m = (t >= tt.min()) & (t <= tt.max())
            ax.fill_between(ps.bjd(tt), off * (pr["mean"] - pr["sd"]), off * (pr["mean"] + pr["sd"]),
                            color=ps.COLOURS[0], alpha=0.25, lw=0, label=r"GP, $\pm 1\sigma$")
            ax.plot(ps.bjd(tt), off * pr["mean"], color=ps.COLOURS[0], lw=1.0, label="GP mean")
            if k == 1:
                ax.plot(ps.bjd(tt), off * pr["lsp"], color=ps.COLOURS[2], lw=1.0, ls="--", label="LSP part")
            ax.errorbar(ps.bjd(t[m]), off * (y[m] - fit["mean"]), off * lc["e"][g][m], fmt="o", ms=3.5, lw=0.8,
                        color="k", label=f"G epochs ({m.sum()})", zorder=5)
            ax.axhline(0, color="0.6", lw=0.8, zorder=0)
            ps.time_axis(ax, years=k == 0)
            ax.set_xlim(ps.bjd(tt.min()), ps.bjd(tt.max()))
            ax.set_ylabel(ps.FLUX_LABEL)
            ax.set_title(ttl, fontsize=12)
            ax.legend(loc="upper right", ncol=3, fontsize=9)
        ax = fig.add_subplot(outer[2, 0])
        f_uhz = np.geomspace(0.004, 25.0, 1500)
        p = sp.periodogram(t, y, microhertz_to_per_day(f_uhz))
        ax.plot(f_uhz, ps.PPT**2 * p, color="0.7", lw=0.8, label="Data")
        model = sp.model_periodogram(lc, fit["z"], microhertz_to_per_day(f_uhz))
        ax.plot(f_uhz, ps.PPT**2 * model["total"], color="k", lw=1.8,
                label=f"Model, $A$ = {ps.PPT * model['amplitude']:.2g} ppt")
        ax.plot(f_uhz, ps.PPT**2 * model["template"], color=ps.COLOURS[0], lw=1.2, ls="--", label="Template")
        ax.plot(f_uhz, ps.PPT**2 * model["lsp"], color=ps.COLOURS[2], lw=1.2, ls="--", label="LSP")
        ax.plot(f_uhz, ps.PPT**2 * model["noise"], color="0.3", lw=1.0, ls=":", label="Noise")
        ax.axvspan(q[0], q[2], color=ps.COLOURS[0], alpha=0.18, lw=0, label=r"$\nu_{\max}$, 68\,\%")
        ax.axvline(q[1], color=ps.COLOURS[0], lw=1.6)
        ax.axvline(info["expected"], color=ps.COLOURS[3], lw=1.6, ls="--", label=r"$\nu_{\max}$ expected")
        ax.set(xscale="log", yscale="log", xlim=(0.004, 25.0), xlabel=r"Frequency [$\mu$Hz]", ylabel=ps.POWER_LABEL)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(loc="lower left", fontsize=8.5, ncol=3)
        cols, labels = corner_columns(z)
        prop, _ = corner_columns(d["z"])
        fig.text(0.78, 0.885, r"$\log_{10}$ of $\nu_{\max}$, $\Delta\nu$ [µHz], $Q$, $P_L$ [d], $\sigma_L$ [ppt];  "
                 "blue: posterior, grey: the network's proposal", ha="center", fontsize=11)
        corner_two(fig, outer[:, 1], prop, cols, w, labels,
                   truths=[np.log10(info["expected"]), None, None, None, None, None])
        ess = float(row.get("is_ess", np.nan))
        k_hat = float(row.get("k_hat", np.nan))
        fig.suptitle(rf"Gaia DR4 {int(row['source_id'])}: $G$ = {float(row['G']):.2f}, S/N {info['snr']:.1f}, "
                     rf"$L$ = {info['L']:.0f} L$_\odot$, $T_{{\rm eff}}$ = {info['teff']:.0f} K;  "
                     rf"$\nu_{{\max}}$ = {q[1]:.2g} µHz (expected {info['expected']:.2g});  "
                     rf"{row['status']}, effective draws {ess:.0f}, $\hat k$ = {k_hat:.2f}, "
                     rf"jitter {ps.PPT * jitter:.2f} ppt", fontsize=12, y=0.93)
        if book:
            ps.save(fig, path.name)
        else:
            fig.savefig(path, dpi=90, bbox_inches="tight")
        plt.close(fig)
    return {"numax_16": q[0], "numax_50": q[1], "numax_84": q[2], "ess": ess, "k_hat": k_hat,
            "amplitude_ppt": ps.PPT * fit["amplitude"], "residual_rms_ppt": ps.PPT * float(np.std(at["residual"]))}


def _one(job):
    import star_plots as sp

    from gaia_asteroseismology.star_inference import star_stage as ss
    n, r, path, book = job
    stage = ss.read(r["shard"])
    lc = sp.read_light_curve(PILOT / "pilot.h5", r["source_id"])
    extra = sheet(stage, r["i"], lc, r, Path(path), book)
    print(f"{n:3d} {r['source_id']}: offset {r['offset']:+.2f} dex, ESS {extra['ess']:.0f}", flush=True)
    return {k: v for k, v in r.items() if k not in ("i", "shard")} | extra | {"png": Path(path).name}


def stars() -> list[dict]:
    """Every finished star of the shards with its pilot (L, T_eff), S/N and expected ν_max."""
    import h5py

    from gaia_asteroseismology.star_inference import star_stage as ss
    with h5py.File(PILOT / "pilot.h5") as h:
        src = h["sources"]
        pilot = {k: src[k][()] for k in ("source_id", "L", "Teff")}
    with np.load(PILOT / "pilot.npz") as f:
        snr = dict(zip(f["source_id"].tolist(), f["snr"].tolist(), strict=True))
    where = {int(s): j for j, s in enumerate(pilot["source_id"])}
    rows = []
    for shard in shards():
        st = ss.read(shard)["stars"]
        for i, sid in enumerate(np.asarray(st["source_id"], np.int64)):
            j = where[int(sid)]
            lum, teff = float(pilot["L"][j]), float(pilot["Teff"][j])
            exp = float(look.expected_numax(lum, teff))
            status = st["status"][i].decode() if isinstance(st["status"][i], bytes) else str(st["status"][i])
            rows.append({"shard": str(shard), "i": i, "source_id": int(sid), "L": lum, "teff": teff, "expected": exp,
                         "snr": float(snr.get(int(sid), np.nan)), "status": status,
                         "numax": float(look.uhz(st["numax_50"][i])), "ess": float(st["is_ess"][i]),
                         "offset": float(np.log10(look.uhz(st["numax_50"][i]) / exp)),
                         "expected_logg": float(support.spectra_expected_numax([sid])[0])})   # the spectra's log g
    rows.sort(key=lambda r: r["offset"])
    return rows


def book_stars(rows) -> list[dict]:
    """``BOOK_STARS`` stars: half among those not flagged, half among the flagged, each half spread over the fitted
    ν_max (its quantiles) (2026-12-03: 94 % of the first 855 flagged, so both kinds are shown)."""
    out = []
    for kind in (lambda r: r["status"] == "ok", lambda r: r["status"] != "ok"):
        group = sorted((r for r in rows if kind(r) and np.isfinite(r["expected"])), key=lambda r: r["numax"])
        if group:
            picks = np.unique(np.round(np.linspace(0.1, 0.9, BOOK_STARS // 2) * (len(group) - 1)).astype(int))
            out += [group[k] for k in picks]
    return out


def summary_figure(rows, key: str = "expected", name: str = "dr36_npe_pilot_numax.pdf",
                   xlabel: str = r"Expected $\nu_{\max}$ [µHz]"):
    """dr36: every star's ν_max against the expected (``key``: 1.2 M☉; ``expected_logg``: the spectra's log g, as
    ``name``), coloured by S/N; the effective draws."""
    import matplotlib.pyplot as plt
    nu = np.array([r["numax"] for r in rows])
    ex = np.array([r[key] for r in rows])
    ess = np.array([r["ess"] for r in rows])
    flagged = np.array([r["status"] != "ok" for r in rows])
    with ps.style():
        fig, ax = plt.subplots(1, 2, figsize=(ps.WIDTH, 0.5 * ps.WIDTH))
        lim = (0.01, 30)
        ax[0].plot(lim, lim, color="0.5", lw=1, ls="--")
        sc = ax[0].scatter(ex[~flagged], nu[~flagged], c=np.log10([r["snr"] for r, f in zip(rows, flagged,
                                                                                                 strict=True) if not f]),
                           s=12, cmap=ps.SEQUENTIAL, label="Not flagged")
        ax[0].scatter(ex[flagged], nu[flagged], s=16, facecolors="none", edgecolors=ps.COLOURS[3], label="Flagged")
        ax[0].set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=xlabel,
                  ylabel=r"Fitted $\nu_{\max}$ [µHz]")
        ax[0].set_box_aspect(1)
        ax[0].legend(fontsize=9, loc="upper left")
        fig.colorbar(sc, ax=ax[0], label=r"$\log_{10}$ S/N")
        ax[1].hist(ess, bins=np.geomspace(1, 4096, 30), color=ps.COLOURS[0], histtype="stepfilled", alpha=0.6)
        ax[1].set(xscale="log", xlabel="Effective draws (of 4 096)", ylabel="Stars")
        ax[1].set_box_aspect(1)
        ps.save(fig, name)


REHEARSAL = support.DATA / "runs" / "rehearsal-v1-pilot-r2"        # study 66's pilot r2: simulated, DR4's conditions
Z_NAMES = ("Numax", "U", "Q", "S", "SigmaL", "NuL", "QL")


def diagnosis(paths, pilot) -> dict:
    """The proposal against the posterior (2026-12-03): per star, the weighted mean of each z less the head's median;
    the medians over stars of that shift, the effective draws, k̂ and the share not flagged; the G rows' median error."""
    import star_plots as sp

    from gaia_asteroseismology.star_inference import star_stage as ss
    shift, ess, k_hat, ok, err, width, cover = [], [], [], [], [], [], []
    for path in paths:
        st = ss.read(path)
        rows = st["stars"]
        for i in range(len(rows["source_id"])):
            d = ss.star_draws(st, i)
            good, w, _ = weighted(d) if len(d["log_l"]) else (np.zeros(0, bool), None, 0)
            if good.sum() < 2:
                continue
            shift.append(w @ d["z"][good] - np.median(d["z"], axis=0))
            x, xw = d["z"][:, 0], d["z"][good, 0]
            sd = float(np.sqrt(w @ (xw - w @ xw) ** 2))
            width.append(sd)                            # the posterior's width in x = log₁₀ ν_max
            cover.append(float(np.mean(np.abs(x - w @ xw) < 2 * max(sd, 0.02))))   # proposal draws within ±2 sd
            ess.append(float(rows["is_ess"][i]))
            k_hat.append(float(rows["k_hat"][i]))
            status = rows["status"][i]
            ok.append((status.decode() if isinstance(status, bytes) else str(status)) == "ok")
            if len(err) < 100:
                lc = sp.read_light_curve(pilot, int(rows["source_id"][i]))
                err.append(float(np.median(lc["e"][lc["band"] == 0])))
    shift = np.median(np.array(shift), axis=0)
    return {"stars": len(ess), "ess": float(np.median(ess)), "k_hat": float(np.median(k_hat)),
            "width": float(np.median(width)), "cover": 100 * float(np.median(cover)),
            "ok": 100 * float(np.mean(ok)), "error_ppt": ps.PPT * float(np.median(err)),
            **{f"shift{n}": float(v) for n, v in zip(Z_NAMES, shift, strict=True)}}


def main(limit=None):
    import csv
    from multiprocessing import get_context
    rows = stars()
    (OUT / "png").mkdir(parents=True, exist_ok=True)
    jobs = [(n, r, str(OUT / "png" / f"{n:03d}_{r['source_id']}.png"), False) for n, r in enumerate(rows[:limit])]
    chosen = book_stars(rows)
    jobs += [(k, r, f"dr37_npe_star_{k + 1}.pdf", True) for k, r in enumerate(chosen)]
    with get_context("spawn").Pool(WORKERS) as pool:
        done = pool.map(_one, jobs, chunksize=1)
    sheets = done[:len(done) - len(chosen)]
    if sheets:
        with open(OUT / "index.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sheets[0]))
            w.writeheader()
            w.writerows(sheets)
    summary_figure(rows)
    summary_figure(rows, "expected_logg", "dr36_npe_pilot_numax_logg.pdf", r"Expected $\nu_{\max}$ from $\log g$ [µHz]")
    return write_numbers(rows, chosen)


def write_numbers(rows, chosen) -> dict:
    """The ``npf`` numbers: the stars, the flags, the effective draws, ν_max against the expected, the book's stars and
    the diagnosis on DR4 and the rehearsal."""
    off = np.array([r["offset"] for r in rows if r["status"] == "ok"])
    nums = {"npfStars": f"{len(rows)}", "npfShards": f"{len(shards())}",
            "npfFlagged": f"{sum(r['status'] != 'ok' for r in rows)}",
            "npfEssMedian": f"{np.median([r['ess'] for r in rows]):.0f}",
            "npfOffsetMedian": f"{np.median(off):+.2f}" if off.size else "--",
            "npfOffsetSpread": f"{1.4826 * np.median(np.abs(off - np.median(off))):.2f}" if off.size else "--"}
    og = np.array([np.log10(r["numax"] / r["expected_logg"]) for r in rows
                   if r["status"] == "ok" and np.isfinite(r.get("expected_logg", np.nan))])
    nums.update({"npfOffsetMedianLogg": f"{np.median(og):+.2f}" if og.size else "--",            # the spectra's log g
                 "npfOffsetSpreadLogg": f"{1.4826 * np.median(np.abs(og - np.median(og))):.2f}" if og.size else "--",
                 "npfLoggN": str(og.size)})
    for k, r in enumerate(chosen, 1):
        nums[f"npfBook{'ABCDEF'[k - 1]}"] = str(r["source_id"])
    arms = {"Dr": (shards(), PILOT / "pilot.h5")}
    if (REHEARSAL / "merge" / "stars.h5").exists():
        arms["Reh"] = ([REHEARSAL / "merge" / "stars.h5"], REHEARSAL / "select" / "pilot.h5")
    for word, (paths, pilot) in arms.items():
        dg = diagnosis(paths, pilot)
        nums.update({f"npf{word}Stars": f"{dg['stars']}", f"npf{word}Ess": f"{dg['ess']:.0f}",
                     f"npf{word}Khat": f"{dg['k_hat']:.2f}", f"npf{word}Ok": f"{dg['ok']:.0f}",
                     f"npf{word}Error": f"{dg['error_ppt']:.1f}", f"npf{word}Width": f"{dg['width']:.2f}",
                     f"npf{word}Cover": f"{dg['cover']:.0f}",
                     **{f"npf{word}Shift{n}": f"{dg['shift' + n]:+.2f}" for n in Z_NAMES}})
    support.replace_numbers("npf", nums)
    print(nums)
    return nums


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
