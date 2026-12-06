"""Standard plots of one star, to inspect it by eye: its light curve, its periodogram, its likelihood and posterior in
ν_max and Δν, and the corner plot of its posterior draws; and ``star_sheet``, all of them on one page.

Everything comes from what the per-star stage stores (``star_inference.star_stage``: each star's K draws z with log L,
log π and log q) and the light-curve file it read, so a sheet costs no likelihood evaluation:

    posterior   w_k ∝ exp(log L_k + log π_k − log q_k)     (the stage's own importance weights)
    likelihood  w_k ∝ exp(log L_k − log q_k)                (the same draws, the prior divided out: the likelihood
                                                             under a flat prior in z, as far as q covers it)

with z = (x, u, log₁₀ Q, s, log₁₀ σ_L, log₁₀ ν_L, log₁₀ Q_L), x = log₁₀ ν_max and u = log₁₀(ν_max/Δν) in log₁₀ d⁻¹
(frequencies drawn in µHz). Where q misses part of the likelihood, its histogram is wrong there: k̂ in the title says
how far to trust both.

    import star_plots as sp
    sp.star_sheet("data/runs/rehearsal-v1-pilot-r2/merge1/stars.h5", source_id, "star_1234.pdf")

or ``python studies/star_plots.py STARS.h5 [SOURCE_ID ...]`` (no id: the three stars of highest k̂, and three typical).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

LOG_LABELS = {"numax": r"$\log_{10}\nu_{\max}$ [$\mu$Hz]", "dnu": r"$\log_{10}\Delta\nu$ [$\mu$Hz]",
              "lsp_period": r"$\log_{10}$ LSP period [d]"}
BANDS = {0: ("G", "#474747"), 1: ("BP", "#0C5DA5"), 2: ("RP", "#FF2C00")}
CORNER = (("numax", r"$\nu_{\max}$ [$\mu$Hz]"), ("dnu", r"$\Delta\nu$ [$\mu$Hz]"), ("log_q", r"$\log_{10} Q$"),
          ("lsp_period", "LSP period [d]"), ("lsp_sigma", r"$\log_{10}\sigma_L$"))


# ---- data access ---------------------------------------------------------------------------------------------------
def load_star(stars_path, source_id: int, lightcurves=None) -> dict:
    """One star of a stage file: its row, its draws in physical units (µHz, days) with both weights, and its light curve
    (from ``lightcurves``, or the file the stage names, beside the runs)."""
    from gaia_asteroseismology.conventions import per_day_to_microhertz
    from gaia_asteroseismology.star_inference import star_stage as ss
    stars_path = Path(stars_path)
    stage = ss.read(stars_path)
    st = stage["stars"]
    i = int(np.flatnonzero(np.asarray(st["source_id"], np.int64) == int(source_id))[0])
    row = {k: (v[i].decode() if isinstance(v[i], bytes) else v[i]) for k, v in st.items()}
    d = ss.star_draws(stage, i)
    z = d["z"]
    lw_post = ss.draw_log_weights(d)
    lw_like = np.where(np.isfinite(lw_post), np.asarray(d["log_l"]) - np.asarray(d["log_q"]), -np.inf)
    draws = {"numax": per_day_to_microhertz(10 ** z[:, 0]), "dnu": per_day_to_microhertz(10 ** (z[:, 0] - z[:, 1])),
             "log_q": z[:, 2], "s": z[:, 3], "lsp_sigma": z[:, 4], "lsp_period": 1.0 / 10 ** z[:, 5],
             "lsp_quality": z[:, 6], "w_post": _norm(lw_post), "w_like": _norm(lw_like), "z": z}
    out = {"row": row, "draws": draws, "attrs": stage["attrs"]}
    lc_path = Path(lightcurves) if lightcurves else _lightcurve_path(stars_path, stage["attrs"])
    if lc_path is not None and lc_path.exists():
        out["lc"] = with_noise(read_light_curve(lc_path, int(source_id)), stage["attrs"], int(source_id),
                               row["G"], row["bp_rp"])
    return out


def _norm(lw):
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    if not np.isfinite(lw).any():
        return np.zeros_like(lw)
    w = np.exp(lw - np.max(lw))
    return w / w.sum()


def _lightcurve_path(stars_path: Path, attrs: dict):
    """The light-curve file the stage read: its ``lightcurves`` attribute is relative to the runs' folder."""
    rel = attrs.get("lightcurves")
    if not rel:
        return None
    for parent in stars_path.parents:
        if parent.name == "runs":
            return parent / str(rel)
    return None


def read_light_curve(path, source_id: int) -> dict:
    """(time [d since 2010.0, TCB], flux − 1, its error, band) of one star, each band divided by its own median."""
    import h5py
    with h5py.File(path, "r") as h:
        src = h["sources/source_id"][()]
        k = int(np.flatnonzero(src == source_id)[0])
        s, n = int(h["sources/start"][k]), int(h["sources/count"][k])
        lc = {c: h[f"lightcurves/{c}"][s:s + n] for c in ("time", "value", "error", "band")}
    y, e = np.full(n, np.nan), np.full(n, np.nan)
    for b in np.unique(lc["band"]):
        m = lc["band"] == b
        med = np.median(lc["value"][m])
        y[m], e[m] = lc["value"][m] / med - 1.0, lc["error"][m] / med
    return {"t": lc["time"], "y": y, "e": e, "band": lc["band"]}


def periodogram(t, y, f_per_day):
    """The classical periodogram |Σ (y − ȳ) e^{−2πi f t}|² / N (one-sided, flux² per point)."""
    yc = y - y.mean()
    ph = 2 * np.pi * f_per_day[:, None] * t[None, :]
    return (np.sum(yc * np.cos(ph), 1) ** 2 + np.sum(yc * np.sin(ph), 1) ** 2) / t.size


def weighted_quantiles(v, w, q=(0.16, 0.5, 0.84)):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return np.interp(np.asarray(q) * c[-1], c, v[o])


def expected_periodogram(t, K, f_per_day):
    """E|Σ (y − ȳ) e^{−2πi f t}|² / N for y ~ N(0, K) on these epochs, the mean removed as in the data's."""
    n = t.size
    c = np.eye(n) - 1.0 / n
    Kc = c @ K @ c
    ph = 2 * np.pi * f_per_day[:, None] * t[None, :]
    cs, sn = np.cos(ph), np.sin(ph)
    return (np.einsum("fi,ij,fj->f", cs, Kc, cs) + np.einsum("fi,ij,fj->f", sn, Kc, sn)) / n


def _kernel_matrix(kernel, t):
    from gaia_asteroseismology.star_inference.signal_models import kernel_values
    tau = np.abs(t[:, None] - t[None, :])
    return np.asarray(kernel_values(kernel, tau.ravel())).reshape(tau.shape)


RUNS = Path(__file__).resolve().parents[1] / "data" / "runs"
_FITS: dict = {}


def with_noise(lc: dict, attrs: dict, source_id: int, G: float, bp_rp: float, runs=None) -> dict:
    """The light curve with ``v``: each row's instrument variance as the stage's likelihood took it, rebuilt from the
    instrument file the stage recorded (``attrs["instrument"]``) for this star's bin (``InstrumentFit.instrument_for``:
    the reported error's scale or noise curve, and the jitter). The stored scalar jitter is 0 under a noise curve and
    leaves out an error scale, so the sheets no longer use it (R2, 2026-12-05). Raises if the instrument file is not
    under ``data/runs`` (fetch it from the run). Also ``eps`` and ``o2``, each row's outlier rate ε_j and outlier variance
    o_j² (the likelihood's outlier mixture, ``InstrumentModel.outlier_rates``, ``outlier_variance``)."""
    from gaia_asteroseismology.star_inference.instrument_fit import InstrumentFit
    name = attrs.get("instrument", "")
    name = name.decode() if isinstance(name, bytes) else str(name)
    if not name:
        raise ValueError(f"star {source_id}: the stage recorded no instrument")
    path = Path(runs or RUNS) / name
    if not path.exists():
        run, rest = name.split("/", 1)
        raise FileNotFoundError(f"{path}: fetch it, rsync -av rusty:ceph/gaia-seismo/{run}/{rest.rsplit('/', 1)[0]}/ "
                                f"{path.parent}/")
    if str(path) not in _FITS:
        _FITS[str(path)] = InstrumentFit.from_npz(path)
    inst = _FITS[str(path)].instrument_for(int(source_id), float(G), float(bp_rp))
    n = len(lc["e"])
    return {**lc, "v": np.asarray(inst.noise_variance(lc["e"], lc["band"]), float),
            "eps": np.asarray(inst.outlier_rates(n, lc["t"] if inst.bad_epochs is not None else None), float),
            "o2": np.asarray(inst.outlier_variance(lc["e"]), float) * np.ones(n)}


def model_periodogram(lc, z, f_per_day) -> dict:
    """The model's expected periodogram on the star's own G epochs at one draw z: the nested template (its total rms A
    fitted here, by maximum likelihood on the G band alone: the stage integrates A out and does not store it), the LSP
    term at the draw's (σ_L, ν_L, Q_L), and the noise (``lc["v"]``, ``with_noise``). An approximation for the eye:
    no band offsets, outliers or blend terms, unlike the stage's likelihood."""
    from gaia_asteroseismology.amortized.importance_terms import theta_of_z
    from gaia_asteroseismology.star_inference.signal_models import NestedTemplate, sho_term
    g = lc["band"] == 0
    t, y = lc["t"][g], lc["y"][g]
    th = theta_of_z(np.asarray(z, float)[None])[0]
    k1 = _kernel_matrix(NestedTemplate().kernel(tuple(th[:4]), 1.0), t)
    lsp = _kernel_matrix(sho_term(th[4], th[5], th[6]), t) if th.size == 7 else np.zeros_like(k1)
    noise = np.diag(lc["v"][g])
    yc = y - y.mean()

    def log_l(a):
        c = a**2 * k1 + lsp + noise
        with np.errstate(all="ignore"):
            sign, logdet = np.linalg.slogdet(c)
        return -0.5 * (yc @ np.linalg.solve(c, yc) + logdet) if sign > 0 else -np.inf

    grid = np.geomspace(1e-5, 0.3, 60)
    ll = np.array([log_l(a) for a in grid])
    j = int(np.argmax(ll))
    fine = np.geomspace(grid[max(j - 1, 0)], grid[min(j + 1, grid.size - 1)], 40)
    amp = float(fine[np.argmax([log_l(a) for a in fine])])
    return {"amplitude": amp, "template": expected_periodogram(t, amp**2 * k1, f_per_day),
            "lsp": expected_periodogram(t, lsp, f_per_day), "noise": expected_periodogram(t, noise, f_per_day),
            "total": expected_periodogram(t, amp**2 * k1 + lsp + noise, f_per_day)}


# ---- the panels ----------------------------------------------------------------------------------------------------
def plot_light_curve(ax, lc, bands=(0, 1, 2)):
    """ΔF/F in ppt against BJD − 2 450 000 (the year on top), each band its colour, with error bars."""
    import plot_style as ps
    for b in bands:
        m = lc["band"] == b
        if m.any():
            name, colour = BANDS[b]
            ax.errorbar(ps.bjd(lc["t"][m]), ps.PPT * lc["y"][m], ps.PPT * lc["e"][m], fmt="o", ms=3, lw=0.8,
                        color=colour,
                        label=f"{name} ({m.sum()})", alpha=0.85 if b == 0 else 0.6)
    ax.axhline(0, color="0.6", lw=0.8, zorder=0)
    ps.time_axis(ax)
    ax.set_ylabel(ps.FLUX_LABEL)
    ax.legend(loc="upper right", ncol=3, fontsize=9)


def plot_periodogram(ax, lc, draws, f_range_uhz=(0.004, 20.0), n=2000, model: bool = True):
    """The G band's periodogram (power in ppt²) in µHz, with the posterior's ν_max (median and 68 % band), its Δν comb about ν_max,
    the LSP's frequency, and Gaia's one-year and 63-day lines."""
    import plot_style as ps
    from matplotlib.ticker import FuncFormatter, NullFormatter

    from gaia_asteroseismology.conventions import microhertz_to_per_day, per_day_to_microhertz
    g = lc["band"] == 0
    f_uhz = np.geomspace(*f_range_uhz, n)
    p = periodogram(lc["t"][g], lc["y"][g], microhertz_to_per_day(f_uhz))
    ax.plot(f_uhz, ps.PPT**2 * p, color="0.75", lw=0.8, label="Data")
    # the data's periodogram averaged in 40 bins of log frequency: what the model's expected periodogram (a mean)
    # should follow; a single periodogram scatters like χ²₂ about it, its typical value half the mean on a log axis
    edges = np.geomspace(*f_range_uhz, 41)
    k = np.clip(np.digitize(f_uhz, edges) - 1, 0, 39)
    mean = np.array([p[k == i].mean() if np.any(k == i) else np.nan for i in range(40)])
    ax.stairs(ps.PPT**2 * mean, edges, color="0.35", lw=1.6, label="Data, binned mean")
    w = draws["w_post"]
    if model:                                      # the model at the best draw (highest posterior weight)
        best = int(np.argmax(w))
        z = np.array([draws["z"][best]])[0]
        m = model_periodogram(lc, z, microhertz_to_per_day(f_uhz))
        ax.plot(f_uhz, ps.PPT**2 * m["total"], color="k", lw=1.8, label=f"Model, $A$ = {ps.PPT * m['amplitude']:.2g} ppt")
        ax.plot(f_uhz, ps.PPT**2 * m["template"], color="#0C5DA5", lw=1.2, ls="--", label="Template")
        if np.any(m["lsp"] > 0):
            ax.plot(f_uhz, ps.PPT**2 * m["lsp"], color="#FF9500", lw=1.2, ls="--", label="LSP term")
        ax.plot(f_uhz, ps.PPT**2 * m["noise"], color="0.3", lw=1.0, ls=":", label="Noise")
    lo, mid, hi = weighted_quantiles(draws["numax"], w)
    ax.axvspan(lo, hi, color="#0C5DA5", alpha=0.18, lw=0, label=r"$\nu_{\max}$, 68\,\%")
    ax.axvline(mid, color="#0C5DA5", lw=1.6)
    dnu = weighted_quantiles(draws["dnu"], w)[1]
    for k in range(-3, 4):
        if k:
            ax.axvline(mid + k * dnu, color="#0C5DA5", lw=0.8, ls=":", alpha=0.8)
    lsp = per_day_to_microhertz(1.0 / weighted_quantiles(draws["lsp_period"], w)[1])
    ax.axvline(lsp, color="#FF9500", lw=1.0, ls="-.", alpha=0.8)
    for f, lab in ((1 / 365.25, "1/yr"), (1 / 63.0, "1/63 d")):
        ax.axvline(per_day_to_microhertz(f), color="0.6", lw=0.8, ls="-.")
    ax.set(xscale="log", yscale="log", xlim=f_range_uhz, xlabel=r"Frequency [$\mu$Hz]",
           ylabel=ps.POWER_LABEL)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, ncol=4)


def plot_marginal(ax, draws, key, label, bins=50, log=True):
    """The likelihood (grey, the prior divided out) and the posterior (blue) of one parameter from the same draws."""
    v = draws[key]
    ok = np.isfinite(v) & (v > 0 if log else np.isfinite(v))
    edges = np.geomspace(np.percentile(v[ok], 0.5), np.percentile(v[ok], 99.5), bins) if log else \
        np.linspace(np.percentile(v[ok], 0.5), np.percentile(v[ok], 99.5), bins)
    for w, colour, name, fill in ((draws["w_post"], "#0C5DA5", "Posterior", True),
                                  (draws["w_like"], "0.15", "Likelihood", False)):
        h, _ = np.histogram(v[ok], edges, weights=w[ok])
        dens = h / max(h.sum(), 1e-300) / np.diff(np.log10(edges) if log else edges)
        if fill:
            ax.stairs(dens, edges, color=colour, fill=True, alpha=0.3, label=name)
        else:                                         # on top, dashed: visible where the prior changes nothing
            ax.stairs(dens, edges, color=colour, lw=1.3, ls=(0, (4, 2)), label=name)
    if log:
        from matplotlib.ticker import FuncFormatter, NullFormatter
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set(xlabel=label, ylabel="Density" + (" per dex" if log else ""), yticks=[])


def plot_corner(fig, draws, keys=CORNER, max_points: int = 20000):
    """The posterior's corner plot (``corner``), weighted, in the parameters ``keys`` (log axes for frequencies)."""
    import corner
    cols = []
    labels = []
    for k, lab in keys:
        v = draws[k]
        cols.append(np.log10(v) if k in ("numax", "dnu", "lsp_period") else v)
        labels.append(LOG_LABELS.get(k, lab))
    x = np.stack(cols, 1)
    ok = np.all(np.isfinite(x), 1) & (draws["w_post"] > 0)
    rng = [tuple(weighted_quantiles(c[ok], draws["w_post"][ok], (0.001, 0.999))) for c in x.T]
    rng = [(a - 0.05 * (b - a + 1e-9), b + 0.05 * (b - a + 1e-9)) for a, b in rng]
    corner.corner(x[ok][:max_points], weights=draws["w_post"][ok][:max_points], labels=labels, fig=fig, bins=30,
                  range=rng,
                  smooth=1.0, color="#0C5DA5", plot_datapoints=False, fill_contours=True, levels=(0.39, 0.86),
                  label_kwargs={"fontsize": 11})
    return fig


def title(star: dict) -> str:
    r = star["row"]
    return (rf"Gaia {int(r['source_id'])}: $G={float(r['G']):.2f}$, $G_{{BP}}-G_{{RP}}={float(r['bp_rp']):.2f}$; "
            rf"{r['status']}, $\hat k={float(r['k_hat']):.2f}$, ESS {float(r['is_ess']):.0f}, rung {int(r['rung'])}")


def star_sheet(stars_path, source_id: int, out=None, lightcurves=None, write: bool = True):
    """One page: the light curve; the periodogram; the likelihood and posterior of ν_max and Δν; the corner plot."""
    import matplotlib.pyplot as plt
    import plot_style as ps
    star = load_star(stars_path, source_id, lightcurves)
    with ps.style():
        fig = plt.figure(figsize=(ps.WIDTH, 9.4))
        grid = fig.add_gridspec(3, 2, height_ratios=[1, 1.05, 0.9], hspace=0.45, wspace=0.28)
        if "lc" in star:
            plot_light_curve(fig.add_subplot(grid[0, :]), star["lc"])
            plot_periodogram(fig.add_subplot(grid[1, :]), star["lc"], star["draws"])
        a = fig.add_subplot(grid[2, 0])
        plot_marginal(a, star["draws"], "numax", r"$\nu_{\max}$ [$\mu$Hz]")
        a.legend(loc="upper left", fontsize=9)
        plot_marginal(fig.add_subplot(grid[2, 1]), star["draws"], "dnu", r"$\Delta\nu$ [$\mu$Hz]")
        fig.suptitle(title(star), fontsize=11, y=0.955)
        if write:
            fig.savefig(out or _out(source_id, ""), bbox_inches="tight")
        plt.close(fig)
        cfig = plt.figure(figsize=(ps.WIDTH, ps.WIDTH))
        plot_corner(cfig, star["draws"])
        cfig.suptitle(title(star), fontsize=10, y=1.01)
        if write:
            cfig.savefig(Path(str(out or _out(source_id, ""))).with_name(f"star_{int(source_id)}_corner.pdf"),
                         bbox_inches="tight")
        plt.close(cfig)
    return star


def _out(source_id, suffix):
    import study_support as support
    return support.FIGURES / f"star_{int(source_id)}{suffix}.pdf"


def pick(stars_path, k: int = 3) -> list:
    """The k stars of highest k̂ and k near the median k̂: the ones to look at first."""
    from gaia_asteroseismology.star_inference import star_stage as ss
    st = ss.read(stars_path)["stars"]
    kh = np.asarray(st["k_hat"], float)
    sid = np.asarray(st["source_id"], np.int64)
    o = np.argsort(np.where(np.isfinite(kh), kh, -np.inf))
    mid = o[len(o) // 2 - k // 2: len(o) // 2 - k // 2 + k]
    return [int(s) for s in np.concatenate([sid[o[-k:]][::-1], sid[mid]])]


if __name__ == "__main__":
    path, ids = sys.argv[1], [int(a) for a in sys.argv[2:]]
    for s in ids or pick(path):
        star_sheet(path, s)
        print("wrote", _out(s, ""))
