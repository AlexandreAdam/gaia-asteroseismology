"""What every study shares: where outputs go, the numbers quoted in the notes, the figure style.

Studies write figures to ``<root>/figures``, results to ``<root>/data`` and LaTeX macros to
``<root>/notes``. The root is the repository, or ``$GAIA_SEISMO_ROOT`` if set (the tests point
it to a temporary directory so the working tree is never touched). The directories are created
on import.

``save_numbers`` merges a study's quoted numbers into ``data/numbers.json`` and regenerates
``notes/numbers.tex``, one ``\\newcommand`` per number, so the notes always quote the latest run.

``apply_style`` sets the figure style of the notes (SciencePlots' "science" style, font sizes);
``COLORS`` is their colour cycle.

**How results are reported** (the same in every study). A set mixes stars that oscillate and stars
that do not (noise, plus whatever was injected); a method either claims a star oscillates or not.
``oscillation_report`` reduces a set to four numbers:

* *false alarms*: non-oscillating stars claimed to oscillate ÷ non-oscillating stars;
* *missed*: oscillating stars not claimed ÷ oscillating stars;
* *νmax right*: oscillating stars with |ν̂max − νmax| < max(1.5 Δν, 2/T) ÷ oscillating stars;
* *νmax bias*: median of log₁₀(ν̂max / νmax) over the oscillating stars, with its 16–84 % range.

``report_table`` writes them as a LaTeX table (counts and percentages), ``report_figure`` as one
2 × 2 figure, the same layout everywhere. This module is not part of the package, so the package never
imports matplotlib (design M2b, D5). Studies import it as a local module, like
``reference_positions``.

Symbols
-------
==================  ===============================================================
code                meaning
==================  ===============================================================
``ROOT``            output root (repository or ``$GAIA_SEISMO_ROOT``)
``FIGURES``         figure directory
``DATA``            results and caches
``NOTES``           LaTeX notes; ``numbers.tex`` is generated here
``COLORS``          colour cycle of the figures
``TABLES``          generated LaTeX tables (``notes/tables``)
==================  ===============================================================

Reference: none (infrastructure; not described in the books).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers the 'science' style)

from gaia_asteroseismology.validation.recovery_metrics import numax_recovered

ROOT = Path(os.getenv("GAIA_SEISMO_ROOT", Path(__file__).resolve().parents[1]))
FIGURES = ROOT / "figures"
DATA = ROOT / "data"
NOTES = ROOT / "notes"
TABLES = NOTES / "tables"
for d in (FIGURES, DATA, NOTES, TABLES):
    d.mkdir(exist_ok=True)

NUMBERS_JSON = DATA / "numbers.json"

# The expected ν_max from the spectra's surface gravity (2026-12-10; DR4 book, "The expected ν_max from the spectra's
# log g"): ν_max,exp = ν_max,☉ (g/g☉) (T_eff/T☉)^−1/2, the RVS/XP fits' log g and T_eff (``dr4-rvsxp-labels-v0``),
# no mass assumed. Against Kepler's and TESS's ν_max it is within 0.05 dex at every ν_max down to 0.1 µHz, where a fixed
# 1.2 M☉ reads 0.1 dex high (study 127's ``logg_calibration``).
RVSXP_LABELS = DATA / "runs" / "dr4-rvsxp-labels-v0" / "cut" / "labels.npz"
NUMAX_SUN_UHZ, LOGG_SUN, TEFF_SUN = 3090.0, 4.438, 5772.0
LOGG_ERROR_MAX = 0.3        # [dex]: the spectra's log g used only below this error
_LABELS_CACHE: dict = {}


def numax_from_logg(logg, teff):
    """ν_max,exp [µHz] = 3090 µHz × 10^(log g − 4.438) × (T_eff / 5772 K)^−1/2."""
    return NUMAX_SUN_UHZ * 10 ** (np.asarray(logg, float) - LOGG_SUN) * (np.asarray(teff, float) / TEFF_SUN) ** -0.5


def numax_from_mass(lum, teff, mass: float = 1.2):
    """ν_max,exp [µHz] = 3090 µHz × M (T_eff / 5772 K)^3.5 / (L / L☉): the textbook relation at a fixed mass."""
    return NUMAX_SUN_UHZ * mass * (np.asarray(teff, float) / TEFF_SUN) ** 3.5 / np.asarray(lum, float)


def spectra_expected_numax(source_id, path=None) -> np.ndarray:
    """Each star's ν_max,exp [µHz] from the spectra's log g and T_eff (``numax_from_logg``); NaN without labels or
    with σ(log g) ≥ ``LOGG_ERROR_MAX``."""
    path = Path(path) if path is not None else RVSXP_LABELS
    if path not in _LABELS_CACHE:
        with np.load(path) as z:
            ids = np.asarray(z["source_id"], np.int64)
            o = np.argsort(ids)
            _LABELS_CACHE[path] = (ids[o], *(np.asarray(z[c], float)[o] for c in
                                             ("rvsxp_logg", "rvsxp_logg_err", "rvsxp_teff")))
    ids, logg, err, teff = _LABELS_CACHE[path]
    sid = np.asarray(source_id, np.int64)
    i = np.clip(np.searchsorted(ids, sid), 0, ids.size - 1)
    good = (ids[i] == sid) & np.isfinite(logg[i]) & (err[i] < LOGG_ERROR_MAX)
    return np.where(good, numax_from_logg(logg[i], teff[i]), np.nan)


def save_numbers(d):
    """Merge results into data/numbers.json and regenerate notes/numbers.tex macros."""
    cur = json.loads(NUMBERS_JSON.read_text()) if NUMBERS_JSON.exists() else {}
    cur.update(d)
    NUMBERS_JSON.write_text(json.dumps(cur, indent=1))
    lines = ["% generated by studies/study_support.py -- do not edit"]
    for k, v in sorted(cur.items()):
        lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
    (NOTES / "numbers.tex").write_text("\n".join(lines) + "\n")


def replace_numbers(prefix: str, d: dict):
    """Like ``save_numbers``, but first drop every number whose name starts with ``prefix`` (a study
    owns its prefix, so renamed or removed numbers do not linger)."""
    cur = json.loads(NUMBERS_JSON.read_text()) if NUMBERS_JSON.exists() else {}
    NUMBERS_JSON.write_text(json.dumps({k: v for k, v in cur.items()
                                        if not k.startswith(prefix)}, indent=1))
    save_numbers(d)


def sci(x: float, digits: int = 1) -> str:
    """A number in scientific notation for the notes: 1.6e-12 → \\ensuremath{1.6\\times10^{-12}}."""
    mantissa, exponent = f"{x:.{digits}e}".split("e")
    return rf"\ensuremath{{{mantissa}\times10^{{{int(exponent)}}}}}"


def save_run_numbers(prefix: str, numbers: dict, write: bool = True) -> dict:
    """The numbers of a cluster run's ``figures`` (E0, E1, …): written under ``prefix`` unless ``write`` is False
    (tests), and returned."""
    if write:
        replace_numbers(prefix, numbers)
    return numbers


COLORS = ["#0C5DA5", "#00B945", "#FF9500", "#FF2C00", "#845B97", "#474747", "#9e9e9e"]


def apply_style():
    """Use the notes' figure style for every following figure."""
    plt.style.use("science")
    plt.rcParams.update({
        "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10,
        "lines.linewidth": 1.2, "savefig.dpi": 200, "figure.dpi": 100,
    })


# ---------------------------------------------------------------- reporting
def oscillation_report(oscillates, claimed, f_hat, numax, dnu, T) -> dict:
    """The four numbers of a set (module docstring); arrays over all stars of the set.

    ``oscillates`` is the truth, ``claimed`` the method's answer; ``f_hat``, ``numax``, ``dnu``
    and ``T`` are only used for the oscillating stars.
    """
    osc = np.asarray(oscillates, bool)
    claimed = np.asarray(claimed, bool)
    quiet = ~osc
    out = {"n_quiet": int(quiet.sum()), "n_alarm": int((claimed & quiet).sum()),
           "n_osc": int(osc.sum()), "n_missed": int((~claimed & osc).sum())}
    f_hat, numax, dnu, T = (np.asarray(a, float)[osc] for a in (f_hat, numax, dnu, T))
    out["n_right"] = int(np.sum(numax_recovered(f_hat, numax, dnu, T))) if osc.any() else 0
    ratio = np.log10(f_hat / numax) if osc.any() else np.array([np.nan])
    out["bias"], out["bias_lo"], out["bias_hi"] = (float(v) for v in
                                                   np.nanpercentile(ratio, [50, 16, 84]))
    for k, n in (("alarm", "n_quiet"), ("missed", "n_osc"), ("right", "n_osc")):
        out[k] = out[f"n_{k}"] / out[n] if out[n] else float("nan")
    return out


def fmt_count(k: int, n: int) -> str:
    """'3/63 (5\\%)' for LaTeX; '--' when there are no stars."""
    return "--" if n == 0 else rf"{k}/{n} ({100 * k / n:.0f}\%)"


def bias_macro(r: dict) -> str:
    """The median bias as a macro value: a signed number that typesets the same in text and math."""
    return rf"\ensuremath{{{round(r['bias'], 2) + 0.0:+.2f}}}"


def fmt_bias(r: dict) -> str:
    """'+0.01 [-0.08, +0.10]' in dex."""
    b, lo, hi = (round(r[k], 2) + 0.0 for k in ("bias", "bias_lo", "bias_hi"))
    return rf"${b:+.2f}$ [${lo:+.2f}$, ${hi:+.2f}$]"


def report_table(path, rows: list, first_column: str = "set", groups: list | None = None,
                 group_column: str = "variant"):
    """A LaTeX tabular of reports. ``rows`` is a list of (label, report) or, with ``groups``,
    of (label, [report per group])."""
    cols = ["false alarms", "missed", r"$\nu_{\max}$ right", r"$\nu_{\max}$ bias [dex]"]
    lines = []
    if groups is None:
        lines.append(r"\begin{tabular}{lcccc}")
        lines.append(r"\toprule")
        lines.append(f"{first_column} & " + " & ".join(cols) + r" \\")
        lines.append(r"\midrule")
        for label, r in rows:
            lines.append(f"{label} & {fmt_count(r['n_alarm'], r['n_quiet'])} & "
                         f"{fmt_count(r['n_missed'], r['n_osc'])} & "
                         f"{fmt_count(r['n_right'], r['n_osc'])} & {fmt_bias(r)} \\\\")
    else:
        lines.append(r"\begin{tabular}{ll" + "c" * 4 + "}")
        lines.append(r"\toprule")
        lines.append(f"{first_column} & {group_column} & " + " & ".join(cols) + r" \\")
        lines.append(r"\midrule")
        for i, (label, reps) in enumerate(rows):
            if i:
                lines.append(r"\addlinespace")
            for j, (g, r) in enumerate(zip(groups, reps, strict=True)):
                lines.append(f"{label if j == 0 else ''} & {g} & "
                             f"{fmt_count(r['n_alarm'], r['n_quiet'])} & "
                             f"{fmt_count(r['n_missed'], r['n_osc'])} & "
                             f"{fmt_count(r['n_right'], r['n_osc'])} & {fmt_bias(r)} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    Path(path).write_text("\n".join(lines) + "\n")


REPORT_PANELS = [("Does it invent oscillations?", "alarm", "n_quiet",
                  "false alarms [\\% of {} non-oscillating]"),
                 ("Does it miss real ones?", "missed", "n_osc", "missed [\\% of {} oscillating]"),
                 (r"Is $\nu_{\max}$ right?", "right", "n_osc",
                  r"$\nu_{\max}$ right [\% of {} oscillating]"),
                 (r"Is $\nu_{\max}$ biased?", "bias", "n_osc",
                  r"$\log_{10}(\hat\nu_{\max}/\nu_{\max})$: median, 16--84\%")]


def draw_report(axes, x, curves: dict, baseline: dict | None = None, labels: bool = True):
    """The four panels of a report on four axes (false alarms, missed, νmax right, νmax bias).

    ``curves`` maps a label to a list of reports (one per x); ``baseline`` maps the same labels to
    the report of the clean set, drawn dotted. ``labels``: titles and y labels on these axes.
    """
    n = next(iter(curves.values()))
    for ax, (title, key, nkey, ylabel) in zip(axes, REPORT_PANELS, strict=True):
        for k, (label, reps) in enumerate(curves.items()):
            scale = 1 if key == "bias" else 100
            ax.plot(x, [scale * r[key] for r in reps], "o-", color=COLORS[k], label=label)
            if key == "bias":
                ax.fill_between(x, [r["bias_lo"] for r in reps], [r["bias_hi"] for r in reps],
                                color=COLORS[k], alpha=0.15, lw=0)
            if baseline and label in baseline:
                ax.axhline(scale * baseline[label][key], color=COLORS[k], ls=":", lw=0.9)
        if key == "bias":
            ax.axhline(0, color="k", lw=0.8)
        else:
            ax.set_ylim(0, 100)
        if labels:
            ax.set_title(title)
            ax.set_ylabel(ylabel.replace("{}", f"$\\approx${int(np.median([r[nkey] for r in n]))}"))


def report_figure(path, x, xlabel, curves: dict, baseline: dict | None = None,
                  xticklabels=None, log_x: bool = False):
    """The standard 2 × 2 figure: false alarms, missed, νmax right, νmax bias, against x."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    draw_report(axes.ravel(), x, curves, baseline)
    for ax in axes[1]:
        ax.set_xlabel(xlabel)
    for ax in axes.ravel():
        if log_x:
            ax.set_xscale("log")
        if xticklabels is not None:
            ax.set_xticks(x, xticklabels)
            ax.minorticks_off()
    axes[0, 0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
