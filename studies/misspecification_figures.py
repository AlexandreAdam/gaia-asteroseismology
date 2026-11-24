"""Shared figure for studies 52 and 53: a quantity against a knob, one panel per ν_max, one line per a third parameter
and S/N, medians over the samplings; SciencePlots' style, paper width."""
from __future__ import annotations

import contextlib

import numpy as np

FONTS = {"font.size": 11, "axes.labelsize": 12, "axes.titlesize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
         "legend.fontsize": 8, "lines.linewidth": 1.4, "savefig.dpi": 300}
COLOURS = ("tab:blue", "tab:orange", "tab:green", "tab:red")


@contextlib.contextmanager
def style():
    import matplotlib.pyplot as plt
    import scienceplots  # noqa: F401  (registers the "science" style)
    with plt.style.context("science"), plt.rc_context(FONTS):
        yield


def panels(z, key, y_label, path, x, x_label, lines, line_label, log=False, unit=None):
    import matplotlib.pyplot as plt

    from gaia_asteroseismology.conventions import per_day_to_microhertz
    nus, xs, ls, snrs = (np.unique(z[k]) for k in ("nu_c", x, lines, "snr"))
    with style():
        fig, axes = plt.subplots(1, nus.size, figsize=(7.0, 2.6), sharey=True)
        for ax, nu in zip(np.atleast_1d(axes), nus, strict=True):
            for colour, lv in zip(COLOURS, ls, strict=False):
                for snr, ls_ in zip(snrs, ("--", "-"), strict=False):
                    y = []
                    for xv in xs:
                        m = np.isclose(z["nu_c"], nu) & np.isclose(z[x], xv) & np.isclose(z[lines], lv) & \
                            np.isclose(z["snr"], snr)
                        y.append(np.median(np.abs(z[key][m])) if log else np.median(z[key][m]))
                    y = np.maximum(y, 1.2e-3) if log else y                  # a median below the floor sits on it
                    ax.plot(xs, y, ls_, color=colour, marker="o", ms=2.5,
                            label=line_label.format(lv) + f", S/N {snr:g}")
            if unit is not None:
                ax.axhline(unit, color="k", lw=0.7)
            ax.set(xscale="log", yscale="log" if log else "linear",
                   title=rf"$\nu_{{\max}} = {per_day_to_microhertz(nu):.2g}\,\mu$Hz")
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{v:g}" for v in xs])
            ax.xaxis.set_minor_locator(plt.NullLocator())
            if log:
                ax.set_ylim(1e-3, None)
        np.atleast_1d(axes)[0].set_ylabel(y_label)
        fig.supxlabel(x_label, fontsize=12)
        handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.22))
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
