"""
Study 22: how many stars have posteriors too narrow for the score head, and what the hybrid costs (M10.4; lab notebook A22).

The score head is accurate down to frequency widths of about 10⁻² in its coordinate and degrades below (study 20). This
study estimates, on E3's 10⁴ stars (the self-challenge mixture, G from 8 to 13, amplitudes from the population's
scaling relations), how wide each one-mode star's frequency posterior is, from the truth and the periodogram already
run on the same light curves (study 21), with two textbook limits:

  coherent mode (Γ T < 1)    σ_ν = √6 / (π T √(2 Δχ²))       (Montgomery & O'Donoghue 1999): narrows with S/N
  damped mode (Γ T ≥ 1)      σ_ν ≥ √(Γ / (4π T))             (Libbrecht 1992, high-S/N limit): stops at the linewidth

the larger of the two for a damped mode, in the head's coordinate φ = (log₁₀ ν − m_ν)/h_ν, so
w = σ_ν / (ν ln 10 h_ν). Solar-like stars' widths are E3's own (the exact grid's 68 % interval on νmax, halved; the
grid's spacing sets a floor near 10⁻³). One-mode stars drawn as red noise (ν = 0) have no frequency to pin down and
count as broad. Only stars whose periodogram peak is significant (FAP 1 %) count as narrow. Δχ² is the
periodogram's, a proxy for the mode's signal-to-noise; the estimate is rough, an order of magnitude per star.

  basin     a coherent mode's likelihood in frequency has side lobes every 1/T, so the head must place a star within
            about 1/T of the peak, w_basin = 1 / (T ν ln 10 h_ν), whatever the signal-to-noise
  cost      the hybrid's exact-likelihood work at N = 10⁸ stars, at study 18's cost per evaluation (eTwoEvalGpu):
            the narrow tier (w below a triage threshold: 10⁻², where study 20's head is still good, or 10⁻²·⁵) at
            NARROW_EVALS evaluations a star, against importance sampling every star at 1000

  target    the narrowest width the head is asked to represent, w_min, as a design input: for each candidate, the
            noise floor σ̃_min = w_min/10 and λ_max = log(1/σ̃_min); the steps at study 20's log-SNR spacing from
            λ_min = −3; the Lipschitz constant the network needs, about s/(2 w_min) (the ε-like part of the score
            peaks at σ̃ = w with slope 1/(2w), times the input scale s = √v); and the exact tier below w_min on E3's set
            with its cost at 10⁸ stars (the table ``notes/tables/narrow_target.tex``)

  compute   the whole catalogue's cost at 10⁸ stars against w_min, in A100-hours: the encoder once per star
            (study 19's GFLOP); the head's samples (SAMPLES per star, two evaluations per Heun step, each a forward and
            a backward pass of the energy, about 3 × 2 FLOP per parameter); the exact tier below w_min; a safety band,
            the stars between w_min and BAND × w_min importance-sampled with the exact likelihood (BAND_EVALS each),
            the price of not trusting the head at its edge; and the debiasing subsample (DEBIAS stars). FLOP become
            hours at EFFECTIVE_FLOPS, A18's assumption, to be measured (the table ``notes/tables/narrow_compute.tex``,
            figure y02)

  pilot     the cost of a per-star pilot of PILOT exact evaluations at 10⁸ stars, and the density error s at which
            importance sampling on the head's samples (CATALOGUE_NEFF / e^{−s²} evaluations) costs as much as the exact
            tier (NARROW_EVALS): s* = √(ln(NARROW_EVALS / CATALOGUE_NEFF))

Figure y01 (the width estimate of each one-mode star against its period, coherent and damped); numbers ``nw…``.

Usage: ``python studies/22_narrow_posteriors.py`` (seconds; needs E3's summary and study 21's cache).
"""
from __future__ import annotations

import json
import pickle

import h5py
import matplotlib.pyplot as plt
import numpy as np
import study_support as support

from gaia_asteroseismology.amortized.parameters import ParameterSpace

RUN = support.DATA / "runs" / "e3-mixture-10k"
PERIODOGRAM = support.DATA / "naive_comparison.pkl"
TRIAGE = 1e-2                    # the head's comfortable limit (study 20)
TRIAGE_LOW = 10 ** -2.5
NARROW, VERY_NARROW = 1e-3, 1e-4
REFERENCE_PERIOD = 10.0          # d
N_CATALOGUE = 1e8
NARROW_EVALS, ALL_EVALS = 3000, 1000
SAMPLES = 1000
PILOT = 64                       # exact evaluations of a per-star pilot (A22, how many samples)
CATALOGUE_NEFF = 1000            # effective samples for region probabilities to about ±1.5 %
BAND, BAND_EVALS = 3.0, 1000
DEBIAS, DEBIAS_EVALS = 1e5, 3000
EFFECTIVE_FLOPS = 1e13           # A100, A18's assumption
TARGETS = (-2.0, -2.5, -3.0, -3.5, -4.0, -4.5)   # log₁₀ w_min
LAMBDA_MIN = -3.0
DATA_SCALE = 0.6
BIG = {"font.size": 16, "axes.labelsize": 17, "axes.titlesize": 18, "xtick.labelsize": 14, "ytick.labelsize": 14,
       "legend.fontsize": 14}


def load():
    truth = h5py.File(RUN / "summary" / "truth.h5")["truth"]
    estimates = h5py.File(RUN / "summary" / "estimates.h5")["estimates"]
    gls = pickle.load(open(PERIODOGRAM, "rb"))
    if not np.array_equal(gls["source_id"], truth["source_id"][:]):
        raise RuntimeError("the periodogram cache and E3's truth list different stars")
    kind = np.array([c.decode() if isinstance(c, bytes) else c for c in truth["variability_class"][:]])
    return {"kind": kind, "frequency": truth["frequency"][:], "linewidth": truth["linewidth"][:],
            "dchi2": gls["dchi2"], "level": gls["level"], "T": gls["T"],
            "numax_lo": estimates["numax_lo"][:], "numax_hi": estimates["numax_hi"][:]}


def widths(s, h_nu):
    """The width estimate w of each star's frequency posterior in φ, and whether its mode is coherent."""
    nu = np.where(s["frequency"] > 0, s["frequency"], np.nan)
    gamma, T = np.abs(s["linewidth"]), s["T"]
    coherent_width = np.sqrt(6) / (np.pi * T * np.sqrt(2 * np.maximum(s["dchi2"], 1e-12)))
    damped_floor = np.sqrt(gamma / (4 * np.pi * T))
    coherent = gamma * T < 1
    sigma_nu = np.where(coherent, coherent_width, np.maximum(coherent_width, damped_floor))
    return sigma_nu / (nu * np.log(10) * h_nu), coherent


def solar_widths(s, h_nu):
    """E3's half 68 % interval on log₁₀ νmax, in φ (NaN where E3 gave none)."""
    lo, hi = s["numax_lo"], s["numax_hi"]
    ok = np.isfinite(lo) & np.isfinite(hi) & (lo > 0)
    return np.where(ok, (np.log10(np.where(ok, hi, 1)) - np.log10(np.where(ok, lo, 1))) / 2 / h_nu, np.nan)


def figure(s, w, coherent, detected):
    mode = (s["kind"] == "mode") & detected
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        period = 1 / np.where(s["frequency"] > 0, s["frequency"], np.nan)
        ax.scatter(period[mode & ~coherent], w[mode & ~coherent], s=6, color=support.COLORS[0], alpha=0.5,
                   label="damped")
        ax.scatter(period[mode & coherent], w[mode & coherent], s=6, color=support.COLORS[3], alpha=0.7,
                   label="coherent")
        ax.axhspan(TRIAGE, 1, color="0.92", zorder=0)
        ax.axhline(TRIAGE, color="0.3", lw=1.2, ls="--")
        ax.text(2.2, TRIAGE * 1.6, "head alone", fontsize=14, color="0.3")
        ax.text(2.2, TRIAGE / 2.6, "exact likelihood", fontsize=14, color="0.3")
        ax.set(xscale="log", yscale="log", xlabel="period [d]", ylabel="posterior width", ylim=(1e-6, 1))
        ax.legend(loc="lower right", markerscale=3)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "y01_narrow_widths.pdf")
        plt.close(fig)


def target_table(tier, hours, spacing):
    """The trade of w_min (module docstring): one row per candidate."""
    lines = [r"\begin{tabular}{r r r r r r r}", r"\toprule",
             r"$w_{\min}$ & $\tilde\sigma_{\min}$ & $\lambda_{\max}$ & steps & Lipschitz & exact tier & A100-h \\",
             r"\midrule"]
    rows = []
    for log_w in TARGETS:
        w = 10.0 ** log_w
        lam_max = np.log(10 / w)
        steps = int(np.ceil((lam_max - LAMBDA_MIN) / spacing))
        share = tier(w).mean()
        rows.append((w, lam_max, steps, DATA_SCALE / (2 * w), share))
        lines.append(f"$10^{{{log_w:g}}}$ & $10^{{{log_w - 1:g}}}$ & {lam_max:.1f} & {steps} & "
                     f"{DATA_SCALE / (2 * w):,.0f} & {100 * share:.1f}\\% & {hours(share, NARROW_EVALS):,.0f} \\\\"
                     .replace(",", "\\,"))
    lines += [r"\bottomrule", r"\end{tabular}"]
    (support.TABLES / "narrow_target.tex").write_text("\n".join(lines) + "\n")
    return rows


def compute_rows(tier, spacing, eval_ms, numbers):
    """The catalogue's cost at N_CATALOGUE stars for each w_min (module docstring), in A100-hours."""
    encoder_flop = float(numbers["tdEncoderGflop"]) * 1e9
    head_eval_flop = 3 * 2 * float(numbers["tdHeadParams"]) * 1e6         # forward + backward of the energy

    def flop_hours(flop):
        return flop / EFFECTIVE_FLOPS / 3600

    def exact_hours(stars, evals):
        return stars * evals * eval_ms / 1e3 / 3600

    rows = []
    for log_w in TARGETS:
        w = 10.0 ** log_w
        steps = int(np.ceil((np.log(10 / w) - LAMBDA_MIN) / spacing))
        share, band = tier(w).mean(), tier(BAND * w).mean() - tier(w).mean()
        row = {"log_w": log_w, "steps": steps,
               "encoder": flop_hours(N_CATALOGUE * encoder_flop),
               "head": flop_hours(N_CATALOGUE * (1 - share) * SAMPLES * 2 * steps * head_eval_flop),
               "exact": exact_hours(N_CATALOGUE * share, NARROW_EVALS),
               "band": exact_hours(N_CATALOGUE * band, BAND_EVALS),
               "debias": exact_hours(DEBIAS, DEBIAS_EVALS)}
        row["total"] = sum(row[k] for k in ("encoder", "head", "exact", "band", "debias"))
        rows.append(row)
    return rows


def compute_table(rows):
    def h(v):
        return f"{v:,.0f}".replace(",", "\\,")

    lines = [r"\begin{tabular}{r r r r r r r r}", r"\toprule",
             r"$w_{\min}$ & steps & encoder & head & exact tier & band & debiasing & total \\", r"\midrule"]
    for r in rows:
        lines.append(f"$10^{{{r['log_w']:g}}}$ & {r['steps']} & {h(r['encoder'])} & {h(r['head'])} & {h(r['exact'])} & "
                     f"{h(r['band'])} & {h(r['debias'])} & {h(r['total'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (support.TABLES / "narrow_compute.tex").write_text("\n".join(lines) + "\n")


def compute_figure(rows):
    w = 10.0 ** np.array([r["log_w"] for r in rows])
    parts = (("head", "head samples"), ("exact", "exact tier"), ("band", "safety band"))
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        ax.plot(w, [r["total"] for r in rows], "o-", color="k", lw=2.5, label="total")
        for (key, label), color in zip(parts, support.COLORS):
            ax.plot(w, [r[key] for r in rows], "o--", color=color, lw=2, label=label)
        ax.set(xscale="log", yscale="log", xlabel=r"$w_{\min}$", ylabel="A100-hours at $10^8$ stars")
        ax.invert_xaxis()
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(support.FIGURES / "y02_narrow_compute.pdf")
        plt.close(fig)


def main():
    support.apply_style()
    s = load()
    space = ParameterSpace.from_prior()
    h_nu = space.scales[space.names.index("frequency")]
    w, coherent = widths(s, h_nu)
    detected = s["dchi2"] > s["level"]
    mode = s["kind"] == "mode"
    narrow_mode = mode & detected & (w < NARROW)
    solar = s["kind"] == "solar_like"
    w_solar = solar_widths(s, h_nu)

    def tier(threshold):
        return (mode & detected & (w < threshold)) | (solar & (w_solar < threshold))

    T = float(np.median(s["T"]))
    basin = 1 / (T * (1 / REFERENCE_PERIOD) * np.log(10) * h_nu)
    eval_ms = float(json.loads(support.NUMBERS_JSON.read_text())["eTwoEvalGpu"])

    def hours(share, evals):
        return N_CATALOGUE * share * evals * eval_ms / 1e3 / 3600

    figure(s, w, coherent, detected)
    spacing = float(json.loads(support.NUMBERS_JSON.read_text())["dfLogSnrSpacing"])
    rows = target_table(tier, hours, spacing)
    target = dict(zip(TARGETS, rows))
    stored = json.loads(support.NUMBERS_JSON.read_text())
    budget = {r["log_w"]: r for r in compute_rows(tier, spacing, eval_ms, stored)}
    compute_table(list(budget.values()))
    compute_figure(list(budget.values()))
    num = {
        "nwStars": f"{len(w):,}".replace(",", "\\,"),
        "nwModeStars": f"{mode.sum():,}".replace(",", "\\,"),
        "nwRedNoise": f"{100 * np.mean(s['frequency'][mode] <= 0):.0f}",
        "nwBaseline": f"{T:.0f}",
        "nwCoherentShare": f"{100 * coherent[mode].mean():.0f}",
        "nwTriagedMode": f"{100 * np.mean(tier(TRIAGE)[mode]):.0f}",
        "nwTriagedSolar": f"{100 * np.mean(tier(TRIAGE)[solar]):.0f}",
        "nwTriagedAll": f"{100 * tier(TRIAGE).mean():.0f}",
        "nwTriagedLowMode": f"{100 * np.mean(tier(TRIAGE_LOW)[mode]):.0f}",
        "nwTriagedLowSolar": f"{100 * np.mean(tier(TRIAGE_LOW)[solar]):.0f}",
        "nwTriagedLowAll": f"{100 * tier(TRIAGE_LOW).mean():.0f}",
        "nwSolarMin": support.sci(float(np.nanmin(w_solar[solar])), 0),
        "nwNarrowMode": f"{100 * narrow_mode.sum() / mode.sum():.0f}",
        "nwNarrowAll": f"{100 * narrow_mode.mean():.1f}",
        "nwNarrowCoherent": f"{100 * coherent[narrow_mode].mean():.0f}",
        "nwVeryNarrowMode": f"{100 * (mode & detected & (w < VERY_NARROW)).sum() / mode.sum():.0f}",
        "nwVeryNarrowCoherent": f"{100 * coherent[mode & detected & (w < VERY_NARROW)].mean():.0f}",
        "nwBasin": support.sci(basin, 0),
        "nwReferencePeriod": f"{REFERENCE_PERIOD:.0f}",
        "nwNarrowEvals": f"{NARROW_EVALS:,}".replace(",", "\\,"),
        "nwAllEvals": f"{ALL_EVALS:,}".replace(",", "\\,"),
        "nwHoursTriage": f"{hours(tier(TRIAGE).mean(), NARROW_EVALS):,.0f}".replace(",", "\\,"),
        "nwHoursTriageLow": f"{hours(tier(TRIAGE_LOW).mean(), NARROW_EVALS):,.0f}".replace(",", "\\,"),
        "nwHoursAll": f"{hours(1.0, ALL_EVALS):,.0f}".replace(",", "\\,"),
    }
    for log_w, key in ((-3.0, "Three"), (-4.0, "Four")):
        w_min, _, steps, lipschitz, share = target[log_w]
        num[f"nwTarget{key}Steps"] = str(steps)
        num[f"nwTarget{key}Lipschitz"] = f"{lipschitz:,.0f}".replace(",", "\\,")
        num[f"nwTarget{key}Share"] = f"{100 * share:.1f}"
        num[f"nwTarget{key}Hours"] = f"{hours(share, NARROW_EVALS):,.0f}".replace(",", "\\,")
    num["nwLambdaMin"] = f"{LAMBDA_MIN:g}"
    for log_w, key in ((-2.0, "Two"), (-3.0, "Three"), (-4.0, "Four")):
        b = budget[log_w]
        for part in ("total", "head", "exact", "band", "encoder"):
            num[f"nwCompute{key}{part.capitalize()}"] = f"{b[part]:,.0f}".replace(",", "\\,")
    num["nwSamples"] = f"{SAMPLES:,}".replace(",", "\\,")
    crossover = np.sqrt(np.log(NARROW_EVALS / CATALOGUE_NEFF))
    num["nwPilot"] = str(PILOT)
    num["nwPilotHours"] = f"{N_CATALOGUE * PILOT * eval_ms / 1e3 / 3600:,.0f}".replace(",", "\\,")
    num["nwCatalogueNeff"] = f"{CATALOGUE_NEFF:,}".replace(",", "\\,")
    num["nwCrossoverNat"] = f"{crossover:.1f}"
    num["nwCrossoverEss"] = f"{np.exp(-crossover**2):.2f}"
    num["nwBand"] = f"{BAND:g}"
    num["nwBandEvals"] = f"{BAND_EVALS:,}".replace(",", "\\,")
    num["nwDebias"] = support.sci(DEBIAS, 0)
    num["nwEffectiveTflops"] = f"{EFFECTIVE_FLOPS / 1e12:g}"
    support.replace_numbers("nw", num)
    for k, v in num.items():
        print(f"{k:22s} {v}")


if __name__ == "__main__":
    main()
