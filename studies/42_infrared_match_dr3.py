"""
Study 42, the cross-match: study 41's DR3 giant sample matched to study 42's bright AllWISE catalogue (lab notebook A34).

Study 42 staged the bright AllWISE sources (with their 2MASS J, H, K_s) on ceph, in 96 blocks
(``infrared-catalogue-v0/allwise/``). Here every star of the DR3 sample (``dr3-rehearsal/sample.npz`` beside the runs,
copied from the laptop's ``data/dr3_rehearsal/``: 120 593 giants, the whole sky) takes the nearest AllWISE source
within 1.5″ at AllWISE's epoch (``observations.infrared.crossmatch``), with its bands. The whole-sky sample needs
every block in memory at once, too much for a login node (killed, 2026-11-21): hence a job.

  summary   one task (``infrared-match``): 1 CPU, 32 GB, 1 h. Reads the 96 blocks and the sample; writes
            summary/match.npz (per star: the match's index, separation, sources within the radius, and the
            AllWISE columns prefixed ``wise_``; ~30 MB), which ``fetch`` brings back.

Usage:

    gaia-seismo-jobs plan studies/42_infrared_match_dr3.py --machine <profile>
    gaia-seismo-jobs submit infrared-match-dr3-v0 --context --resources
    gaia-seismo-jobs fetch infrared-match-dr3-v0                  # then unzip into data/infrared-match-dr3-v0/
    python studies/42_infrared_match_dr3.py --numbers              # the match's quality and W2's saturation test
                                                                  # -> notes/numbers.tex, figures/aj01 (A34)

The numbers read the fetched match and the laptop's sample (``data/dr3_rehearsal/sample.npz``). Saturation limits
(``SAT_W1``, ``SAT_W2``): the magnitudes where WISE's detectors saturate (Cutri et al. 2013).
"""
from __future__ import annotations

import sys

import numpy as np

from gaia_asteroseismology.tasks import Run, Stage

NAME = "infrared-match-dr3-v0"
CATALOGUE_RUN = "infrared-catalogue-v0"
GAIA_FILE = "dr3-rehearsal/sample.npz"           # under the project's folder of the results root, beside the runs
N_BLOCKS = 96
CPU = {"cpus_per_task": 1, "mem": "32G", "time": "01:00:00"}
SAT_W1, SAT_W2 = 8.1, 6.7                        # WISE's saturation [mag]
BC_K_ROUGH = 2.6                                 # a 4000 K giant's K-band bolometric correction, for a rough log L
GIANT_COLOUR_MIN = 1.5
# The saturation test (lab notebook A34): high latitude (little dust), W2 not flagged, a narrow J − K_s
HIGH_LATITUDE, COLOUR_BAND = 30.0, (1.05, 1.25)
W2_BINS = ((6.7, 9.0), (5.5, 6.7), (4.5, 5.5), (3.0, 4.5))      # the first unsaturated: the reference
LUM_BINS = ((2.8, 3.1), (3.1, 3.4), (3.4, 3.7))                           # G − K_s below this: too blue for a giant, a likely wrong match


def run(local: bool = False) -> Run:
    opts = {"gaia_file": GAIA_FILE, "catalogue_run": CATALOGUE_RUN, "catalogue_stage": "allwise",
            "n_blocks": 3 if local else N_BLOCKS}
    return Run(NAME, (Stage("summary", "infrared-match", opts, resources={} if local else CPU),),
               description="Study 42: the DR3 sample matched to the bright AllWISE catalogue")


def rough_log_l(match: dict, sample: dict):
    """log L from K_s and the parallax, with one bolometric correction and no extinction (a rough ordering only)."""
    return -0.4 * (match["wise_k_m_2mass"] - (10 - 5 * np.log10(sample["parallax"])) + BC_K_ROUGH - 4.74)


def saturation_test(match: dict, sample: dict) -> dict:
    """H − W2 against W2 at high latitude, W2 unflagged, J − K_s in ``COLOUR_BAND``: per bin of W2 (``W2_BINS``), in
    all and per bin of rough log L (``LUM_BINS``), the median, a robust spread (IQR/1.35) and the count. Dust and
    temperature held (nearly) fixed, a trend with W2 is the saturated photometry's bias."""
    hit = match["index"] >= 0
    h, w2, j, ks = (match[f"wise_{k}"] for k in ("h_m_2mass", "w2mpro", "j_m_2mass", "k_m_2mass"))
    clean = np.array([len(c) > 1 and c[1] == "0" for c in match["wise_cc_flags"]])
    jk = j - ks
    base = (hit & clean & (np.abs(sample["b"]) > HIGH_LATITUDE) & np.isfinite(h + w2 + j + ks)
            & (jk > COLOUR_BAND[0]) & (jk < COLOUR_BAND[1]))
    log_l = rough_log_l(match, sample)
    colour = h - w2

    def stats(sel):
        x = colour[sel]
        return (float(np.median(x)), float(np.subtract(*np.percentile(x, [75, 25])) / 1.35), int(sel.sum())) \
            if sel.sum() >= 15 else (np.nan, np.nan, int(sel.sum()))

    out = {"all": [stats(base & (w2 >= lo) & (w2 < hi)) for lo, hi in W2_BINS]}
    for lo_l, hi_l in LUM_BINS:
        in_l = base & (log_l >= lo_l) & (log_l < hi_l)
        out[(lo_l, hi_l)] = [stats(in_l & (w2 >= lo) & (w2 < hi)) for lo, hi in W2_BINS]
    out["n"] = int(base.sum())
    return out


def figure(test: dict, path):
    """H − W2 against W2 (bin centres), one line per bin of log L: flat if W2 were sound."""
    import matplotlib.pyplot as plt
    import study_support as support
    support.apply_style()
    x = [np.mean(b) for b in W2_BINS]
    with plt.rc_context({"font.size": 16, "axes.labelsize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15,
                         "legend.fontsize": 14}):
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.axvspan(2.5, SAT_W2, color="0.9", lw=0)
        ax.text(SAT_W2 - 0.15, 0.22, "W2 saturated", ha="left", fontsize=14, color="0.35")
        for c, key in zip(support.COLORS, LUM_BINS, strict=False):
            y = [m for m, _, _ in test[key]]
            ax.plot(x, y, "o-", color=c, ms=7, lw=2, label=rf"$\log L$ {key[0]}--{key[1]}")
        ax.set(xlim=(8.5, 2.5), ylim=(0.2, 0.75), xlabel=r"$W2$ [mag]", ylabel=r"$H - W2$ [mag]")
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def numbers(match: dict, sample: dict) -> dict:
    """The match's quality, as macros (lab notebook A34): how many matched, the separations, the matches too blue for
    a giant, the unmatched by latitude, the 2MASS completeness, WISE's saturation and contamination flags."""
    pct = lambda x, d=1: f"{100 * np.mean(x):.{d}f}"                       # noqa: E731
    hit = match["index"] >= 0
    sep = match["separation"][hit]
    g, ks = sample["phot_g_mean_mag"], match["wise_k_m_2mass"]
    colour = (g - ks)[hit & np.isfinite(ks)]
    plane = np.abs(sample["b"]) < 5
    cc = match["wise_cc_flags"][hit]
    flag = {band: np.array([c[i] for c in cc]) for i, band in enumerate(("One", "Two"))}
    out = {"irmStars": f"{len(hit):,}".replace(",", "\\,"), "irmMatched": f"{int(hit.sum()):,}".replace(",", "\\,"),
           "irmMatchedShare": pct(hit), "irmUnmatchedShare": pct(~hit),
           "irmUnmatchedPlane": pct(plane[~hit], 0), "irmPlaneMatched": pct(hit[plane]),
           "irmHighMatched": pct(hit[~plane]),
           "irmSepMedian": f"{np.median(sep):.2f}", "irmSepNinety": f"{np.percentile(sep, 90):.2f}",
           "irmSepNinetyNine": f"{np.percentile(sep, 99):.2f}", "irmCrowded": str(int((match["n_within"] > 1).sum())),
           "irmBlue": str(int((colour < GIANT_COLOUR_MIN).sum())),
           "irmColourLow": f"{np.percentile(colour, 1):.1f}", "irmColourHigh": f"{np.percentile(colour, 99):.1f}",
           "irmColourMedian": f"{np.median(colour):.1f}",
           "irmKsMissing": pct(~np.isfinite(match["wise_k_msig_2mass"][hit])),
           "irmKsLow": f"{np.nanpercentile(ks[hit], 1):.1f}", "irmKsHigh": f"{np.nanpercentile(ks[hit], 99):.1f}",
           "irmKsMedian": f"{np.nanmedian(ks[hit]):.1f}",
           "irmSatOne": pct(match["wise_w1mpro"][hit] < SAT_W1, 0), "irmSatTwo": pct(match["wise_w2mpro"][hit] < SAT_W2, 0),
           "irmSatOneLimit": f"{SAT_W1}", "irmSatTwoLimit": f"{SAT_W2}"}
    log_l = rough_log_l(match, sample)
    w2 = match["wise_w2mpro"]
    for tag, lo, hi in (("LowL", 2.5, 3.0), ("MidL", 3.0, 3.5), ("HighL", 3.5, 9.0)):
        sel = hit & (log_l >= lo) & (log_l < hi) & np.isfinite(w2)
        out[f"irmSatTwo{tag}"] = pct(w2[sel] < SAT_W2, 0)
        out[f"irmStars{tag}"] = f"{int(sel.sum()):,}".replace(",", "\\,")
    for band, f in flag.items():
        out[f"irmContam{band}"] = pct(np.char.islower(f), 0)
        out[f"irmSpurious{band}"] = pct(np.char.isupper(f), 0)
    # where W2 is usable (unsaturated, unflagged) among T1-like giants, by distance and in the far plane
    clean2 = np.array([len(c) > 1 and c[1] == "0" for c in match["wise_cc_flags"]])
    usable = hit & (match["wise_w2mpro"] > SAT_W2) & clean2
    dist = 1.0 / sample["parallax"]                                            # kpc
    t1 = hit & (log_l >= 2.5) & (log_l < 3.7)
    out["irmUsableTOne"] = pct(usable[t1], 0)
    out["irmStarsTOne"] = f"{int(t1.sum()):,}".replace(",", "\\,")
    for tag, lo, hi in (("Near", 0, 1.25), ("Mid", 1.25, 2.5), ("Far", 2.5, 4), ("Farther", 4, 8), ("Farthest", 8, 1e3)):
        sel = t1 & (dist >= lo) & (dist < hi)
        out[f"irmUsable{tag}"] = pct(usable[sel], 0)
        out[f"irmPlaneShare{tag}"] = pct(plane[sel], 0)
    out["irmUsableFarPlane"] = pct(usable[t1 & plane & (dist > 3)], 0)
    out["irmUsableSouthPlane"] = pct(usable[t1 & plane & (sample["dec"] < -30)], 0)
    test = saturation_test(match, sample)
    ref = test["all"][0][0]
    out["irmTestStars"] = f"{test['n']:,}".replace(",", "\\,")
    out["irmTestRef"] = f"{ref:.2f}"
    for tag, (m, spread, _) in zip(("Ref", "Mild", "Mid", "Deep"), test["all"], strict=True):
        out[f"irmSpread{tag}"] = f"{spread:.2f}"
        if tag != "Ref":
            out[f"irmBias{tag}"] = f"{m - ref:.2f}"
            out[f"irmBiasAk{tag}"] = f"{0.92 * (m - ref):.2f}"
    mid = test[LUM_BINS[1]]
    out["irmBiasFixedL"] = f"{mid[-1][0] - mid[0][0]:.2f}"
    deep = [test[k][2][0] for k in LUM_BINS]                    # W2 4.5–5.5, across log L
    out["irmLumTerm"] = f"{deep[-1] - deep[0]:.2f}"
    return out


if __name__ == "__main__":
    if "--numbers" in sys.argv[1:]:
        import study_support as support
        match = dict(np.load(support.DATA / NAME / "summary" / "match.npz"))
        sample = dict(np.load(support.DATA / "dr3_rehearsal" / "sample.npz"))
        assert np.array_equal(match["source_id"], sample["source_id"]), "the match is not of this sample"
        out = numbers(match, sample)
        support.save_numbers(out)
        figure(saturation_test(match, sample), support.FIGURES / "aj01_w2_saturation.pdf")
        print("\n".join(f"{k} = {v}" for k, v in out.items()))
    else:
        print(__doc__)
