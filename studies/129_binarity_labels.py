"""
Study 129: binarity, long secondary periods and missing modes; step 1, DR4's binary and radial-velocity labels for T1
(PLAN T1.29; design ``design/binarity_and_modes.md``; Alexandre, 2026-12-05: "plan the study for binarity, this will
involve fetching RVs").

Giants in close binaries can lose their stochastic modes (tides, then activity), and long secondary periods may be
binaries with a dusty companion. An S/N-selected sample would miss exactly those stars, so the stage will run on a
sample chosen by binary label, with matched controls (steps 2–4). This step reads the labels for every T1 star outside
DR4's held-out sky from rusty's mirror of DR4 (``mirror-match``, as studies 111 and 120 did). The tables' columns are
from a footer survey of the mirror (``data/dr4_mirror/mirror_survey.py``, 2026-12-05).

   ==========  ==================  ==========================================================================
   stage       task                what it does
   ==========  ==================  ==========================================================================
   ids         t1-ids              thermometer v5's T1 stars (status 0, inside the band), the held-out sky
                                   left out: ``ids.npz``
   rv          mirror-match        the RV summary and image-fit columns (``RV_COLUMNS``) of ``RV_TABLES``:
                                   ``AllSourceRvs`` (robust RV scatter, its expected size, RV against scan
                                   angle), ``AllSourceFlags`` (non_single_star, has_epoch_rv), ``GaiaSourceWithRv``
                                   (RUWE, the image fit's multi-peak and harmonic diagnostics)
   rv-merge    mirror-match-merge  one file per table
   orbits      mirror-match        every column of ``ORBIT_TABLES``, which hold few stars: DR4's orbits, masses,
                                   accelerations, RVS-only orbits, the LPV table (its photometric and RV periods),
                                   RV variability statistics, eclipsing-binary models
   orbits-merge mirror-match-merge one file per table
   named       mirror-match        every column of every table above and the epoch RVs
                                   (``Spectroscopy/RvsEpochParametersSingle``) for ``NAMED``: the two stars whose
                                   dimmings follow the scan angle (the DR4 book's "dusty star" and its twin)
   ==========  ==================  ==========================================================================

**The check first** (``STUDY129_RUN=check``, ``dr4-binarity-labels-check``): the same stages with one task each, each
reading only its first two cells (``--max-cells 2``), to measure a cell's cost in each table before the full run is
sized (CLAUDE.md: measure, then request). v0 was submitted before the check was read (Alexandre, 2026-12-05: "Lets
submit it"), so its match tasks get a generous 6 h each (charged only for the time used), not a measured one.

CPU on genx, one core each. On ceph: the ids (~6 MB) and, for ~730 000 stars, ~40 columns in a few files (~250 MB);
the orbit tables a few MB.

Usage (Alexandre; on the laptop, offline):

    STUDY129_RUN=check gaia-seismo-jobs plan studies/129_binarity_labels.py --machine rusty
    gaia-seismo-jobs submit dr4-binarity-labels-check --context --resources
    gaia-seismo-jobs plan studies/129_binarity_labels.py --machine rusty          # after the check is read
    gaia-seismo-jobs submit dr4-binarity-labels-v0 --context --resources
    python studies/129_binarity_labels.py                                         # the first labels: numbers bnl
    STUDY129_RUN=method gaia-seismo-jobs plan studies/129_binarity_labels.py --machine rusty  # the RV method
    gaia-seismo-jobs submit dr4-rv-method-v0 --context --resources
    STUDY129_RUN=flags gaia-seismo-jobs plan studies/129_binarity_labels.py --machine rusty   # the quality flags
    gaia-seismo-jobs submit dr4-quality-flags-v2 --context --resources

**The quality flags** (``flags_run``, ``dr4-quality-flags-v2``, 2026-12-06; v0 ran before the orbit merge, v1 lacked the RV method; ``stars.quality_flags``): each T1 star's
bits for no colour (the RVS/XP fit used neither XP nor Gaia's colours), an unconstrained extinction (σ(A₀) > 1 mag), RUWE
> 1.4, two image peaks in > 10 % of transits and a DR4 resolved pair. The catalogue leaves out the first two; the law
(study 84, ``--quality``) leaves out the first four (a resolved pair only once its photometry is shown affected), and the dimming flag's summary counts its stars without them. Run after v0's
orbit merge (the resolved-pair bit reads its ``NssMultiplicity.npz``; without it that bit is not evaluated).

**First labels** (``first_labels``, 2026-12-06, v0's ``rv-merge``): 714 038 stars; RV scatter over 3 × its errors for
10.7 % of the 509 084 with single-transit velocities (method 1; 201 612 have method 2, not used); DR4's ``non_single_star`` for 13.5 %; RUWE > 1.4 or two image peaks in > 10 % of transits for 37 % of study 125's
188 clear dimming stars against a few per cent of T1: the dimming flag needs a blend guard. The two scan-angle dimming stars are close
doubles in Gaia's images.

Reference: the design note ``design/binarity_and_modes.md``; the DR4 runbook.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dr4_inputs  # noqa: E402
import study_support as support  # noqa: E402

NAME = "dr4-binarity-labels-v0"
CHECK = "dr4-binarity-labels-check"
MIRROR = "/mnt/home/gaia/ceph/dr4"
RV_TABLES = ("All-source/AllSourceRvs", "All-source/AllSourceFlags", "GaiaSourceWithRv")
RV_COLUMNS = (
    # AllSourceRvs: the summary, the robust scatter against its expected size, RV against scan angle, the template
    "radial_velocity_single", "radial_velocity_single_error", "rv_nb_transits", "rv_nb_stat_transits_robust",
    "rv_time_duration", "rv_expected_sig_to_noise", "rv_renormalised_gof", "rv_chisq_pvalue", "rv_std_dev_robust",
    "rv_mean_of_errors_robust", "rv_uwe_robust", "rv_amplitude_robust", "rv_single_outlier_probability",
    "rv_assumed_sb2", "fraction_double_lined", "has_systemic_rv", "scan_angle_signal_significance",
    "scan_angle_signal_amplitude", "rv_template_teff", "rv_template_logg", "vbroad", "grvs_mag",
    # AllSourceFlags
    "non_single_star", "has_epoch_rv", "phot_variable_flag", "phot_variable_best_class",
    # GaiaSourceWithRv: astrometry and the image fit
    "ruwe", "astrometric_excess_noise", "ipd_gof_harmonic_amplitude", "ipd_gof_harmonic_phase",
    "ipd_frac_multi_peak", "ipd_frac_odd_win", "phot_proc_flag",
)
ORBIT_TABLES = (
    "Non-single_stars/NssTwoBodyOrbit", "Non-single_stars/NssMultiplicity", "Non-single_stars/NssAccelerationAstro",
    "Non-single_stars/NssNonLinearSpectro", "Non-single_stars/NssMasses", "Spectroscopy/RvsTwoBodyOrbit",
    "Variability/VariLongPeriodVariable", "Variability/VariRadVelStatistics", "Variability/VariEclipsingBinary",
)
EPOCH_RV = "Spectroscopy/RvsEpochParametersSingle"
NAMED = (2032512600523519104, 2065007945079913728)    # dimmings following the scan angle (2026-12-05)
TASKS = {"rv": 64, "orbits": 16}                      # v0 submitted before the check was read; the check (2026-12-05):
                                                      # 2 cells in 11 s (rv), 16 s (orbits), 0.3-0.5 GB: minutes a task
RES = {"ids": {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "00:15:00"},
       "match": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "06:00:00"},   # generous: unmeasured
       "merge": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:30:00"},
       "orbits-merge": {"partition": "genx", "cpus_per_task": 1, "mem": "32G", "time": "01:00:00"},   # v0's ran out
       # of memory at 8 GB, then twice at 32 GB (2026-12-06): fixed-width text as wide as its longest cell; the merge now
       # streams column by column and stores oversize text ragged (gaia_mirror.text_column)
       "named": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "01:00:00"}}


def _paths(tables) -> str:
    return ",".join(f"{MIRROR}/{t}" for t in tables)


FLAGS = "dr4-quality-flags-v2"     # v0 ran before v0's orbit merge (no resolved-pair bit); v1 had no RV-method bit
METHOD = "dr4-rv-method-v0"        # AllSourceRvs's RV method and validity for T1 (v0's rv stage did not read them)
METHOD_COLUMNS = ("rv_single_method_used", "radial_velocity_single_is_valid", "rv_invalid_reason",
                  "rvs_spec_sig_to_noise", "rv_nb_deblended_transits", "rv_visibility_periods_used")
METHOD_TASKS = 8                   # one table: v0's rv tasks read 24 cells of three tables in 164 s (2026-12-05)
LABELS_RVSXP = "dr4-rvsxp-labels-v0/cut/labels.npz"


def flags_run(local: bool = False):
    """The per-star quality flags (``FLAGS``; ``STUDY129_RUN=flags``; Alexandre, 2026-12-06: "build the flags"): one
    genx task, ``quality-flags``, from v0's ids and merged labels, the RVS/XP labels and thermometer v5. Writes
    ``flags/quality.npz`` (~10 MB), read by the law (study 84, ``--quality``) and the dimming flag's summary."""
    from gaia_asteroseismology.tasks import Run, Stage
    opts = {"ids": f"{NAME}/ids/ids.npz", "thermometer": dr4_inputs.inputs_of(NAME)["thermometer"],
            "labels": LABELS_RVSXP, "rv": f"{NAME}/rv-merge", "orbits": f"{NAME}/orbits-merge",
            "rv_method": f"{METHOD}/merge/AllSourceRvs.npz"}
    res = {} if local else {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "00:20:00"}
    return Run(FLAGS, (Stage("flags", "quality-flags", opts, resources=res),),
               description="Study 129: each T1 star's quality flags (no colour, unconstrained extinction, the signs "
                           "of a blend) for the law and the dimming flag")


def method_run(local: bool = False):
    """DR4's RV method for every T1 star (``METHOD``; ``STUDY129_RUN=method``; Alexandre, 2026-12-06: RVs measured on
    the co-added spectrum, ``rv_single_method_used = 2``, are not to be used): ``mirror-match`` of ``METHOD_COLUMNS``
    in AllSourceRvs for v0's ids, then a merge. Feeds the quality flags' RV-method bit (``flags_run``)."""
    from gaia_asteroseismology.tasks import Run, Stage
    n = 1 if local else METHOD_TASKS
    res = (lambda r: {}) if local else (lambda r: r)
    stages = (
        Stage("match", "mirror-match", {"ids": f"{NAME}/ids/ids.npz", "tables": _paths(("All-source/AllSourceRvs",)),
                                        "columns": ",".join(METHOD_COLUMNS)}, count=n,
              resources=res({"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "01:00:00"})),
        Stage("merge", "mirror-match-merge", {"from_stage": "match", "from_count": n},
              resources=res({"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "00:15:00"}),
              depends_on=("match",)),
    )
    return Run(METHOD, stages, description="Study 129: DR4's RV method (single transits or the co-added spectrum) and "
                                           "RV validity for every T1 star outside the held-out sky")


def run(local: bool = False):
    """The labels (module docstring); ``STUDY129_RUN=check``: one task a stage, two cells each; ``STUDY129_RUN=flags``:
    the quality flags (``flags_run``)."""
    from gaia_asteroseismology.tasks import Run, Stage
    if os.environ.get("STUDY129_RUN") == "flags":
        return flags_run(local)
    if os.environ.get("STUDY129_RUN") == "method":
        return method_run(local)
    check = os.environ.get("STUDY129_RUN") == "check"
    name = CHECK if check else NAME
    res = (lambda k: {}) if local else (lambda k: RES[k])
    n = {k: 1 for k in TASKS} if (check or local) else TASKS
    cells = {"max_cells": 2} if check else {}
    ids = f"{name}/ids/ids.npz"
    therm = dr4_inputs.inputs_of(NAME)["thermometer"]
    stages = (
        Stage("ids", "t1-ids", {"thermometer": therm, "hold_out_sky": "test"}, resources=res("ids")),
        Stage("rv", "mirror-match", {"ids": ids, "tables": _paths(RV_TABLES), "columns": ",".join(RV_COLUMNS),
                                     **cells}, count=n["rv"], resources=res("match"), depends_on=("ids",)),
        Stage("rv-merge", "mirror-match-merge", {"from_stage": "rv", "from_count": n["rv"]}, resources=res("merge"),
              depends_on=("rv",)),
        Stage("orbits", "mirror-match", {"ids": ids, "tables": _paths(ORBIT_TABLES), **cells}, count=n["orbits"],
              resources=res("match"), depends_on=("ids",)),
        Stage("orbits-merge", "mirror-match-merge", {"from_stage": "orbits", "from_count": n["orbits"]},
              resources=res("orbits-merge"), depends_on=("orbits",)),
        Stage("named", "mirror-match", {"source_ids": ",".join(str(s) for s in NAMED),
                                        "tables": _paths((*RV_TABLES, *ORBIT_TABLES, EPOCH_RV))},
              resources=res("named")),
    )
    what = "cost check, two cells a stage" if check else "every T1 star outside the held-out sky"
    return Run(name, stages, description=f"Study 129: DR4's binary and radial-velocity labels for T1 ({what}); the "
                                         "two scan-angle dimming stars with their epoch RVs")


DIMMING_CLEAR = "dip_flags/clear.csv"             # study 125's clear one-sided dimming stars (v1, outside the held-out sky)


def _num(a):
    a = np.asarray(a)
    if a.dtype.kind in "fiub":
        return a.astype(float)
    return np.array([float(x) if str(x) not in ("", "nan", "None") else np.nan for x in a])


def first_labels(write: bool = True, root=None) -> dict:
    """The first reading of v0's ``rv-merge`` (2026-12-06): the RV scatter over its mean error across T1, DR4's
    ``non_single_star`` share, and the blend indicators (RUWE > 1.4, two image peaks in > 10 % of transits) in T1 against
    study 125's clear dimming stars; the two scan-angle dimming stars' image-fit diagnostics and DR4 pairs from the check's
    ``named`` stage. RV-based numbers use single-transit velocities only (DR4's ``rv_single_method_used = 1``, from
    ``dr4-rv-method-v0``; 2026-12-06). Numbers ``bnl``."""
    import csv
    root = Path(root or support.DATA / "runs")
    r_ = root / NAME / "rv-merge"
    r = dict(np.load(r_ / "AllSourceRvs.npz"))
    f = dict(np.load(r_ / "AllSourceFlags.npz"))
    g = dict(np.load(r_ / "GaiaSourceWithRv.npz"))
    nt, sd, me = _num(r["rv_nb_transits"]), _num(r["rv_std_dev_robust"]), _num(r["rv_mean_of_errors_robust"])
    pv = _num(r["rv_chisq_pvalue"])
    meth_file = root / METHOD / "merge" / "AllSourceRvs.npz"
    if not meth_file.exists():
        raise FileNotFoundError(f"{meth_file}: the RV method (dr4-rv-method-v0) is needed; method 2 RVs are not used")
    m = dict(np.load(meth_file))
    o = np.argsort(m["source_id"])
    k = np.clip(np.searchsorted(m["source_id"][o], r["source_id"]), 0, o.size - 1)
    method = np.where(m["source_id"][o][k] == r["source_id"], _num(m["rv_single_method_used"])[o][k], np.nan)
    grvs = _num(r["grvs_mag"])
    single = method == 1                    # RVs from single transits only (Alexandre, 2026-12-06: not method 2)
    has = np.isfinite(sd) & (nt >= 5) & single
    ratio = sd / me
    ruwe, mp = _num(g["ruwe"]), _num(g["ipd_frac_multi_peak"])
    blend = (ruwe > 1.4) | (mp > 10)
    gi = {int(s): i for i, s in enumerate(g["source_id"])}
    ri = {int(s): i for i, s in enumerate(r["source_id"])}
    with open(support.DATA / DIMMING_CLEAR) as fh:
        clear = np.array([int(row["source_id"]) for row in csv.DictReader(fh)])
    cg = np.array([gi[s] for s in clear if s in gi])
    cr = np.array([ri[s] for s in clear if s in ri])
    crh = cr[has[cr]]
    pct = lambda x: f"{100 * x:.1f}"       # noqa: E731
    nums = {"bnlStars": f"{r['source_id'].size:,}".replace(",", "\\,"),
            "bnlWithRv": f"{int(has.sum()):,}".replace(",", "\\,"),
            "bnlMethodTwo": f"{int(np.sum(method == 2)):,}".replace(",", "\\,"),
            "bnlMethodTwoShare": pct(np.mean(method == 2)),
            "bnlMethodOther": str(int(np.sum(np.isfinite(method) & (method != 1) & (method != 2)))),
            "bnlMethodFive": str(int(np.sum(method == 5))), "bnlMethodZero": str(int(np.sum(method == 0))),
            # DR4 switches on external_apparent_grvs <= 11 (Sartoretti et al. 2026, Sect. 6.2.1); in the measured
            # grvs_mag the switch shows as below
            "bnlSwitchBright": str(int(np.sum(method[grvs < 10.9] == 2))),
            "bnlSwitchBrightOf": f"{int(np.sum(grvs < 10.9)):,}".replace(",", "\\,"),
            "bnlSwitchFaint": str(int(np.sum(method[grvs > 11.1] == 1))),
            "bnlSwitchFaintOf": f"{int(np.sum(grvs > 11.1)):,}".replace(",", "\\,"),
            "bnlSwitchPredict": pct(np.mean((grvs[np.isin(method, [1, 2]) & np.isfinite(grvs)] > 11.0)
                                            == (method[np.isin(method, [1, 2]) & np.isfinite(grvs)] == 2))),
            "bnlClearMethodTwo": pct(np.mean(method[cr] == 2)),
            "bnlRvRatioMedian": f"{np.nanmedian(ratio[has]):.2f}",
            "bnlRvOverTwo": pct(np.mean(ratio[has] > 2)), "bnlRvOverThree": pct(np.mean(ratio[has] > 3)),
            "bnlRvChiTiny": pct(np.nanmean(pv[has] < 1e-6)),
            "bnlNonSingle": f"{int(np.nansum(_num(f['non_single_star']) > 0)):,}".replace(",", "\\,"),
            "bnlNonSingleShare": pct(np.nanmean(_num(f["non_single_star"]) > 0)),
            "bnlRuwe": pct(np.nanmean(ruwe > 1.4)), "bnlMultiPeak": pct(np.nanmean(mp > 10)),
            "bnlBlend": pct(np.nanmean(blend)),
            "bnlClear": str(clear.size), "bnlClearRuwe": pct(np.mean(ruwe[cg] > 1.4)),
            "bnlClearMultiPeak": pct(np.mean(mp[cg] > 10)), "bnlClearBlend": pct(np.mean(blend[cg])),
            "bnlClearRvOverThree": pct(np.mean(ratio[crh] > 3))}
    named = root / CHECK / "named" / "match_0000.npz"
    if named.exists():
        z = np.load(named)
        t = lambda name: {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(name + "__")}   # noqa: E731
        gs, rs, ms = t("GaiaSourceWithRv"), t("AllSourceRvs"), t("NssMultiplicity")
        for tag, sid in (("Dusty", NAMED[0]), ("Twin", NAMED[1])):
            i = int(np.flatnonzero(gs["source_id"] == sid)[0])
            j = int(np.flatnonzero(rs["source_id"] == sid)[0])
            nums.update({f"bnl{tag}Ruwe": f"{_num(gs['ruwe'])[i]:.1f}",
                         f"bnl{tag}MultiPeak": f"{_num(gs['ipd_frac_multi_peak'])[i]:.0f}",
                         f"bnl{tag}Harmonic": f"{_num(gs['ipd_gof_harmonic_amplitude'])[i]:.2f}",
                         f"bnl{tag}RvScatter": f"{_num(rs['rv_std_dev_robust'])[j]:.1f}",
                         f"bnl{tag}RvError": f"{_num(rs['rv_mean_of_errors_robust'])[j]:.1f}",
                         f"bnl{tag}RvTransits": f"{_num(rs['rv_nb_transits'])[j]:.0f}",
                         f"bnl{tag}RvMethod": f"{_num(rs['rv_single_method_used'])[j]:.0f}"})
        pair = np.flatnonzero(ms["source_id"] == NAMED[0])
        nums["bnlDustyPair"] = str(ms["related_sources"][pair[0]]).strip("[]") if pair.size else "none"
        nums["bnlDustyBpRp"] = "none" if not np.isfinite(_num(gs["bp_rp"])[int(np.flatnonzero(gs["source_id"] == NAMED[0])[0])]) else "given"
    print(nums)
    if write:
        support.replace_numbers("bnl", nums)
    return nums


QUALITY_FILE = "dr4-quality-flags-v1/flags/quality.npz"   # the book's counts (v2 adds only the RV-method bit)


def flags_and_orbits(write: bool = True, root=None) -> dict:
    """The quality flags (v1) and DR4's orbit tables for T1 (2026-12-06): each flag's count, the catalogue's and the
    law's exclusions, how the blend signs overlap with orbital motion (an astrometric orbit or acceleration raises RUWE
    without any neighbour's light) and with DR4's resolved pairs; the orbit solutions by type, their periods, the mass
    rows by how M1 was set; the LPVs with a photometric and an RV period. Reads the fetched flags if present, else
    computes them from the same inputs (``stars.quality_flags``; the counts are checked against the cluster's
    summary). Numbers ``bqf``."""
    from gaia_asteroseismology.stars import quality_flags as qf
    root = Path(root or support.DATA / "runs")
    rv, orb = root / NAME / "rv-merge", root / NAME / "orbits-merge"
    load = lambda path, keys=None: (lambda f: {k: f[k] for k in (keys or f.files)})(np.load(path))   # noqa: E731
    gaia = load(rv / "GaiaSourceWithRv.npz", ["source_id", "ruwe", "ipd_frac_multi_peak"])
    multi = load(orb / "NssMultiplicity.npz", ["source_id", "number_of_pairs"])
    if (root / QUALITY_FILE).exists():
        q = load(root / QUALITY_FILE)
    else:
        sid = load(rv / "AllSourceRvs.npz", ["source_id"])["source_id"]
        therm = load(root / dr4_inputs.THERMOMETERS["v5"].replace("thermo-summary", "slim"), ["source_id", "a0_sd"])
        lab = load(root / LABELS_RVSXP, ["source_id", "rvsxp_has_xp", "rvsxp_gaia_colours_used"])
        q = qf.quality_flags(sid, therm, lab, gaia, multi)
    sid, flags = np.asarray(q["source_id"], np.int64), np.asarray(q["flags"], np.int64)
    c = qf.counts(flags)
    bit = lambda name: ((flags >> qf.BITS[name]) & 1).astype(bool)        # noqa: E731
    ruwe, mp, pair = bit("ruwe"), bit("multi_peak"), bit("resolved_pair")
    orbit = load(orb / "NssTwoBodyOrbit.npz", ["source_id", "solution_type", "period"])
    acc = load(orb / "NssAccelerationAstro.npz", ["source_id"])
    nonlin = load(orb / "NssNonLinearSpectro.npz", ["source_id"])
    motion = np.isin(sid, np.concatenate([orbit["source_id"], acc["source_id"], nonlin["source_id"]]))
    st = orbit["solution_type"]
    kind = lambda *names: int(np.isin(st, names).sum())                    # noqa: E731
    masses = load(orb / "NssMasses.npz", ["source_id", "m1_ref", "combination_method"])
    lpv = load(orb / "VariLongPeriodVariable.npz", ["source_id", "model_phot_frequency", "model_rv_frequency"])
    rvf = _num(lpv["model_rv_frequency"]) if lpv["model_rv_frequency"].dtype.kind in "fiub" else np.array(
        [str(x) not in ("", "nan", "[]", "None") for x in lpv["model_rv_frequency"]], float)
    n = sid.size
    big = lambda x: f"{int(x):,}".replace(",", "\\,")                  # noqa: E731
    pct = lambda x, d=n: f"{100 * x / d:.1f}"                              # noqa: E731
    P = _num(orbit["period"])
    m1_iso = int(np.char.startswith(masses["m1_ref"].astype(str), "IsocLum").sum())
    m1_flame = int(np.char.startswith(masses["m1_ref"].astype(str), "FLAME").sum())
    nums = {"bqfStars": big(n), "bqfNoColour": big(c["no_colour"]), "bqfExtinction": big(c["extinction_unconstrained"]),
            "bqfRuwe": big(c["ruwe"]), "bqfRuweShare": pct(c["ruwe"]), "bqfMultiPeak": big(c["multi_peak"]),
            "bqfMultiPeakShare": pct(c["multi_peak"]), "bqfPair": big(c["resolved_pair"]),
            "bqfPairShare": pct(c["resolved_pair"]), "bqfCatalogue": big(c["catalogue_excluded"]),
            "bqfLaw": big(c["law_excluded"]), "bqfLawShare": pct(c["law_excluded"]),
            "bqfRuweMotion": pct(np.sum(ruwe & motion), max(int(ruwe.sum()), 1)),
            "bqfMultiPeakMotion": pct(np.sum(mp & motion), max(int(mp.sum()), 1)),
            "bqfRuweNoMotion": big(np.sum(ruwe & ~motion)),
            "bqfPairBlendSign": pct(np.sum(pair & (ruwe | mp)), max(int(pair.sum()), 1)),
            "bqfPairOne": big(np.sum(_num(multi["number_of_pairs"]) == 1)),
            "bqfPairMore": big(np.sum(_num(multi["number_of_pairs"]) >= 2)),
            "bqfBlendNoPair": big(np.sum((ruwe | mp) & ~pair & ~motion)),
            "bqfOrbits": big(st.size), "bqfOrbitStars": big(np.unique(orbit["source_id"]).size),
            "bqfOrbitShare": pct(np.unique(orbit["source_id"]).size),
            "bqfAstroSpectro": big(kind("AstroSpectroSB1")), "bqfOrbital": big(kind("Orbital")),
            "bqfOrbitalWeak": big(kind("OrbitalPoorlyConstrained", "OrbitalAlternative")),
            "bqfSbOne": big(kind("SB1")), "bqfSbScan": big(kind("SB1ScanAngleK1", "SB1ScanAngleK12")),
            "bqfPulsation": big(kind("Pulsation", "PulsationScanAngleK1")),
            "bqfEclipsing": big(kind("EclipsingBinary", "EclipsingSpectroSB1")),
            "bqfEclipsingRv": big(kind("EclipsingSpectroSB1")),
            "bqfSbTwo": big(sum(int(("SB2" in str(x))) for x in np.unique(st))),
            "bqfPeriodMedian": f"{np.nanmedian(P):.0f}", "bqfPeriodLo": f"{np.nanpercentile(P, 25):.0f}",
            "bqfPeriodHi": f"{np.nanpercentile(P, 75):.0f}",
            "bqfAccelerations": big(acc["source_id"].size), "bqfNonLinear": big(nonlin["source_id"].size),
            "bqfMassRows": big(masses["source_id"].size), "bqfMassStars": big(np.unique(masses["source_id"]).size),
            "bqfMassIso": big(m1_iso), "bqfMassFlame": big(m1_flame),
            "bqfLpv": big(lpv["source_id"].size), "bqfLpvShare": pct(lpv["source_id"].size),
            "bqfLpvRv": big(np.sum(np.isfinite(rvf) & (rvf > 0))),
            "bqfRvsOrbits": big(np.load(orb / "RvsTwoBodyOrbit.npz")["source_id"].size)}
    if not (root / QUALITY_FILE).exists():      # computed here: it must match the cluster's run (2026-12-06 summary)
        assert (c["catalogue_excluded"], c["law_excluded"], c["resolved_pair"]) == (26, 18931, 126049), c
    print(nums)
    if write:
        support.replace_numbers("bqf", nums)
    return nums


if __name__ == "__main__":
    first_labels()
    flags_and_orbits()
