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
                                   dips follow the scan angle (the DR4 book's "dusty star" and its twin)
   ==========  ==================  ==========================================================================

**The check first** (``STUDY129_RUN=check``, ``dr4-binarity-labels-check``): the same stages with one task each, each
reading only its first two cells (``--max-cells 2``), to measure a cell's cost in each table before the full run is
sized (CLAUDE.md: measure, then request). The full run's task counts and times below are placeholders until then.

CPU on genx, one core each. On ceph: the ids (~6 MB) and, for ~730 000 stars, ~40 columns in a few files (~250 MB);
the orbit tables a few MB.

Usage (Alexandre; on the laptop, offline):

    STUDY129_RUN=check gaia-seismo-jobs plan studies/129_binarity_labels.py --machine rusty
    gaia-seismo-jobs submit dr4-binarity-labels-check --context --resources
    gaia-seismo-jobs plan studies/129_binarity_labels.py --machine rusty          # after the check is read
    gaia-seismo-jobs submit dr4-binarity-labels-v0 --context --resources

Reference: the design note ``design/binarity_and_modes.md``; the DR4 runbook.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dr4_inputs  # noqa: E402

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
NAMED = (2032512600523519104, 2065007945079913728)    # dips following the scan angle (2026-12-05)
TASKS = {"rv": 64, "orbits": 16}                      # placeholders until the check is read
RES = {"ids": {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "00:15:00"},
       "match": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "02:00:00"},
       "merge": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:30:00"},
       "named": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "01:00:00"}}


def _paths(tables) -> str:
    return ",".join(f"{MIRROR}/{t}" for t in tables)


def run(local: bool = False):
    """The labels (module docstring); ``STUDY129_RUN=check``: one task a stage, two cells each."""
    from gaia_asteroseismology.tasks import Run, Stage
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
              resources=res("merge"), depends_on=("orbits",)),
        Stage("named", "mirror-match", {"source_ids": ",".join(str(s) for s in NAMED),
                                        "tables": _paths((*RV_TABLES, *ORBIT_TABLES, EPOCH_RV))},
              resources=res("named")),
    )
    what = "cost check, two cells a stage" if check else "every T1 star outside the held-out sky"
    return Run(name, stages, description=f"Study 129: DR4's binary and radial-velocity labels for T1 ({what}); the "
                                         "two scan-angle dippers with their epoch RVs")
