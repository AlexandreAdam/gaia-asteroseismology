"""
Study 107: the posterior predictive checks of every star of DR4's first look (PLAN T1.15 (f); the DR4 runbook's D2
go/no-go, "the posterior predictive checks' failure rate"). The per-star stage reserved the columns ``ppc_chi2`` and
``ppc_p`` and left them NaN; this run fills them after the stage, from what it stored, without rerunning it.

For each star of ``dr4-bright-grid-v0/merge/stars.h5`` with status ok or time (``star-checks``;
``star_inference.predictive_checks``): four draws of its stored posterior, at each the model's covariance of its G rows
built densely, the outlier rows set aside, the rest whitened and the linear columns fitted out; then the residuals' χ²,
the largest periodogram power at periods beyond 50 d (a long secondary period, a drift) and at shorter ones (a
periodicity the template misses), and the count of outlier rows, each a posterior predictive p-value. The light curves
and the instrument are the stage's own (read from the stage file's header). Every check is read twice, on all the
epochs the stage used and outside DR4's common windows (``observations.common_dimming.in_common_windows``: five dimming windows and
a bright-scatter window in which many stars move at once, unflagged by DR4; the ``_clean`` columns): the bright pilot
kept those epochs, and they could read as the model's failures (on a simulated star a planted 45 ppt dimming was absorbed
by the model's slow terms instead, flagged by neither reading).

  checks  ``star-checks``: 30 genx tasks of one core, 8 GB, 2 h (about 30 stars each; a star takes 20–60 s on the
          laptop).
  merge   ``star-checks-merge``: ``checks.npz`` and ``summary.json`` (1 genx task, 15 min). The summary's rates are over
          the stars **not held out** only (the runbook's D2 rule: the held-out sky, the lune 96°–168° and the bulge
          wedge 262.3°–271.3°, stays unread).

31 jobs' worth of tasks in 2 jobs, worst case 60 CPU-hours, expected ~10. ``run(dry=True)`` points at the rehearsal's
pilot r2 (``rehearsal-v1-pilot-r2/merge1``, NPE-IS draws), run locally.

**Reading.** ``merge/summary.json``: per statistic the share of stars below p = 0.01 and 0.05 (1 % and 5 % expected
if the model and the approximations hold), on all epochs and outside the common windows (``_clean``; their difference is
the windows' share), and by G third (the dimming deepens with G); then, in ``checks.npz``, the stars with the smallest
``ppc_p`` to look at (outside the held-out sky). The p-values' power and calibration are not yet measured by injected
misspecification (A44): a clean result means less than it will.

Usage (Alexandre submits, after ``dr4-bright-grid-v0``'s ``merge``; plan on the machine that submits):

    gaia-seismo-jobs plan studies/107_dr4_star_checks.py --machine rusty
    gaia-seismo-jobs submit dr4-star-checks-v0 --context --resources
"""
from __future__ import annotations

NAME = "dr4-star-checks-v0"
STARS = "dr4-bright-grid-v0/merge/stars.h5"
DRY = "rehearsal-v1-pilot-r2/merge1/stars.h5"
TASKS = 30
OPTIONS = {"n_draws": 4, "n_rep": 200, "hold_out_sky": "test"}
ENV = {"JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
CHECKS = {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "02:00:00", "environment": ENV}
MERGE = {"partition": "genx", "cpus_per_task": 1, "mem": "4G", "time": "00:15:00", "environment": ENV}


def run(dry: bool = False, root: str = ""):
    """The run (module docstring); ``dry``: on the rehearsal's pilot r2, no resources, 4 tasks (run locally)."""
    from gaia_asteroseismology.tasks import Run, Stage
    count = 4 if dry else TASKS
    name = NAME + ("-dry" if dry else "")
    checks, merge = ({}, {}) if dry else (CHECKS, MERGE)
    stages = (Stage("checks", "star-checks", {**OPTIONS, "stars": DRY if dry else STARS}, count=count,
                    resources=checks),
              Stage("merge", "star-checks-merge", {"from_stage": "checks", "from_count": count}, resources=merge,
                    depends_on=("checks",)))
    return Run(name, stages, description="Study 107: the posterior predictive checks of DR4's first look's stars"
                                         + (", dry run on the rehearsal" if dry else ""))
