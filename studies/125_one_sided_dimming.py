"""
Study 125: one-sided dimming, a flag for the stars whose light curves dim as an eclipse's would (PLAN T1.26;
``observations.dimming``; ``tasks.dimming``; lab notebook A76).

**The worry** (Alexandre, 2026-12-04): eclipses read as the giant's signal. An eclipse only dims; a few sparse epochs in
eclipse are sharp one-sided features that a Gaussian process can take as high-frequency power. The likelihood's outlier
mixture absorbs an isolated deep epoch, and the LSP a binary's smooth ellipsoidal swing, but repeated dimmings of tens of
ppt could pull ν_max up. The flag lists the stars to look at: each epoch against the median of the neighbouring visits
(240 d, its own visit left out), the epochs more than 4 robust scales below and above counted, and the third-deepest
over the third-highest (``observations.dimming``: clear if n₋ ≥ 5, n₋ > 2 n₊ and ρ ≥ 4; a candidate at n₋ ≥ 3, ρ ≥ 2).
The same rules on the light curve turned upside down (the mirror) give the chance level: no eclipse makes a star
one-sided towards bright.

**Local** (``python studies/125_one_sided_dimming.py``): the two pilots' 1 200 DR4 giants; the flagged stars' sheets (the
grid pilot's, study 112) copied to ``data/first_look_dr4-grid-pilot-v0/dips_flagged/``. **On rusty** (``run()``,
``dr4-dip-flags-v0``): every T1 candidate in the network pilot's clean files, in T1's band by thermometer v5
(``dip-flags``: 32 genx tasks of 8 files; ``dip-flags-summary``: ``dips.npz`` and the counts with the mirror's).

Found (2026-12-04, the pilots): 1 clear and 5 candidates, against 3 and 9 for the mirror: no excess of eclipses among
the pilots' giants; the flag is a list to look at. Numbers ``dimming``.

Usage:

    python studies/125_one_sided_dimming.py                                    # the pilots (local)
    gaia-seismo-jobs plan studies/125_one_sided_dimming.py --machine rusty     # every T1 candidate (Alexandre)
    gaia-seismo-jobs submit dr4-dip-flags-v0 --context --resources
    STUDY125_RUN=v1 gaia-seismo-jobs plan studies/125_one_sided_dimming.py --machine rusty   # without the held-out sky
    gaia-seismo-jobs submit dr4-dip-flags-v1 --context --resources

v0 counted DR4's held-out sky's stars; v1 drops them from v0's shards (2026-12-04, Alexandre: the held-out sky is kept
from every measurement until the unveil). On all of T1 (v0): 234 clear, 4 646 candidates; the mirror 1 142 and 8 614.
"""
from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dr4_inputs  # noqa: E402
import study_support as support  # noqa: E402

NAME = "dr4-dip-flags-v0"
CLEAN = dr4_inputs.inputs_of(NAME)["clean"]
BATCHES, TASKS = 256, 32
THERMOMETER = dr4_inputs.inputs_of(NAME)["thermometer"]
CPU_ENV = {"JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
RES = {"dip-flags": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "01:00:00", "environment": CPU_ENV},
       "summary": {"partition": "genx", "cpus_per_task": 1, "mem": "8G", "time": "00:20:00", "environment": CPU_ENV}}
PILOTS = (support.DATA / "runs" / "dr4-grid-pilot-v0" / "pilot" / "pilot.h5",
          support.DATA / "runs" / "dr4-npe-pilot-v0" / "pilot" / "pilot.h5")
SHEETS = support.DATA / "first_look_dr4-grid-pilot-v0"


DIMMING_V1 = "dr4-dip-flags-v1"          # v0's flags without DR4's held-out sky (2026-12-04)


def run(local: bool = False):
    import os

    from gaia_asteroseismology.tasks import Run, Stage
    if os.environ.get("STUDY125_RUN") == "v1":      # v0's shards, the held-out sky's stars dropped
        return Run(DIMMING_V1, (
            Stage("summary", "dip-flags-summary", {"from_dir": f"{NAME}/dip-flags", "from_count": 1 if local else TASKS,
                                                   "hold_out_sky": "test"}, resources={} if local else RES["summary"]),
        ), description="Study 125: the dimming flags without DR4's held-out sky (v0's shards)")
    res = (lambda name: {}) if local else (lambda name: RES[name])
    n = 1 if local else TASKS
    return Run(NAME, (
        Stage("dip-flags", "dip-flags", {"clean": CLEAN, "batches": BATCHES, "thermometer": THERMOMETER}, count=n,
              resources=res("dip-flags")),
        Stage("summary", "dip-flags-summary", {"from_stage": "dip-flags", "from_count": n}, resources=res("summary"),
              depends_on=("dip-flags",)),
    ), description="Study 125: one-sided dimming flagged on every T1 candidate, with the mirror's count as the chance level")


def pilot_flags() -> list[dict]:
    import h5py

    from gaia_asteroseismology.observations.dimming import one_sided
    rows, seen = [], set()
    for path in PILOTS:
        with h5py.File(path) as h:
            src = {k: h[f"sources/{k}"][()] for k in ("source_id", "start", "count")}
            lc = {k: h[f"lightcurves/{k}"][()] for k in ("time", "value", "band")}
        for k, sid in enumerate(src["source_id"]):
            if int(sid) in seen:
                continue
            seen.add(int(sid))
            s = slice(src["start"][k], src["start"][k] + src["count"][k])
            g = lc["band"][s] == 0
            v = lc["value"][s][g]
            rows.append({"source_id": int(sid), "pilot": path.parent.parent.name,
                         **one_sided(lc["time"][s][g], v / np.median(v) - 1.0)})
    return rows


def main(write: bool = True) -> dict:
    from gaia_asteroseismology.observations.dimming import FLAGS
    rows = pilot_flags()
    flag = np.array([r["flag"] for r in rows])
    mirror = np.array([r["mirror"] for r in rows])
    nums = {"dipStars": f"{len(rows):,}".replace(",", r"\,"), "dipClear": str(int((flag == FLAGS["clear"]).sum())),
            "dipCandidate": str(int((flag == FLAGS["candidate"]).sum())),
            "dipMirrorClear": str(int((mirror == FLAGS["clear"]).sum())),
            "dipMirrorCandidate": str(int((mirror == FLAGS["candidate"]).sum()))}
    print(nums)
    out = SHEETS / "dips_flagged"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    sheets = {int(p.stem.split("_")[1]): p for p in (SHEETS / "png").glob("*.png")}
    listed = []
    for r in sorted(rows, key=lambda r: (-r["flag"], -r["n_low"])):
        if r["flag"] == FLAGS["none"]:
            continue
        name = "clear" if r["flag"] == FLAGS["clear"] else "candidate"
        fn = f"{name}_{r['n_low']}low_{r['n_high']}high_{r['source_id']}.png"
        if r["source_id"] in sheets:
            shutil.copy(sheets[r["source_id"]], out / fn)
        listed.append({"file": fn if r["source_id"] in sheets else "", **{k: (round(v, 5) if isinstance(v, float) else v)
                                                                          for k, v in r.items()}})
        print(name, r)
    if listed:
        with open(out / "index.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(listed[0]))
            w.writeheader()
            w.writerows(listed)
    if write:
        support.replace_numbers("dip", nums)
    return nums


V1_SUMMARY = support.DATA / "runs" / DIMMING_V1 / "summary" / "dips.npz"
GP_TABLE = support.DATA / "eclipse_test" / "table.csv"


def v1_numbers(write: bool = True) -> dict:
    """The flags on T1 outside the held-out sky (``dr4-dip-flags-v1``) against the mirror's, by G; and the grid pilot's
    flags against study 126's dimmings and rises beyond 3σ from each star's own model (numbers ``dpv``)."""
    from gaia_asteroseismology.observations.dimming import FLAGS
    with np.load(V1_SUMMARY) as z:
        d = {k: z[k] for k in z.files}
    clear, mirror = d["flag"] == FLAGS["clear"], d["mirror"] == FLAGS["clear"]
    fmt = lambda n: f"{int(n):,}".replace(",", r"\,")       # noqa: E731
    bright = d["G"] < 11
    nums = {"dpvStars": fmt(clear.size), "dpvClear": fmt(clear.sum()), "dpvMirrorClear": fmt(mirror.sum()),
            "dpvCandidate": fmt((d["flag"] == FLAGS["candidate"]).sum()),
            "dpvMirrorCandidate": fmt((d["mirror"] == FLAGS["candidate"]).sum()),
            "dpvClearRate": f"{1e4 * clear.mean():.1f}", "dpvMirrorRate": f"{1e4 * mirror.mean():.1f}",
            "dpvMirrorBright": f"{1e4 * mirror[bright].mean():.0f}", "dpvMirrorFaint": f"{1e4 * mirror[~bright].mean():.0f}",
            "dpvClearBright": f"{1e4 * clear[bright].mean():.0f}", "dpvClearFaint": f"{1e4 * clear[~bright].mean():.0f}",
            "dpvDepthClear": f"{-1e3 * np.median(d['deepest'][clear]):.0f}",
            "dpvDepthAll": f"{-1e3 * np.nanmedian(d['deepest']):.0f}",
            "dpvColourClear": f"{np.nanmedian(d['bp_rp'][clear]):.2f}", "dpvColourAll": f"{np.nanmedian(d['bp_rp']):.2f}",
            "dpvLowClear": str(int(np.median(d["n_low"][clear]))), "dpvHighMirror": str(int(np.median(d["n_high"][mirror])))}
    gp = {int(r["source_id"]): r for r in csv.DictReader(open(GP_TABLE))}
    rows = [r for r in pilot_flags() if r["pilot"] == "dr4-grid-pilot-v0" and r["source_id"] in gp]
    gp_dimming = {sid for sid, r in gp.items() if int(r["dips"]) >= 3}
    flagged = {r["source_id"] for r in rows if r["flag"] != FLAGS["none"]}
    nums.update({"dpvGridStars": str(len(rows)), "dpvGridFlagged": str(len(flagged)),
                 "dpvGridFlaggedGP": str(len(flagged & gp_dimming)), "dpvGridGPDips": str(len(gp_dimming)),
                 "dpvGridMirror": str(sum(r["mirror"] != FLAGS["none"] for r in rows)),
                 "dpvGridMirrorRises": str(sum(r["mirror"] != FLAGS["none"] and int(gp[r["source_id"]]["rises"]) >= 3
                                               for r in rows))})
    print(nums)
    if write:
        support.replace_numbers("dpv", nums)
    return nums


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "v1":
        v1_numbers()
    else:
        main()
