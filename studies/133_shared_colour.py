"""
Study 133: a calibration term shared by all stars and linear in colour (PLAN T1.35; Alexandre, 2026-12-11: "Shared
across stars", then "Yes, build it").

v5 of the per-star fit (``dr4-noise-v5-star-v5``, study 124) found the weeks term's amplitude rising with colour,
γ = 1.3–1.9 per mag of BP − RP from G 9.5 to 13 and ~1 above, and no term that takes the excess at 0.3–3 d at G 10.8–12.
The giants are redder than every quiet star (BP − RP 1.3–2.4 for the Kepler/TESS giants; the quiet stars stop at 1.8),
so a colour-dependent noise term fitted per star could not be carried to them. A first look on the laptop
(2026-12-11, runbook) asked instead whether the colour dependence is **shared**: per day and field, the quiet stars'
residuals regressed on their colour (``star_inference.shared_colour``),

    r_k = m_{f,b} + δ_{f,b} (c_k − c̄_{f,b}) + e_k.

Two random halves of 131 043 stars at G 11.25–12.85 agreed on δ to a correlation of 0.93; shuffled colours gave
nothing; δ's rms is 0.43–0.53 ppt per mag, its variance 3–4 times larger in field 2 than in field 1, its memory ~2 d
(nothing below a day), and one curve serves every G from 9.5 to 13.5. If so, the term is the instrument's, measured
on the quiet stars to ~0.05 ppt per mag a day, and subtracted from every star (giants included) instead of fitted:

    y → y − δ_{f,b} (c − c̄_{f,b}).

**Stages** (``run``):

================  ======================  =================================================================
stage             task                    what it does
================  ======================  =================================================================
table             shared-colour-table     δ per field and day from the quiet stars (G 9.5–13.5, BP − RP
                                          0.4–1.8); checks: two halves of the stars, the shape in colour,
                                          the G ranges, the memory
star-fit          noise-v5-star-fit       v3's per-star fit (its stars, bins, cuts, start) on the epochs
                  --shared-colour         with the table's term subtracted, judged on the held-out half
star-fit-colour   the same, --arms        the same with v5's colour arm: does γ return to 1?
                  colour
giants            shared-colour-giants    the giants' response κ to the term in classes of BP − RP up to 4
                                          (16 batches of the cleaned list, ~180 000 stars, and the three
                                          pilots): a straight line carries to their colours if κ ≈ 1
================  ======================  =================================================================

**Go/no-go** (fixed before the cluster run; (4) written after the laptop's preview below):
1. The table: the halves agree (correlation ≥ 0.8 in field 2 and ≥ 0.5 in field 1), and so do the G ranges (≥ 0.7
   in field 2): one term, the instrument's. Read, no bar: its shape in colour (each class's offset per unit δ against
   a straight line's).
2. The per-star fit on the subtracted epochs: the colour arm's γ moves towards 1 (|γ − 1| at most half v5's in ≥ 6
   of bins 0–7) → the weeks term's colour slope was this term; it does not → a second, per-star colour effect.
3. The per-star fit: held-out var z at 0.3–3 d and G 10.8–12 within 1 ± 0.1 (v3: 1.05–1.22) → the day-scale excess
   was this term; the PIT (KS below its 5 % critical value or 0.03) and w under 5 % read beside v3's.
4. The giants: κ within 1 ± 0.2 (or 2 jackknife errors) in every class with ≥ 100 giants → the term subtracts from
   the giants as measured. κ significantly below 1 but positive, as the preview suggests → the term subtracts as
   κ(c) δ (c − c̄), κ(c) read from this stage per class (the shape of the instrument's colour response past 1.8);
   κ consistent with 0 past 1.8 → it does not carry, and the giants' colours need their own calibration.

Go on 1 and 4: the table (with κ(c) if needed) joins ``dr4_inputs`` and its term is subtracted in the stage
(``star_data``), the stream and the ladder. On 2 and 3 the noise table is refitted on the subtracted epochs.

**Laptop timing (2026-12-11, the table task on the real file):** 298 359 stars, 24.6 M epochs, 8 s, 6.0 GB. Its
checks already: halves 0.90 (field 1) and 0.97 (field 2); G ranges 0.51–0.81 (field 1) and 0.83–0.92 (field 2);
the shared variance 0.08 and 0.27 ppt²/mag², halved by ~1.5 d, gone by 4 d; the shape in colour straight to
BP − RP 1.4 and flatter above (0.59–0.61 per unit δ at 1.6–1.8, a straight line's 0.8): so the giants' κ (4) is
the test that matters.

**Laptop preview of the giants (2026-12-11, the giants task on two local batches of ``dr4-clean-window-v0``,
19 752 stars):** κ = 0.83 ± 0.07 at BP − RP 1.4–1.8, 0.67 ± 0.17 at 1.8–2.2, 0.85 ± 0.32 at 2.2–2.6 (bluer and redder
classes too noisy). The giants carry the term, at a little under a straight line's value, like the red quiet stars.
The three pilots' 1 410 giants agree within their errors (0.88–1.36 ± 0.25–0.36). With the colourless mean pooled
over G the giants' response to it came out −1.6 ± 0.5: the colourless part changes with G (the drift's), so the table
keeps it per G range and each giant takes its own range's (``mean_by_g``); its response is then ~0 (0.02–0.07
± 0.13–0.44), unexplained: the quiet stars' colourless mean does not appear in the giants. Each batch reads in 7 s
at 1.1 GB.

**The run** (``shared-colour-v0``): 4 genx jobs, 22 tasks of 1 core:
- ``table``: 1 task, 12 GB, 30 min (the laptop: 8 s, 6.0 GB);
- ``star-fit`` and ``star-fit-colour``: 10 tasks each, 6 GB, v5's ``V5_FIT_TIME`` (v3's tasks: 2–10 min), after
  ``table``;
- ``giants``: 1 task, 8 GB, 30 min, after ``table`` (19 files at ~7 s each).
Worst ~21 core-hours; at most 22 tasks at once. Ceph: 1 npz of ~0.2 MB, 22 JSON (~1.5 MB each for the fits). Needs on
ceph: ``dr4-quiet-window-v1/quiet-epochs/epochs.npz``, v3's inputs and fits (``dr4-noise-v5-star-v3{,-r1}``),
``dr4-npe-pilot-v0/clean-list/clean_0000–0015.h5`` and the three pilots' ``pilot/pilot.h5``.

Usage:

    gaia-seismo-jobs plan studies/133_shared_colour.py --machine rusty
    gaia-seismo-jobs submit shared-colour-v0 --context --resources

Reference: the model and the code (notes/model), Chapter B3, "The instrument level"; the DR4 book (notes/dr4_book);
PLAN T1.35 (2).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_support as support  # noqa: E402,F401

_spec = importlib.util.spec_from_file_location("white_noise", Path(__file__).resolve().parent /
                                               "124_giants_white_noise.py")
white_noise = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(white_noise)

NAME = "shared-colour-v0"
EPOCHS = "dr4-quiet-window-v1/quiet-epochs/epochs.npz"
GIANT_BATCHES = 16                     # of the cleaned list's 256 (~11 000 stars each)
GIANTS = ",".join([*(f"dr4-npe-pilot-v0/clean-list/clean_{k:04d}.h5" for k in range(GIANT_BATCHES)),
                   "dr4-npe-pilot-v0/pilot/pilot.h5", "dr4-grid-pilot-v0/pilot/pilot.h5",
                   "kepler-tess-calibration-v1/pilot/pilot.h5"])
TABLE = f"{NAME}/table/shared_colour.npz"
GENX = {"partition": "genx", "cpus_per_task": 1}
TABLE_RESOURCES = {**GENX, "mem": "12G", "time": "00:30:00"}
GIANTS_RESOURCES = {**GENX, "mem": "8G", "time": "00:30:00"}
BINS = 10


def run(local: bool = False):
    """The table, the two refits on the subtracted epochs, and the giants' check (module docstring)."""
    from gaia_asteroseismology.tasks import Run, Stage
    v5 = {st.name: st for st in white_noise.noise_v5_star_v5_run(local).stages}["star-fit"]
    fit = {k: v for k, v in v5.config.items() if k not in ("arms", "scan_law", "start_arm")}
    fit["shared_colour"] = TABLE
    res = lambda r: {} if local else r    # noqa: E731
    return Run(NAME, (
        Stage("table", "shared-colour-table", {"epochs": EPOCHS}, 1, res(TABLE_RESOURCES)),
        Stage("star-fit", "noise-v5-star-fit", fit, BINS, res(v5.resources), ("table",)),
        Stage("star-fit-colour", "noise-v5-star-fit", {**fit, "arms": "colour"}, BINS, res(v5.resources), ("table",)),
        Stage("giants", "shared-colour-giants", {"table": TABLE, "lightcurves": GIANTS}, 1, res(GIANTS_RESOURCES),
              ("table",))),
        description="Study 133: a calibration term shared by all stars, linear in colour")


if __name__ == "__main__":
    print(__doc__)
