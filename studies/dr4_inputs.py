"""
Which inputs a DR4 run reads: one place for the thermometer, the instrument, the clean list, the network and the prior
(PLAN T1.28, R2; design ``design/single_source_of_truth.md``).

Every input is a run's output, named by the run and a path inside it (``ref``: ``"<run>/<path>"``, the form the tasks'
options take, relative to the results root). The named versions are listed once here (``THERMOMETERS``,
``INSTRUMENTS``, ``HEADS``, ``CLEAN``); ``CURRENT`` says which of them a new run reads; ``RUNS`` freezes the set each
run already planned or made read, so that planning it again reproduces it. A study reads a run's inputs with
``inputs_of(name)``: the run's frozen set if it has one, else ``CURRENT``.

Readers that put two runs' outputs side by side check that they read the same inputs (``check_same``, on the stage
files' recorded ``attrs``): a difference raises, naming it, unless the comparison states it on purpose (``allow``).
2026-12-04's audit (A1) found the network pilot scored against a grid fitted with another instrument, unflagged.

To move to a new input: add it to its table, point ``CURRENT`` at it, and freeze the runs already made on the old one in
``RUNS`` (with the date). Never edit a frozen set: plan a new run instead.
"""
from __future__ import annotations

THERMO = "thermo-summary/thermometer.npz"


def ref(run: str, path: str) -> str:
    """An input as the tasks take it: ``<run>/<path>`` under the results root."""
    return f"{run}/{path}"


THERMOMETERS = {                       # the thermometer's versions (study 83; the DR4 book's thermometer chapter)
    "v1": ref("dr4-thermometer-v1", THERMO),
    "v2": ref("dr4-thermometer-v2", THERMO),
    "v3": ref("dr4-thermometer-v3", THERMO),
    "v4": ref("dr4-thermometer-v4", THERMO),
    "v5": ref("dr4-thermometer-v5", THERMO),           # labels' luminosity, extinction from E(B−V) (2026-12-04)
}
INSTRUMENTS = {                        # the instrument files (instrument-fit and its refinements)
    "bright-v0": ref("dr4-bright-grid-v0", "instrument/instrument.npz"),          # the quiet stars' fit (whole sky)
    "giants-v1": ref("dr4-instrument-giants-v1", "instrument/instrument.npz"),    # + the giants' floor (study 124)
    "giants-v2": ref("dr4-instrument-giants-v2", "instrument/instrument.npz"),    # v5's 1-day drift and the giants'
                                                    # noise curves with the sky term (T1.35 (2) (a), (b); not yet read)
}
HEADS = {                              # the networks
    "template-v0": ref("template-head-lsp-gband-v0", "train/model_00.eqx"),       # study 62's, the rehearsal's route
    "dr4-v0-unguided": ref("network-dr4-v0", "unguided/model_00.eqx"),           # study 119's, 500k steps
    "pop-seven-d-v1": ref("network-variants-v1", "pop-seven-d/model_00.eqx"),    # study 95 v1's conditioned network
    "dr4-v1": ref("network-dr4-v1", "one-a/model_00.eqx"),   # study 119 v1, conditioned; one-b exports in one-a/
}
CLEAN = {                              # the cleaned light curves
    "npe-pilot-v0": ref("dr4-npe-pilot-v0", "clean-list"),   # the widened common windows (register C7)
    "window-v0": ref("dr4-clean-window-v0", "clean-list"),   # + each row's AF window field (A10; 2026-12-10;
                                                             # CURRENT once its read passes)
}
QUALITY = {                            # the per-star quality flags (stars.quality_flags; study 129)
    "t1-v0": ref("dr4-quality-flags-v0", "flags/quality.npz"),   # no colour, A0 unconstrained, blends (2026-12-06);
                                                                  # ran before the orbit merge: no resolved pairs
    "t1-v1": ref("dr4-quality-flags-v1", "flags/quality.npz"),   # v0 with DR4's resolved pairs (2026-12-06)
    "t1-v2": ref("dr4-quality-flags-v2", "flags/quality.npz"),   # v1 with DR4's RV method (2026-12-06)
}
NOISE = {                              # the one noise model's θ by G bin (star-stage --noise-table; noise_table)
    "star-v3": ",".join([ref("dr4-noise-v5-star-v3", "star-fit"),       # the per-star fit v3 (2026-12-11),
                         ref("dr4-noise-v5-star-v3-r1", "star-fit")]),  # bins 6 and 9 from its rerun
}
NOISE_DRIFTS = {                       # the drift each table's θ was fitted around (star-stage --noise-drift)
    "star-v3": ref("dr4-quiet-refit-v2", "unflagged/instrument.npz"),
}
PRIORS = ("t1-v1", "t1-dr4")           # names in stars.seismic_prior

CURRENT = {                            # what a new run reads (2026-12-05)
    "thermometer": THERMOMETERS["v5"],
    "instrument": INSTRUMENTS["giants-v1"],          # a T1 giant's stage: the floor at least its measured white noise
    "base_instrument": INSTRUMENTS["bright-v0"],     # the quiet stars' instrument (short-lag pairs, the floor's base)
    "clean": CLEAN["npe-pilot-v0"],
    "head": HEADS["dr4-v0-unguided"],
    "prior": "t1-dr4",
    "quality": QUALITY["t1-v2"],                     # the law leaves out stars flagged for it (2026-12-06)
    "noise_table": NOISE["star-v3"],                 # the one noise model, adopted 2026-12-11 ("Adopt v3")
    "noise_drift": NOISE_DRIFTS["star-v3"],
}

RUNS = {                               # the sets frozen with runs already planned or made (never edited)
    # study 124
    "dr4-short-lag-v0": {"clean": CLEAN["npe-pilot-v0"], "thermometer": THERMOMETERS["v4"],
                         "base_instrument": INSTRUMENTS["bright-v0"]},
    "dr4-short-lag-luminosity-v0": {"thermometer": THERMOMETERS["v5"]},
    "dr4-short-lag-latitude-v0": {"thermometer": THERMOMETERS["v5"]},
    "dr4-short-lag-v1": {"clean": CLEAN["npe-pilot-v0"], "thermometer": THERMOMETERS["v5"],          # 2026-12-05:
                         "base_instrument": INSTRUMENTS["bright-v0"]},   # submitted on the old code, cancelled
    "dr4-short-lag-v2": {"clean": CLEAN["npe-pilot-v0"], "thermometer": THERMOMETERS["v5"],          # 2026-12-05
                         "base_instrument": INSTRUMENTS["bright-v0"]},
    # study 129
    "dr4-binarity-labels-v0": {"thermometer": THERMOMETERS["v5"]},                                   # 2026-12-05
    # study 125
    "dr4-dip-flags-v0": {"clean": CLEAN["npe-pilot-v0"], "thermometer": THERMOMETERS["v5"]},
    # study 83
    "dr4-npe-pilot-v1": {"head": HEADS["dr4-v0-unguided"], "instrument": INSTRUMENTS["giants-v1"],
                         "thermometer": THERMOMETERS["v5"], "prior": "t1-dr4"},
    "dr4-grid-pilot-v0": {"instrument": INSTRUMENTS["bright-v0"], "thermometer": THERMOMETERS["v3"],
                          "clean": CLEAN["npe-pilot-v0"], "prior": "t1-dr4"},
    "dr4-npe-pilot-v0": {"instrument": INSTRUMENTS["bright-v0"], "head": HEADS["template-v0"],
                         "thermometer": THERMOMETERS["v2"]},
    "dr4-bright-grid-v0": {"thermometer": THERMOMETERS["v1"]},          # the pilot's selection only
    "dr4-bright-grid-v1": {"instrument": INSTRUMENTS["bright-v0"], "thermometer": THERMOMETERS["v2"]},
    # study 84: planned, not run, so on the current thermometer (2026-12-05, R2; they had read v2 and v4, audit A2)
    "dr4-law-v0": {"stars": "dr4-bright-grid-v0/merge/stars.h5"},
    "dr4-law-v1": {"stars": "dr4-grid-pilot-v0/merge/stars.h5"},
    # study 115: planned, not run; its base stage's instrument and its own network kept, the thermometer current
    "em-dr4-v0": {"stars": "dr4-npe-pilot-v0/merge1/stars.h5", "instrument": INSTRUMENTS["bright-v0"],
                  "head": HEADS["pop-seven-d-v1"]},
    "em-dr4-v1": {"head": HEADS["dr4-v1"], "instrument": INSTRUMENTS["giants-v1"], "thermometer": THERMOMETERS["v5"],
                  "prior": "t1-dr4", "quality": QUALITY["t1-v2"]},                                   # 2026-12-06
}


def inputs_of(name: str) -> dict:
    """The inputs run ``name`` reads: its frozen set over ``CURRENT`` (keys it does not freeze are the current ones)."""
    return {**CURRENT, **RUNS.get(name, {})}


RECORDED = ("prior", "instrument", "thermometer", "head", "common_windows",
            "instrument_windows", "noise_table", "noise_drift")    # what stage files record in their attrs (the
                                                                  # windows: T1.28 R5; the noise: 2026-12-11)


def check_same(a: dict, b: dict, keys=RECORDED, allow=(), what: str = "") -> list[str]:
    """Refuse to compare two stage files whose recorded inputs differ (``attrs``; a key missing from either is not
    compared). Raises ``ValueError`` naming each difference outside ``allow``; returns the allowed differences, so the
    caller can state them."""
    def norm(v):
        return v.decode() if isinstance(v, bytes) else str(v)
    diff = [(k, norm(a[k]), norm(b[k])) for k in keys if k in a and k in b and norm(a[k]) != norm(b[k])]
    bad = [d for d in diff if d[0] not in allow]
    if bad:
        raise ValueError(f"{what or 'the two files'} read different inputs: "
                         + "; ".join(f"{k}: {x} against {y}" for k, x, y in bad))
    return [f"{k}: {x} against {y}" for k, x, y in diff]
