"""``pilot-select``'s table of every candidate (``candidates.npz``): each star whose excess scale was measured, the
``max_scale`` rejects included, with its cell and whether it was drawn; it agrees with ``pilot.npz`` and the summary's
counts (the campaign of ``test_dr4_campaign`` run through the pilot)."""
import json

import numpy as np
from test_dr4_campaign import project, run_campaign  # noqa: F401  (the fixture and the campaign's driver)


def test_the_pilot_writes_every_candidate(project, monkeypatch):  # noqa: F811
    out, _, _ = run_campaign(project, monkeypatch, through="pilot")
    summary = json.loads((out / "pilot" / "summary.json").read_text())
    c = dict(np.load(out / "pilot" / "candidates.npz"))
    p = dict(np.load(out / "pilot" / "pilot.npz"))
    assert set(c) == {"source_id", "G", "bp_rp", "n_g", "scale", "snr", "cell", "over_scale", "drawn"}
    assert c["over_scale"].sum() == summary["over_scale"]
    assert sorted(c["source_id"][c["drawn"]].tolist()) == sorted(p["source_id"].tolist())
    assert np.all(c["cell"][c["over_scale"]] == -1) and np.all(c["cell"][c["drawn"]] >= 0)
    eligible = np.bincount(c["cell"][c["cell"] >= 0], minlength=len(summary["eligible_per_cell"]))
    assert eligible.tolist() == summary["eligible_per_cell"]
    assert np.all(np.isfinite(c["G"])) and np.all(c["n_g"] >= 1)
