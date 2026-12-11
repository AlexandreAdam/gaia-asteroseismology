"""The DR4 campaign end to end on simulated DR4 (studies 82, 83; ``tasks.dr4_campaign``): the list's DR4 rows and the quiet
stars as study 81 leaves them, the identities and the pre-cut (``dr4-list``), the epochs fetched in parts from a fake
DataLink, then the campaign's stages as the cluster runs them (``run_index``), up to the pilot (fast) and through the
stage and the merge (slow). Also: T1's G range kept equal in ``stars.star_list``; a fetch in parts writes the batches
one fetch writes."""
import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.observations import gaia_archive as archive

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def study(name):
    spec = importlib.util.spec_from_file_location(name.split("_")[0], STUDIES / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_pre_cut_uses_t1s_g_range():
    from gaia_asteroseismology.stars.star_list import precut_dr4
    src = {"phot_g_mean_mag": np.array([7.9, 8.5, 12.9, 13.1, 10.0]), "parallax": np.array([0.2, 0.2, 0.2, 0.2, 5.0]),
           "parallax_error": np.full(5, 0.02)}
    keep, reasons, _ = precut_dr4(src, np.zeros(5), 0.0)
    assert keep.tolist() == [False, True, True, False, False]                 # the last: a dwarf at 200 pc
    assert reasons == {"outside_g": 2, "too_faint": 1, "kept": 2}
    with pytest.raises(ValueError, match="zero point"):
        precut_dr4(src, np.zeros(5), float("nan"))


def test_the_pilot_cells_are_epochs_by_snr_epoch_major():
    from gaia_asteroseismology.tasks.dr4_campaign import (
        CELL_COUNTS,
        EPOCH_STRATA,
        STRATA,
        pilot_cells,
    )
    edges = [float(x) for x in STRATA.split(",")]
    e_edges = [float(x) for x in EPOCH_STRATA.split(",")]
    snr = np.array([0.05, 0.05, 0.05, 5.0, 0.2, -1.0])
    n_g = np.array([40, 60, 120, 120, 54, 70])
    assert pilot_cells(snr, n_g, edges, e_edges).tolist() == [0, 5, 10, 14, 1, -1]
    counts = [int(x) for x in CELL_COUNTS.split(",")]
    assert len(counts) == 15 and sum(counts) == 2000 and counts[10] > counts[0]      # the rich oversampled


def test_a_fetch_in_parts_writes_the_batches_one_fetch_writes(tmp_path, monkeypatch):
    ids = np.arange(1, 11, dtype=np.int64) * archive.LEVEL3

    def load(q):
        return f"product of {list(map(int, q))}".encode()

    monkeypatch.setattr(archive, "_checked_sources", lambda product, asked: asked)    # no tables in this fake
    one = archive.fetch_raw_epochs(ids, tmp_path / "one", per_call=2, per_file=3, load=load, wait=0)
    for part in range(2):
        archive.fetch_raw_epochs(ids, tmp_path / "two", per_call=2, per_file=3, load=load, wait=0, part=part, parts=2)
    assert [p.name for p in one] == [f"batch_{k:04d}.zip" for k in range(4)]
    for p in one:
        with zipfile.ZipFile(p) as a, zipfile.ZipFile(tmp_path / "two" / p.name) as b:
            assert a.namelist() == b.namelist()
            assert [a.read(n) for n in a.namelist() if n != "manifest.json"] == \
                [b.read(n) for n in b.namelist() if n != "manifest.json"]
    with pytest.raises(ValueError, match="part"):
        archive.fetch_raw_epochs(ids, tmp_path / "x", part=2, parts=2)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A project folder as on ceph after study 81: the list (DR3), its DR4 rows, the quiet stars, the scan law; and the
    epochs' fake DataLink."""
    from astropy.table import Table, vstack
    from test_quiet_epochs_run import simulated_quiet_survey

    from gaia_asteroseismology.amortized.stream import challenge_config, stream_rng
    from gaia_asteroseismology.observations.scan_law import ScanLaw
    from gaia_asteroseismology.simulation.dr4_files import (
        commanded_scan_law_columns,
        dr4_epoch_columns,
        gaia_source_columns,
    )
    from gaia_asteroseismology.simulation.epoch_library import build_epoch_library
    from gaia_asteroseismology.simulation.nominal_scanning_law import NominalScanningLaw
    from gaia_asteroseismology.simulation.template_prior import TemplatePrior
    from gaia_asteroseismology.validation.self_challenge import draw_challenge
    root = tmp_path_factory.mktemp("project")
    lib = build_epoch_library(200, np.random.default_rng(0), split_seed=2026)
    ch = draw_challenge(challenge_config(12, library=lib, split="validation", prior=TemplatePrior(shape_range=(0.0, 0.0))),
                        stream_rng(1, "validation", 0))
    giants = Table({k: np.asarray(v) for k, v in dr4_epoch_columns({k: np.asarray(v) for k, v in ch.rows.items()},
                                                                   np.random.default_rng(1)).items()})
    gaia = {k: np.asarray(v) for k, v in gaia_source_columns(ch.sources).items()}
    n = gaia["source_id"].size
    gaia.update(parallax=np.full(n, 0.2), parallax_error=np.full(n, 0.02), l=np.zeros(n), b=np.zeros(n))
    gaia["parallax"][0] = 20.0                                   # a dwarf the pre-cut drops
    rows = {**gaia, "dr3_source_id": gaia["source_id"].copy(), "probable_match": np.ones(n, bool),
            "angular_distance": np.ones(n), "magnitude_difference": np.zeros(n)}
    (root / "december-list-refine-v0" / "summary").mkdir(parents=True)
    np.savez(root / "december-list-refine-v0" / "summary" / "list.npz", source_id=gaia["source_id"], a0_sfd=np.zeros(n))
    tables = root / "data" / "dr4_tables"
    tables.mkdir(parents=True)
    np.savez(tables / "list_rows.npz", **rows)
    quiet_arrays, quiet_table, quiet = simulated_quiet_survey(400, np.random.default_rng(3))
    np.savez(tables / "quiet_sources.npz", **quiet)
    nsl = NominalScanningLaw()
    ScanLaw.from_table(commanded_scan_law_columns(nsl, nsl.t), every=1, release="simulated").write(tables / "scan_law.npz")
    table = vstack([giants, quiet_table])
    from test_quiet_epochs_run import zipped
    return {"root": root, "load": lambda q: zipped(table[np.isin(table["source_id"], q)]), "giants": gaia}


def run_campaign(project, monkeypatch, through: str):
    from gaia_asteroseismology.tasks.runner import run_index
    root = project["root"]
    s82, s83 = study("82_dr4_list"), study("83_dr4_campaign")
    monkeypatch.setattr(s82.support, "ROOT", root)
    run_index(s82.run(local=True), "list", 0, root / s82.NAME)
    for kind, parts in (("quiet", 2), ("list", 1)):
        for part in range(parts):
            s82.fetch_epochs(kind, part, parts, load=project["load"], wait=0)
    campaign = s83.run(local=True, root=str(root))
    assert [s.name for s in campaign.stages] == ["clean-list", "clean-quiet", "quiet", "instrument", "pilot", "stars",
                                                 "merge"]
    for stage in campaign.stages:
        if stage.name == "instrument":
            stage.config.update(min_stars=5, iterations=2, no_scale_check=True)   # 400 quiet stars, not 3 × 10⁵
        for i in range(stage.count):
            run_index(campaign, stage.name, i, root / s83.NAME)
        if stage.name == through:
            break
    return root / s83.NAME, s82, s83


def test_the_campaign_reaches_the_pilot(project, monkeypatch):
    out, s82, s83 = run_campaign(project, monkeypatch, through="pilot")
    root = project["root"]
    summary = json.loads((root / s82.NAME / "list" / "summary.json").read_text())
    assert summary["identified"] == 12 and summary["precut"]["too_faint"] == 1
    assert s83.batch_counts(root, "archive") == {"list": 1, "quiet": 1}                  # sized from the ids, not the estimates
    assert (out / "clean-list" / "clean_0000.h5").exists() and (out / "instrument" / "instrument.npz").exists()
    pilot = json.loads((out / "pilot" / "summary.json").read_text())
    assert pilot["pilot"] >= 1 and pilot["stars"] == summary["precut"]["kept"]
    from gaia_asteroseismology.observations.hdf5_files import read_lightcurves
    lcf = read_lightcurves(out / "pilot" / "pilot.h5")
    with np.load(out / "pilot" / "pilot.npz") as f:
        assert lcf.lightcurves.source_id.tolist() == f["source_id"].tolist()
    assert lcf.attrs["gaia_release"] == "DR4" and lcf.lightcurves.has_scan_angle
    # the pilot cut to T1's (ℓ, T_eff) box from the thermometer (decided 2026-12-02)
    from gaia_asteroseismology.stars.selection import T1
    from gaia_asteroseismology.tasks import get_task
    from gaia_asteroseismology.tasks.registry import TaskContext
    with np.load(out / "pilot" / "candidates.npz") as f:
        cand = np.asarray(f["source_id"], np.int64)
    assert cand.size >= 3
    status = np.zeros(cand.size, int)
    status[0] = 1                                                          # not fitted
    ell = np.full(cand.size, np.mean(T1.log_l))
    ell[1] = T1.log_l[1] + 0.5                                             # too luminous
    tau = np.log10(T1.hot_edge(ell) - 200.0)                              # on the branch, below the hot edge
    np.savez(out / "thermo.npz", source_id=cand, status=status, ell=ell, tau=tau)
    stage = next(st for st in s83.run(local=True, root=str(root)).stages if st.name == "pilot")
    ctx = TaskContext(s83.NAME, "pilot-box", 0, 1, out)
    get_task("pilot-select").function(ctx, **{**stage.config, "thermometer": str(out / "thermo.npz")})
    boxed = json.loads((out / "pilot-box" / "summary.json").read_text())
    assert boxed["no_thermometer"] == 1 and boxed["outside_box"] == 1
    with np.load(out / "pilot-box" / "pilot.npz") as f:
        assert not set(f["source_id"].tolist()) & {int(cand[0]), int(cand[1])}
    # the held-out lune (2026-12-03): its stars skipped before anything is measured, none in the pilot
    from gaia_asteroseismology.validation import held_out_sky
    lune_ids = {int(cand[2])} | set(cand[held_out_sky.held_out_by_sky(cand, "test")].tolist())   # the test's sky is small:
    monkeypatch.setattr(held_out_sky, "held_out_by_sky",                                       # one star put in the lune
                        lambda sid, region: np.isin(np.asarray(sid, np.int64), list(lune_ids)))
    ctx = TaskContext(s83.NAME, "pilot-lune", 0, 1, out)
    get_task("pilot-select").function(ctx, **{**stage.config, "thermometer": "", "hold_out_sky": "test"})
    lune = json.loads((out / "pilot-lune" / "summary.json").read_text())
    assert lune["held_out"] == len(lune_ids)
    with np.load(out / "pilot-lune" / "candidates.npz") as f:
        assert not set(f["source_id"].tolist()) & lune_ids
    # named stars (study 127): only those eligible, every eligible one taken, whatever the cells' counts
    named = [int(cand[0]), int(cand[1])]
    n_cells = (len(stage.config["strata"].split(",")) - 1) * (len(stage.config["epoch_strata"].split(",")) - 1)
    ctx = TaskContext(s83.NAME, "pilot-named", 0, 1, out)
    get_task("pilot-select").function(ctx, **{**stage.config, "thermometer": "", "hold_out_sky": "none",
                                              "cell_counts": ",".join(["0"] * n_cells),
                                              "source_ids": ",".join(map(str, named))})
    picked = json.loads((out / "pilot-named" / "summary.json").read_text())
    assert picked["listed"] == 2 and picked["not_listed"] == picked["stars"] - 2
    with np.load(out / "pilot-named" / "pilot.npz") as f:
        assert sorted(f["source_id"].tolist()) == sorted(named)


@pytest.mark.slow
def test_the_campaign_runs_the_pilots_stage(project, monkeypatch):
    out, _, _ = run_campaign(project, monkeypatch, through="merge")
    assert (out / "merge" / "stars.h5").exists()


def test_the_cluster_runs_plan_within_the_limits():
    s82, s83 = study("82_dr4_list"), study("83_dr4_campaign")
    campaign = s83.run(counts={"list": 1000, "quiet": 300}, source="archive")
    assert len(campaign.stages) <= 50 and sum(s.count for s in campaign.stages) <= 500
    for s in campaign.stages:
        if s.name not in ("stars", "rung1"):                    # the per-star stage and its rung: GPUs (P2)
            assert s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1
    stars = next(s for s in campaign.stages if s.name == "stars")
    assert stars.config["method"] == "npe-is" and stars.config["thermometer"].endswith("thermometer.npz")
    assert [s.name for s in campaign.stages][-2:] == ["rung1", "merge1"]
    assert s83.run(source="archive").stage("clean-list").config["n_batches"] == s83.ESTIMATES["list"] // s83.PER_FILE
    mirror = s83.run()                                          # the default: rusty's mirror (study 102)
    clean = mirror.stage("clean-list").config
    assert clean["sources"] == "dr4-mirror-late-v0/ap-merge/precut.npz" and clean["n_batches"] == 256
    assert clean["batches"] == "dr4-mirror-v0/extract/list" and mirror.stage("clean-list").count == 43
    assert sum(s.count for s in mirror.stages) <= 500
    assert mirror.stage("stars").config["blend_prior"] == mirror.stage("rung1").config["blend_prior"] == "fixed"
    assert all(s.config.get("sources", s.config.get("star_file", "")) in ("", s83.INPUTS["mirror"]["precut"],
                                                                            s83.INPUTS["mirror"]["quiet"])
               for s in mirror.stages if s.name in ("dust", "thermometer", "clean-quiet"))
    assert s82.run().stage("list").config["zero_point"] == s83.ZERO_POINT
    # the dust prior and the 2MASS match run ahead (dr4-early-v0) on the extraction's pre-cut file
    assert not {"dust", "dust-summary", "infrared"} & {s.name for s in mirror.stages}
    thermo = mirror.stage("thermometer").config
    assert thermo["dust"] == s83.DUST and thermo["match"] == s83.MATCH
    assert thermo["photometry"] == "dr4-new-sources-v0/bridge/photometry.npz"
    early = s83.early()
    assert early.name == s83.EARLY_NAME and [s.name for s in early.stages] == ["dust", "dust-summary", "infrared"]
    assert s83.DUST.startswith(f"{early.name}/dust-summary/") and s83.MATCH.startswith(f"{early.name}/infrared/")
    assert all(s.resources["partition"] == "genx" and s.resources["cpus_per_task"] == 1 for s in early.stages)
    assert early.stage("dust").config["star_file"] == "dr4-mirror-v0/merge/precut.npz"
    from gaia_asteroseismology.tasks import validate_run
    validate_run(early)


def test_the_first_look_runs_the_grid_on_the_bright_pilot(monkeypatch):
    """DR4_CAMPAIGN_STEP=bright (decided 2026-12-02; the middle S/N band added after sbc-v0): the pilot at S/N ≥ 1 in
    two bands, at most 150 a cell in six epoch × S/N cells, inside T1's band; the grid (no network, no rung 1) on 90
    A100 tasks of 4 h; the merge study 84 and the book read;
    the campaign's clean files, instrument and thermometer by path."""
    from gaia_asteroseismology.tasks import validate_run
    s83 = study("83_dr4_campaign")
    monkeypatch.setenv("DR4_CAMPAIGN_STEP", "bright")
    bright = s83.run()
    assert bright.name == s83.BRIGHT_NAME == "dr4-bright-grid-v0"
    assert [s.name for s in bright.stages] == ["instrument", "pilot", "stars", "merge"]
    pilot, stars = bright.stage("pilot").config, bright.stage("stars")
    assert pilot["strata"] == "1,3,1e9" and pilot["cell_counts"] == ",".join(["150"] * 6)
    assert pilot["epoch_strata"] == s83.PILOT_EPOCH_STRATA and pilot["thermometer"] == s83.dr4_inputs.THERMOMETERS["v1"] == "dr4-thermometer-v1/thermo-summary/thermometer.npz" and pilot["hold_out_sky"] == "test"
    assert pilot["clean"] == "dr4-campaign-v0/clean-list" and pilot["instrument"] == "dr4-bright-grid-v0/instrument/instrument.npz"
    assert stars.config["method"] == "grid" and stars.config["blend_prior"] == "fixed" and "head" not in stars.config
    assert stars.config["lightcurves"] == "dr4-bright-grid-v0/pilot/pilot.h5" and stars.config["task_minutes"] == 225.0
    assert stars.count == 90 and stars.resources["time"] == "04:00:00" and stars.resources["gres"] == "gpu:1"
    assert stars.resources["cpus_per_task"] == 1 and stars.depends_on == ("pilot",)
    assert bright.stage("merge").config == {"from_stage": "stars", "from_count": 90}
    validate_run(bright)
    s84 = study("84_dr4_law")
    assert s84.SOURCE["stars"] == "dr4-bright-grid-v0/merge/stars.h5" and s84.SOURCE["measurements"] == s83.dr4_inputs.CURRENT["thermometer"] == "dr4-thermometer-v5/thermo-summary/thermometer.npz"
    law = s84.run()                                       # the held-out lune is not scored until unveiled
    assert all(s.config.get("hold_out_sky") == "test" for s in law.stages if s.task == "population-fit")
    assert not any(s.task == "population-predictive" for s in law.stages)
    monkeypatch.setenv("DR4_LAW_UNVEIL", "1")
    assert {s.name for s in s84.run().stages if s.task == "population-predictive"} == {"predictive", "pred-contam"}
    monkeypatch.delenv("DR4_LAW_UNVEIL")
    monkeypatch.delenv("DR4_CAMPAIGN_STEP")
    assert s83.run().name == s83.NAME                     # the campaign itself unchanged


def test_the_bright_run_fits_the_instrument_again_first(monkeypatch):
    """The bright run's first stage (2026-12-03): the instrument on the campaign's quiet stars, the star-excess model on,
    the G bins split at 10.8 and 11.6; the pilot waits for it and reads it, as the grid does."""
    s83 = study("83_dr4_campaign")
    monkeypatch.setenv("DR4_CAMPAIGN_STEP", "bright")
    bright = s83.run()
    assert [s.name for s in bright.stages] == ["instrument", "pilot", "stars", "merge"]
    st = bright.stage("instrument")
    assert st.config["star_excess"] is True and st.config["epochs"] == "dr4-campaign-v0/quiet/epochs.npz"
    assert [float(x) for x in st.config["g_edges"].split(",")][4:6] == [10.8, 11.6]
    assert st.resources["partition"] == "genx" and st.resources["cpus_per_task"] == 1
    assert bright.stage("pilot").depends_on == ("instrument",)
    assert bright.stage("pilot").config["instrument"] == bright.stage("stars").config["instrument"] == s83.INSTRUMENT
    assert s83.INSTRUMENT == "dr4-bright-grid-v0/instrument/instrument.npz"


def test_the_thermometer_runs_again_without_gspphot_as_its_own_run(monkeypatch):
    """DR4_CAMPAIGN_STEP=thermometer (2026-12-02): the campaign's thermometer stage (same inputs, the campaign's
    inputs) after its own metallicity validation (v2, 2026-12-03), its summary and the book's slim copy, under
    dr4-thermometer-v2; the campaign unchanged."""
    from gaia_asteroseismology.tasks import validate_run
    s83 = study("83_dr4_campaign")
    monkeypatch.setenv("DR4_CAMPAIGN_STEP", "thermometer")
    v1 = s83.run()
    assert v1.name == s83.THERMO_NAME == "dr4-thermometer-v2"
    assert [s.name for s in v1.stages] == ["metallicity", "thermometer", "thermo-summary", "slim"]
    th = v1.stage("thermometer")
    assert th.count == 100 and th.depends_on == ("metallicity",) and th.resources["partition"] == "genx"
    assert th.config["metallicity"] == "dr4-thermometer-v2/metallicity/summary.json"
    assert th.config["photometry"] == "dr4-new-sources-v0/bridge/photometry.npz" and th.config["match"] == s83.MATCH
    assert v1.stage("slim").config["source"] == s83.THERMO_SUMMARY == "dr4-thermometer-v2/thermo-summary/thermometer.npz"
    validate_run(v1)
    monkeypatch.delenv("DR4_CAMPAIGN_STEP")
    campaign = s83.run()
    assert campaign.stage("thermometer").config == {**th.config, "metallicity": "dr4-campaign-v0/metallicity/summary.json"} and campaign.stage("thermometer").depends_on == ("metallicity",)


def test_the_window_reclean_repeats_the_campaigns_clean_list(monkeypatch):
    """DR4_CAMPAIGN_STEP=clean-window (2026-12-10, register A10): the list's clean files made again with the reader that
    keeps af_window, as the network pilot's clean-list (same batches, sources, scan law, split, resources), alone."""
    s83 = study("83_dr4_campaign")
    monkeypatch.setenv("DR4_CAMPAIGN_STEP", "clean-window")
    run = s83.run()
    assert run.name == s83.CLEAN_WINDOW == "dr4-clean-window-v0" and [s.name for s in run.stages] == ["clean-list"]
    old = s83.npe_pilot().stage("clean-list")
    new = run.stage("clean-list")
    assert new.config == old.config and new.count == old.count == 43 and new.resources == old.resources
    assert new.resources["partition"] == "genx" and new.resources["cpus_per_task"] == 1
    import dr4_inputs
    assert dr4_inputs.CLEAN["window-v0"] == f"{s83.CLEAN_WINDOW}/clean-list"
    assert dr4_inputs.CURRENT["clean"] == dr4_inputs.CLEAN["npe-pilot-v0"]     # moves only once the read passes
    from gaia_asteroseismology.tasks import validate_run
    validate_run(run)
