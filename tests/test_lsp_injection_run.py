"""Study 78's run (``tasks.lsp_injection``): the run validates; the mocks are listed in a fixed order with every arm;
every mock carries its LSP's truth; and (slow) a tiny synthetic input goes through both stages, every start's optimum
stored and the model with the LSP never worse than the template alone (it contains it)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.tasks import lsp_injection as li
from gaia_asteroseismology.tasks import run_index, validate_run

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), STUDIES / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_input(path: Path) -> Path:
    """Two Kepler stars at one sky position (with N), one OGLE star, one donor per star."""
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(0, 2000, 60))
    tk = t[t - t.min() <= 1500]
    nu = np.array([0.04, 0.08])
    terms = [np.array([[0.01, v, 10.0], [0.004, v * 1.2, 10.0]]) for v in nu]
    out = {"sets": np.array(["b70"]), "kic": np.array([1, 2]), "numax_yu": nu * li.MICROHERTZ_PER_DAY,
           "t_b70": t, "tk_b70": tk, "k_b70": 0.01 * np.sin(2 * np.pi * nu[:, None] * tk[None, :]),
           "has_N": np.array([True, True]), "nu_N": nu, "terms_N": np.concatenate(terms),
           "start_N": np.array([0, 2]), "count_N": np.array([2, 2]), "osc_rms": np.array([0.011, 0.011]),
           "lsp_period": np.array([[800.0], [500.0]]), "lsp_sigma": np.array([[0.01], [0.02]]),
           "lsp_q": np.array([[5.0], [5.0]]), "ogle_t": t,
           "ogle_flux": (0.01 * np.sin(2 * np.pi * 0.05 * t) + 0.02 * np.sin(2 * np.pi * t / 700))[None, None, :],
           "ogle_nu": np.array([0.05]), "ogle_osc_rms": np.array([0.007]), "ogle_lsp_sigma": np.array([0.014]),
           "ogle_lsp_period": np.array([700.0]), "ogle_lsp_q": np.array([10.0]), "ogle_id": np.array(["x"])}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return path


def test_the_run_validates():
    study = load("78_lsp_injection.py")
    validate_run(study.run())
    validate_run(study.run(local=True, root="/tmp/x"))


def test_the_mocks_are_listed_in_a_fixed_order_with_every_arm(tmp_path):
    inp = li.load_input(tiny_input(tmp_path / "m.npz"))
    m = li.mocks(inp, ["b70"], [0.004], 1)
    assert m == li.mocks(inp, ["b70"], [0.004], 1)
    assert [k for k, *_ in m] == [0, 0, 1, 1, 2]


@pytest.mark.parametrize("kind", [0, 1, 2])
def test_every_mock_carries_its_lsp_truth(tmp_path, kind):
    inp = li.load_input(tiny_input(tmp_path / "m.npz"))
    t, y, sig, truth = li.make_mock(inp, kind, 0, "lmc" if kind == 2 else "b70", 0.004, 0, 5)
    assert y.shape == t.shape == sig.shape and np.all(np.isfinite(truth))
    assert truth[1] == pytest.approx(1 / (700.0 if kind == 2 else 800.0))


@pytest.mark.slow
def test_a_tiny_input_goes_through_both_stages(tmp_path):
    root = tmp_path / "results"
    study = load("78_lsp_injection.py")
    tiny_input(root / study.REMOTE_INPUT)
    run = study.run(local=True, root=str(root))
    for i in range(2):
        run_index(run, "fits", i, root / study.NAME, force=True)
    run_index(run, "summary", 0, root / study.NAME, force=True)
    z = np.load(root / study.NAME / "summary" / "results.npz")
    assert z["kind"].size == 4
    assert z["lsp_all_nu"].shape == (4, 2 * len(li.LSP_STARTS)) and np.all(np.isfinite(z["lsp_lognu"]))
    assert np.all(z["lsp_nll"] <= z["template_nll"] + 1e-3)


def test_the_free_background_model_fits_and_stores_its_amplitudes(tmp_path):
    """Study 98's models (``--models lsp,lsp_bg,lsp_bgk``): every mock fitted by all three, the backgrounds'
    amplitudes stored within their bounds, the two profiles giving different fits, and an unknown model refused."""
    from gaia_asteroseismology.tasks.runner import execute
    path = tiny_input(tmp_path / "mocks.npz")
    execute("lsp-injection", run="r", stage="fits", index=0, count=1, output_root=tmp_path / "run",
            options={"mocks_file": str(path), "models": "lsp,lsp_bg,lsp_bgk", "sigmas": "0.004", "realizations": 1,
                     "n_starts": 2, "limit": 2, "prior": "t1-v1"})
    z = np.load(tmp_path / "run" / "fits" / "rows_000.npz")
    assert z["kind"].size == 2 and np.all(np.isfinite(z["lsp_nll"]))
    for m in ("lsp_bg", "lsp_bgk"):                           # Harvey's background and Karoff's
        assert np.all(np.isfinite(z[f"{m}_nll"]))
        for k in (f"{m}_bg_gran", f"{m}_bg_env"):
            assert np.all((z[k] >= li.BG_BOUNDS[0] - 1e-9) & (z[k] <= li.BG_BOUNDS[1] + 1e-9))
    assert not np.allclose(z["lsp_bg_nll"], z["lsp_bgk_nll"])               # the two profiles differ
    assert z["lsp_bg_all_nu"].shape == (2, 2 * len(li.LSP_STARTS))
    with pytest.raises(ValueError):
        execute("lsp-injection", run="r", stage="bad", index=0, count=1, output_root=tmp_path / "run",
                options={"mocks_file": str(path), "models": "lsp,nope", "limit": 1})


def test_a_task_stopped_after_one_mock_resumes_from_its_partial_file(tmp_path, monkeypatch):
    """Study 98's fix after its time limits: the rows are saved after every mock, a rerun skips the mocks already
    fitted, the final file is the same as an uninterrupted run's, and the summary can take a partial shard."""
    from gaia_asteroseismology.tasks.runner import execute
    path = tiny_input(tmp_path / "mocks.npz")
    opts = {"prior": "t1-v1", "mocks_file": str(path), "models": "template,lsp", "sigmas": "0.004", "realizations": 1, "n_starts": 2,
            "limit": 2}
    execute("lsp-injection", run="r", stage="whole", index=0, count=1, output_root=tmp_path / "run", options=opts)
    real, calls = li.make_mock, []

    def stop_at_second(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise TimeoutError("the time limit")
        return real(*a, **k)
    monkeypatch.setattr(li, "make_mock", stop_at_second)
    with pytest.raises(TimeoutError):
        execute("lsp-injection", run="r", stage="fits", index=0, count=1, output_root=tmp_path / "run", options=opts)
    out = tmp_path / "run" / "fits"
    assert np.load(out / "rows_000.partial.npz")["kind"].size == 1 and not (out / "rows_000.npz").exists()
    execute("lsp-injection-summary", run="r", stage="summary", index=0, count=1, output_root=tmp_path / "run",
            options={"from_stage": "fits", "from_count": 1, "partial": True})
    assert np.load(tmp_path / "run" / "summary" / "results.npz")["kind"].size == 1
    monkeypatch.setattr(li, "make_mock", real)
    execute("lsp-injection", run="r", stage="fits", index=0, count=1, output_root=tmp_path / "run", options=opts)
    a, b = np.load(out / "rows_000.npz"), np.load(tmp_path / "run" / "whole" / "rows_000.npz")
    assert not (out / "rows_000.partial.npz").exists() and a["kind"].size == 2
    np.testing.assert_allclose(a["lsp_nll"], b["lsp_nll"])
