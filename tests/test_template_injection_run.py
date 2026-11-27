"""Study 77's run (``tasks.template_injection``): the run validates; the mocks' order is fixed and every kind appears;
a Kepler epoch with no point carries no information; and (slow) a tiny synthetic input goes through both stages, every
mock fitted by the three models, the model with s and c free never worse than the two it contains."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gaia_asteroseismology.tasks import run_index, validate_run
from gaia_asteroseismology.tasks import template_injection as ti

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), STUDIES / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_input(path: Path) -> Path:
    """Two stars, one sky position: a Kepler arm with a gap, N and T truths, P for the second star only."""
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 2000, 60))
    tk = t[t - t.min() <= 1500]
    nu = np.array([0.04, 0.08])                                       # d⁻¹
    flux = 0.01 * np.sin(2 * np.pi * nu[:, None] * tk[None, :])
    flux[0, :3] = np.nan                                              # a gap
    terms = {k: [np.array([[0.01, v, 10.0], [0.004, v * 1.2, 10.0]]) for v in nu] for k in ("N", "T")}
    terms["P"] = [np.zeros((0, 3)), np.array([[0.01, nu[1], 10.0]])]
    out = {"sets": np.array(["b70"]), "kic": np.array([1, 2]), "numax_yu": nu * ti.MICROHERTZ_PER_DAY,
           "e_numax_yu": np.array([0.01, 0.01]), "dnu_yu": np.array([0.1, 0.2]), "t_b70": t, "tk_b70": tk,
           "k_b70": flux}
    for k, tr in terms.items():
        out.update({f"has_{k}": np.array([x.shape[0] > 0 for x in tr]), f"nu_{k}": nu.copy(),
                    f"terms_{k}": np.concatenate(tr), f"start_{k}": np.cumsum([0] + [x.shape[0] for x in tr])[:-1],
                    f"count_{k}": np.array([x.shape[0] for x in tr])})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return path


def test_the_run_validates():
    study = load("77_template_injection.py")
    validate_run(study.run())
    validate_run(study.run(local=True, root="/tmp/x"))


def test_the_mocks_are_listed_in_a_fixed_order_with_every_kind(tmp_path):
    inp = ti.load_input(tiny_input(tmp_path / "m.npz"))
    m = ti.mocks(inp, [0.001, 0.004], 2)
    assert m == ti.mocks(inp, [0.001, 0.004], 2)
    kinds = {k for k, *_ in m}
    assert kinds == {0, 1, 2, 3} and len(m) == (2 + 2 + 1 + 2) * 2 * 2


def test_a_kepler_epoch_without_a_point_carries_no_information(tmp_path):
    inp = ti.load_input(tiny_input(tmp_path / "m.npz"))
    t, y, sig, truth = ti.make_mock(inp, "kepler", 0, "b70", 0.004, 3)
    assert np.all(sig[:3] == ti.MASKED) and np.all(y[:3] == 0) and np.all(sig[3:] == 0.004) and np.isnan(truth)


@pytest.mark.slow
def test_a_tiny_input_goes_through_both_stages(tmp_path):
    root = tmp_path / "results"
    study = load("77_template_injection.py")
    tiny_input(root / study.REMOTE_INPUT)
    run = study.run(local=True, root=str(root))
    for i in range(2):
        run_index(run, "fits", i, root / study.NAME, force=True)
    run_index(run, "summary", 0, root / study.NAME, force=True)
    z = np.load(root / study.NAME / "summary" / "results.npz")
    assert z["kind"].size == 4
    for m in ti.MODELS:
        assert np.all(np.isfinite(z[f"{m}_lognu"])) and np.all(z[f"{m}_starts_ok"] >= 1)
    assert np.all(z["free_nll"] <= np.minimum(z["one_nll"], z["template_nll"]) + 1e-3)
