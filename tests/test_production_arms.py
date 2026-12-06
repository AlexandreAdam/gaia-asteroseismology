"""Production's route on the gold sample (tasks.production_arms): the G rows the head reads, and one star end to end
with a stand-in head."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gaia_asteroseismology.tasks.production_arms import HEAD_NAMES, g_rows, z_of_draws

TINY = {"prior": "t1-v1", "strata": "0,0.1,0.3,1,3,1e9", "stratum_counts": "1,1,1,1,1", "n_draw": 600, "refits": 0,
        "offsets_x": "0,0.1", "offsets_d": "0", "chunk": 1024, "head_draws": 64, "is_draws": "128", "lsp": True}


def _star(index=0):
    from gaia_asteroseismology.tasks.grid_refinement import select_stratified
    return select_stratified(index, [0, 0.1, 0.3, 1, 3, 1e9], (1, 1, 1, 1, 1), 600, 55, None, True, prior="t1-v1")


def test_the_head_reads_the_star_s_g_rows_alone():
    *_, token = _star()
    g = g_rows(token)
    assert 0 < g.n_rows < token.n_rows and np.all(g.values[:, 2] > 0.5) and g.dt[0] == 0
    assert g.context[-1] == g.n_rows and token.context[-1] == token.n_rows


def test_one_star_through_production_s_route(tmp_path, monkeypatch):
    """A stand-in head drawing around the truth: the arm writes finite terms on the gold densities, its k̂ and ESS."""
    from gaia_asteroseismology.amortized import checkpoints
    from gaia_asteroseismology.tasks.production_arms import production_is
    from gaia_asteroseismology.tasks.registry import TaskContext
    _, theta, *_ = _star(1)
    truth = {"frequency": theta[1], "linewidth": theta[2], "shape": theta[3], "dnu_factor": theta[4],
             "lsp_sigma": theta[7], "lsp_frequency": theta[8], "lsp_quality": theta[9]}

    class Head:
        space = SimpleNamespace(names=("amplitude", *HEAD_NAMES))

        def sample(self, batch, key, n, steps=32, method="heun"):
            rng = np.random.default_rng(0)
            out = {k: v * np.exp(0.02 * rng.standard_normal((1, n))) for k, v in truth.items()}
            out["shape"] = np.clip(theta[3] + 0.02 * rng.standard_normal((1, n)), 0, 1)
            return out

    monkeypatch.setattr(checkpoints, "load_portable", lambda path: (Head(), {}))
    ctx = TaskContext("gold-arms", "production", 1, 2, tmp_path / "gold-arms")
    row = production_is(ctx, head="/fake/model.eqx", indices="3,1", **TINY)
    assert row["star"] == 1
    with np.load(ctx.output_dir / "star_001.npz") as z:
        meta = json.loads(str(z["meta"]))
        assert z["head/z"].shape[1] == 7 and np.all(np.isfinite(z["is128/terms"])) and z["is128/terms"].size == 2
        assert meta["lsp"] and {"k_hat", "ess", "seconds"} <= set(meta["arms"]["is128"])
        d = {k: z[f"is128/draws/{k}"] for k in ("z", "log_l", "log_q", "log_pi")}    # reusable: the terms recomputed
        dens0 = lambda x, u: np.zeros_like(x)                                         # noqa: E731
        v = d["log_l"] + d["log_pi"] - d["log_q"] + dens0(d["z"][:, 0], d["z"][:, 1])
        assert d["z"].shape == (128, 7) and np.isclose(np.log(np.mean(np.exp(v - v.max()))) + v.max(),
                                                       meta["arms"]["is128"]["log_z"], atol=1e-6)
    assert z_of_draws({k: np.array([v, np.nan]) for k, v in truth.items()}).shape == (1, 7)


@pytest.mark.slow
def test_a_tiny_one_model_head_through_production_s_route(tmp_path):
    """Study 62's local run trains a tiny G-band head with the LSP; production-is loads it, gives it the star's G rows
    and estimates the star's terms by every route: S1, the guided flow, the corrector T, the network-seeded grid and
    twisted SMC with the exact likelihood, and the defensive mixture of the unguided and the guided flow (the real head's
    interface in seven z coordinates, not a stand-in)."""
    import importlib.util

    from gaia_asteroseismology.tasks import run_index
    from gaia_asteroseismology.tasks.production_arms import production_is
    from gaia_asteroseismology.tasks.registry import TaskContext
    spec = importlib.util.spec_from_file_location("s62", Path(__file__).parent.parent / "studies" /
                                                  "62_template_lsp_head.py")
    s62 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s62)
    head = s62.run(local=True)
    for stage in head.stages[:3]:
        for i in range(stage.count):
            run_index(head, stage.name, i, tmp_path / "head", force=True)
    ctx = TaskContext("gold-arms", "production", 0, 1, tmp_path / "gold-arms")
    row = production_is(ctx, head=str(tmp_path / "head" / "train" / "model_00.eqx"), **TINY, flow_draws="64",
                        flow_forms="none,tmpd,mix", flow_steps=12, temper_particles=64, temper_seed=64, hybrid_cells="60", hybrid_draws=128, smc_particles="64",
                        smc_steps=16, smc_checkpoints=3, smc_mh=1)
    assert row["star"] == 0
    with np.load(ctx.output_dir / "star_000.npz") as z:
        assert z["head/z"].shape[1] == 7
        assert json.loads(str(z["meta"]))["flow_steps"] == 12
        for arm in ("is128", "flow64", "tmpd64", "mix64", "temper64", "hybrid60", "smc64"):   # every route
            assert np.all(np.isfinite(z[f"{arm}/terms"])), arm
