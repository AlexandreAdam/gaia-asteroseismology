"""T1.13's second branch: the LSP model with no LSP equals the template; an LSP-enabled evaluator with a vanishing LSP
gives the template's cells; and (slow) the per-star marginal finds an injected LSP's period and gives no evidence for one
that is absent."""
import numpy as np
import pytest

from gaia_asteroseismology.star_inference import grid_evaluator as ge
from gaia_asteroseismology.star_inference import lsp_marginal as lm
from gaia_asteroseismology.star_inference.signal_models import (
    NestedTemplate,
    NestedTemplateLSP,
    kernel_values,
)
from gaia_asteroseismology.star_inference.star_likelihood import StarData

PRIORS = ge.GridPriors(n_q=1, n_s=2, refits=0)


def a_star(lsp_amplitude=0.0, period=800.0, seed=3, n=70):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 2000, n))
    y = 0.01 * np.sin(2 * np.pi * 0.05 * t + 1.0) + 0.003 * rng.normal(size=n)
    y += lsp_amplitude * np.sin(2 * np.pi * t / period + 0.4)
    return StarData(t=t, band=np.zeros(n, int), y=y, sigma=np.full(n, 0.003))


def test_the_lsp_model_without_an_lsp_is_the_template():
    tau = np.linspace(0, 300, 7)
    theta = (0.05, 0.004, 0.5, 1.0)
    a = kernel_values(NestedTemplate().kernel(theta, 0.01), tau)
    b = kernel_values(NestedTemplateLSP().kernel((*theta, 1e-12, 1 / 800, 5.0), 0.01), tau)
    assert np.allclose(a, b, atol=1e-15)


@pytest.mark.slow
def test_a_vanishing_lsp_gives_the_template_s_cells():
    star = a_star()
    x, u = np.array([np.log10(0.05)]), np.array([0.7])
    plain = ge.CellEvaluator(star, PRIORS, chunk=256)(x, u)["log_like"]
    lsp = ge.CellEvaluator(star, PRIORS, chunk=256, lsp=(1e-9, 1 / 800, 5.0))(x, u)["log_like"]
    assert np.allclose(plain, lsp, atol=1e-6)


@pytest.mark.slow
def test_the_marginal_finds_an_injected_lsp_and_none_where_there_is_none():
    cell = (np.log10(0.05), 0.7)
    strong = a_star(lsp_amplitude=0.03)
    ev = ge.CellEvaluator(strong, PRIORS, chunk=256, lsp_model=True)
    m = lm.marginal(ev, cell, n_prior=48, n_mode=48)
    base = float(ge.CellEvaluator(strong, PRIORS, chunk=256)(np.array([cell[0]]), np.array([cell[1]]))["log_like"][0])
    assert m.log_z_ref - base > 5                                    # the data want the LSP
    assert abs(np.log10(1 / m.phi_bar[1]) - np.log10(800)) < 0.1     # its period within 25 %
    assert m.ess > 5
    cells = [(cell[0] + dx, 0.7) for dx in (-0.05, -0.005, -0.002, 0.002, 0.005, 0.05)]
    shifts, below = lm.separability(ev, m, cells)
    assert lm.separability_error(shifts, below, keep=10.0) < 0.1      # where the likelihood has its weight
    assert below.max() > 20                                          # the far cells, ignored, are far below
    none = a_star(lsp_amplitude=0.0)
    ev0 = ge.CellEvaluator(none, PRIORS, chunk=256, lsp_model=True)
    m0 = lm.marginal(ev0, cell, n_prior=48, n_mode=48)
    base0 = float(ge.CellEvaluator(none, PRIORS, chunk=256)(np.array([cell[0]]), np.array([cell[1]]))["log_like"][0])
    assert m0.log_z_ref - base0 < 1                                  # no evidence for an LSP that is absent


@pytest.mark.slow
def test_the_lsp_branch_end_to_end_on_a_star_with_an_injected_lsp(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    from gaia_asteroseismology.tasks import run_index
    spec = importlib.util.spec_from_file_location("s55", Path(__file__).resolve().parents[1] / "studies" /
                                                  "55_method_reference.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    run = study.run(local=True)
    grid, summary = run.stages
    cfg = {**grid.config, "arms": "grid", "lsp_branch": True, "inject_lsp": "3,800,5", "lsp_points": 64,
           "per_stratum": 1, "stars": "4"}                               # the brightest stratum: a clear oscillation
    run = type(run)(run.name, (type(grid)(grid.name, grid.task, cfg, count=1), summary))
    for stage in run.stages:
        run_index(run, stage.name, 0, tmp_path, force=True)
    z = np.load(tmp_path / "summary" / "grids.npz")
    row = json.loads((tmp_path / "summary" / "summary.json").read_text())[0]
    assert np.isfinite(z["0/lsp/terms"]).all() and z["0/lsp/z"].shape[1] == 3
    assert row["injected_lsp"]["period"] == 800 and row["lsp"]["log_evidence_ratio"] > 0


@pytest.mark.slow
def test_the_lsp_model_alone_without_a_template_only_arm(tmp_path):
    """T1.13's one model as the pipeline runs it: no template-only arm, the reference cell from the coarse pass."""
    import importlib.util
    import json
    from pathlib import Path

    from gaia_asteroseismology.tasks import run_index
    spec = importlib.util.spec_from_file_location("s55", Path(__file__).resolve().parents[1] / "studies" /
                                                  "55_method_reference.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    run = study.run(local=True)
    grid, summary = run.stages
    cfg = {**grid.config, "arms": "", "no_reference": True, "lsp_branch": True, "inject_lsp": "3,800,5",
           "lsp_points": 64, "per_stratum": 1, "stars": "4"}
    run = type(run)(run.name, (type(grid)(grid.name, grid.task, cfg, count=1), summary))
    for stage in run.stages:
        run_index(run, stage.name, 0, tmp_path, force=True)
    z = np.load(tmp_path / "summary" / "grids.npz")
    row = json.loads((tmp_path / "summary" / "summary.json").read_text())[0]
    assert np.isfinite(z["0/lsp/terms"]).all() and "grid" not in row
    assert "log_evidence_ratio" not in row["lsp"] and 400 < 1 / row["lsp"]["phi_bar"][1] < 2000


def test_population_factor_reweights_the_stored_points():
    """Under the interim prior itself the factor is 1; under a density twice as high on half the box, twice the weight
    there."""
    prior = lm.LSPPrior()
    box = prior.box()
    rng = np.random.default_rng(0)
    z = box[:, 0] + (box[:, 1] - box[:, 0]) * rng.random((400, 3))
    lw = rng.normal(0, 1, 400)
    lw -= np.logaddexp.reduce(lw)
    m = lm.LSPMarginal(0.0, 0.0, np.ones(3), z, lw, 100.0, z[0], (0.0, 0.0))
    assert abs(lm.population_factor(m, prior.log_density)) < 1e-12
    low = z[:, 0] < box[0].mean()

    def half(zz):
        inside = zz[:, 0] < box[0].mean()
        return np.where(inside, prior.log_density(zz) + np.log(2.0), -np.inf)
    assert np.isclose(lm.population_factor(m, half), np.log(2 * np.exp(np.logaddexp.reduce(lw[low]))))


def test_points_outside_the_prior_box_are_never_evaluated():
    """A weakly curved likelihood: the mode's Gaussian reaches far outside the box, where the real likelihood is NaN
    (Q_L of 10⁻²⁹ on the rehearsal's stars); the marginal and the separability check stay finite."""
    prior = lm.LSPPrior()
    box = prior.box()
    centre = box.mean(axis=1)

    class Weak:
        seen_outside = 0

        def at_lsp(self, x, u, phi):
            z = np.log10(np.atleast_2d(phi))
            outside = ~np.isfinite(prior.log_density(z))
            self.seen_outside += int(outside.sum())
            return np.where(outside, np.nan, -1e-3 * np.sum((z - centre) ** 2, axis=1) - 0.1 * (x - 1) ** 2)

    ev = Weak()
    m = lm.marginal(ev, (1.0, 0.5), prior)
    assert np.isfinite(m.log_z_ref) and np.any(~np.isfinite(m.log_weights))      # some draws fell outside
    shifts, below = lm.separability(ev, m, [(1.01, 0.5), (0.99, 0.5)], prior)
    assert np.all(np.isfinite(shifts)) and np.all(np.isfinite(below)) and ev.seen_outside == 0


def a_faint_star(lsp_amplitude=0.0, seed=3, n=90):
    """An oscillation a third of the noise: the bands' scores lie within a few nats, as for study 65's faint stars."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 2000, n))
    y = 0.001 * np.sin(2 * np.pi * 0.05 * t + 1.0) + lsp_amplitude * np.sin(2 * np.pi * t / 800 + 0.4)
    return StarData(t=t, band=np.zeros(n, int), y=y + 0.003 * rng.normal(size=n), sigma=np.full(n, 0.003))


@pytest.mark.slow
def test_near_tied_bands_with_the_same_lsp_merge_into_one_reference():
    """T1.13 (f)'s merge (study 65: three references, three identical grids, where no LSP is detected): a faint star's
    near-tied bands merge into one reference, without an LSP and with one (the LSP still found); without the merge
    several are kept."""
    from gaia_asteroseismology.star_inference import adaptive_grid as ag
    from gaia_asteroseismology.star_inference import star_stage as ss
    x_range = (-2.5, -0.5)
    found = {}
    for name, amplitude in (("none", 0.0), ("lsp", 0.02)):
        star = a_faint_star(lsp_amplitude=amplitude)
        g0 = ag.refine(ge.CellEvaluator(star, PRIORS, chunk=512), x_range, ss.U_RANGE, max_cells=150)
        for merge in (0.0, ss.LSP_MERGE):
            refs, _, _ = ss.lsp_references(star, PRIORS, g0, x_range, bands=4, tie=5.0, screen_points=32, n_points=32,
                                           chunk=512, merge=merge)
            found[name, merge] = (len(refs), float(refs[0].phi_bar[0]))
    assert found["none", ss.LSP_MERGE][0] == 1 < found["none", 0.0][0]
    assert found["lsp", ss.LSP_MERGE][0] == 1 < found["lsp", 0.0][0]
    assert found["lsp", ss.LSP_MERGE][1] > 10 * found["none", ss.LSP_MERGE][1]     # the LSP found, ~30× the absent one
