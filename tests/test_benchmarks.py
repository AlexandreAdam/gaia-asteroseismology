"""The synthetic posteriors, the training loop and the scaling evaluation (M10.4; studies 20, 23, 24)."""
import jax
import numpy as np
import pytest

from gaia_asteroseismology.amortized.benchmarks import (
    _log_population,
    evaluate_head,
    exact_log_i,
    exact_samples,
    matched,
    population_lambda,
    train_head,
)
from gaia_asteroseismology.amortized.benchmarks import (
    test_conditions as fixed_conditions,
)
from gaia_asteroseismology.amortized.score import HeadConfig
from gaia_asteroseismology.amortized.trainer import Training  # noqa: E402

LOG_WIDTH = (-4.5, -0.5)


@pytest.mark.slow
def test_train_evaluate_round_trip():
    """A tiny head on a wider family: checkpoints are called with the averaged head, and every metric is there."""
    config = HeadConfig(parameters=("amplitude", "frequency", "linewidth"), sde=matched("cosine", 10**-5.5), width=16,
                        blocks=1, time_sampling="log_snr", second_order_weight=0.3, tweedie_weight=1.0)
    seen = []
    head, seconds, losses = train_head(config, jax.random.PRNGKey(0), Training(steps=200, batch=16, warmup=20),
                                       LOG_WIDTH, checkpoints=(100, 200),
                                       on_checkpoint=lambda i, h, s, loss: seen.append((i, s)))
    assert [i for i, _ in seen] == [100, 200] and seconds > 0 and len(losses) == 2 and np.all(np.isfinite(losses))
    conditions = fixed_conditions((-4.0, -1.0))
    exact = exact_samples(conditions, n=300)
    out = evaluate_head(head, conditions, exact, jax.random.PRNGKey(1), LOG_WIDTH, n_samples=60, n_density=20,
                        steps=8, reference_steps=16, n_projections=8, n_tweedie=8, n_levels=3)
    keys = {"sliced_reference", "sliced_fixed", "sliced_stiffness", "integration_fixed", "integration_stiffness",
            "density_error", "efficiency", "k_hat", "coverage_68", "coverage_95", "tweedie_max", "tweedie_violations"}
    assert keys <= set(out)
    for k in keys:
        assert out[k].shape == (8,), k
    assert np.all(np.isfinite(out["efficiency"])) and np.all((out["efficiency"] > 0) & (out["efficiency"] <= 1))


@pytest.mark.slow
def test_the_exact_population_term_agrees_with_monte_carlo():
    """log ∫ p(φ | z) N(φ; m_pop, τ² I) dφ in closed form (gauss, alias, edge) against the average over exact samples."""
    import jax.numpy as jnp
    from jax.scipy.special import logsumexp
    conditions = fixed_conditions((-2.0, -1.0))
    exact = exact_samples(conditions, n=200_000, seed=3)
    m_pop, log_tau = population_lambda(conditions, 0.1)
    kinds = np.asarray(conditions[0])
    for c in range(len(kinds)):
        if kinds[c] == 3:
            continue
        cond = tuple(jnp.asarray(a)[c] for a in conditions)
        closed = float(exact_log_i(*cond, m_pop[c], log_tau[c]))
        mc = float(logsumexp(_log_population(jnp.asarray(exact[c]), m_pop[c], log_tau[c])) - np.log(len(exact[c])))
        assert closed == pytest.approx(mc, abs=0.02), (c, kinds[c])
