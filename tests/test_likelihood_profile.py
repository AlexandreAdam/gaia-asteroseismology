"""The likelihood profile's rows of θ (study 92): around the truth, inside the priors' ranges."""
import numpy as np

from gaia_asteroseismology.tasks.likelihood_profile import theta_rows


def test_theta_rows_around_truth():
    truth = np.array([1e-3, 0.05, 0.01, 0.5, 2.0, 0.8, 0.7, 2e-4, 3e-3, 1.2])
    r4, r7 = theta_rows(truth, 500, 0.1, 1, False), theta_rows(truth, 500, 0.1, 1, True)
    assert r4.shape == (500, 4) and r7.shape == (500, 7)
    np.testing.assert_allclose(r4, r7[:, :4])                     # the same template rows with and without the LSP
    ratio = r7[:, [0, 1, 3, 4, 5]] / truth[[1, 2, 4, 7, 8]]
    assert np.all(np.abs(np.log10(ratio)) <= 0.1 + 1e-12)
    assert np.all((r7[:, 2] >= 0) & (r7[:, 2] <= 1)) and np.all(r7[:, 6] >= 1.0)
