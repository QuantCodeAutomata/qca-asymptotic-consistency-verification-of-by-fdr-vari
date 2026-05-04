"""
Tests for the simulation module (src/simulation/scenarios.py).

Verifies:
- Innovation generation with correct variance
- Covariate generation (independent and correlated)
- GARCH-X recursion correctness
- Full scenario generation
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.simulation.scenarios import (
    generate_innovations,
    generate_independent_covariates,
    generate_correlated_covariates,
    generate_garchx,
    generate_scenario,
    SCENARIO_PARAMS,
    GAMMA_PARAMS,
    TRUE_SUPPORT,
)


# ---------------------------------------------------------------------------
# Innovation tests
# ---------------------------------------------------------------------------

class TestInnovations:
    """Tests for innovation generation."""

    def test_normal_innovations_shape(self):
        rng = np.random.default_rng(42)
        w = generate_innovations(1000, "normal", rng)
        assert w.shape == (1000,)

    def test_normal_innovations_unit_variance(self):
        rng = np.random.default_rng(42)
        w = generate_innovations(100000, "normal", rng)
        assert abs(np.var(w) - 1.0) < 0.05

    def test_normal_innovations_zero_mean(self):
        rng = np.random.default_rng(42)
        w = generate_innovations(100000, "normal", rng)
        assert abs(np.mean(w)) < 0.05

    def test_t5_innovations_unit_variance(self):
        rng = np.random.default_rng(42)
        w = generate_innovations(100000, "t5", rng)
        assert abs(np.var(w) - 1.0) < 0.05

    def test_t7_innovations_unit_variance(self):
        rng = np.random.default_rng(42)
        w = generate_innovations(100000, "t7", rng)
        assert abs(np.var(w) - 1.0) < 0.05

    def test_t5_heavier_tails_than_normal(self):
        """t5 should have higher kurtosis than normal."""
        rng = np.random.default_rng(42)
        w_normal = generate_innovations(100000, "normal", rng)
        rng2 = np.random.default_rng(42)
        w_t5 = generate_innovations(100000, "t5", rng2)
        from scipy.stats import kurtosis
        assert kurtosis(w_t5) > kurtosis(w_normal)

    def test_invalid_distribution_raises(self):
        rng = np.random.default_rng(42)
        with pytest.raises(ValueError):
            generate_innovations(100, "invalid_dist", rng)


# ---------------------------------------------------------------------------
# Covariate tests
# ---------------------------------------------------------------------------

class TestCovariates:
    """Tests for covariate generation."""

    def test_independent_covariates_shape(self):
        rng = np.random.default_rng(42)
        X = generate_independent_covariates(n_total=1100, d=5, burn_in=100, rng=rng)
        assert X.shape == (1000, 5)

    def test_independent_covariates_positive(self):
        rng = np.random.default_rng(42)
        X = generate_independent_covariates(n_total=1100, d=5, burn_in=100, rng=rng)
        assert np.all(X > 0), "All covariates must be positive"

    def test_correlated_covariates_shape(self):
        rng = np.random.default_rng(42)
        X = generate_correlated_covariates(n_total=1100, d=8, burn_in=100, rng=rng)
        assert X.shape == (1000, 8)

    def test_correlated_covariates_positive(self):
        rng = np.random.default_rng(42)
        X = generate_correlated_covariates(n_total=1100, d=8, burn_in=100, rng=rng)
        assert np.all(X > 0), "All covariates must be positive"

    def test_correlated_covariates_have_correlation(self):
        """Correlated covariates should have non-trivial correlation."""
        rng = np.random.default_rng(42)
        X = generate_correlated_covariates(n_total=5100, d=5, burn_in=100, rng=rng)
        corr = np.corrcoef(X.T)
        # Off-diagonal elements should be non-trivially correlated
        off_diag = corr[np.triu_indices(5, k=1)]
        assert np.mean(np.abs(off_diag)) > 0.1

    def test_independent_covariates_phi_increases(self):
        """Each covariate should have increasing AR coefficient phi_i."""
        # This is a structural test: phi_i = 0.2 + 0.01*i
        # We verify the AR structure by checking autocorrelation
        rng = np.random.default_rng(42)
        X = generate_independent_covariates(n_total=10100, d=5, burn_in=100, rng=rng)
        # Log-transformed covariates should show AR structure
        log_X = np.log(X)
        for i in range(5):
            acf_1 = np.corrcoef(log_X[:-1, i], log_X[1:, i])[0, 1]
            assert acf_1 > 0, f"Covariate {i} should have positive autocorrelation"


# ---------------------------------------------------------------------------
# GARCH-X recursion tests
# ---------------------------------------------------------------------------

class TestGARCHXRecursion:
    """Tests for GARCH-X process generation."""

    def test_garchx_output_shapes(self):
        n = 500
        d = 5
        rng = np.random.default_rng(42)
        X = np.abs(rng.standard_normal((n, d))) + 0.1
        w = rng.standard_normal(n)
        omega = 0.1
        alpha = np.array([0.2])
        beta = np.array([0.4])
        gamma = np.array([0.25, 0.0, 0.3, 0.4, 0.0])

        eps, sigma2 = generate_garchx(n, omega, alpha, beta, gamma, X, w)
        assert eps.shape == (n,)
        assert sigma2.shape == (n,)

    def test_garchx_sigma2_positive(self):
        n = 500
        d = 5
        rng = np.random.default_rng(42)
        X = np.abs(rng.standard_normal((n, d))) + 0.1
        w = rng.standard_normal(n)
        omega = 0.1
        alpha = np.array([0.2])
        beta = np.array([0.4])
        gamma = np.array([0.25, 0.0, 0.3, 0.4, 0.0])

        eps, sigma2 = generate_garchx(n, omega, alpha, beta, gamma, X, w)
        assert np.all(sigma2 > 0), "All conditional variances must be positive"

    def test_garchx_eps_equals_sigma_times_w(self):
        """eps_t = sigma_t * w_t should hold exactly."""
        n = 200
        d = 3
        rng = np.random.default_rng(42)
        X = np.abs(rng.standard_normal((n, d))) + 0.1
        w = rng.standard_normal(n)
        omega = 0.1
        alpha = np.array([0.2])
        beta = np.array([0.4])
        gamma = np.array([0.1, 0.0, 0.2])

        eps, sigma2 = generate_garchx(n, omega, alpha, beta, gamma, X, w)
        np.testing.assert_allclose(eps, np.sqrt(sigma2) * w, rtol=1e-10)

    def test_garchx_zero_gamma_reduces_to_garch(self):
        """With gamma=0, GARCH-X should reduce to standard GARCH."""
        n = 500
        d = 3
        rng = np.random.default_rng(42)
        X = np.abs(rng.standard_normal((n, d))) + 0.1
        w = rng.standard_normal(n)
        omega = 0.1
        alpha = np.array([0.2])
        beta = np.array([0.4])
        gamma_zero = np.zeros(d)

        eps_x, sigma2_x = generate_garchx(n, omega, alpha, beta, gamma_zero, X, w)

        # Standard GARCH (no X)
        X_empty = np.zeros((n, 0))
        gamma_empty = np.array([])
        eps_g, sigma2_g = generate_garchx(n, omega, alpha, beta, gamma_empty, X_empty, w)

        np.testing.assert_allclose(sigma2_x, sigma2_g, rtol=1e-10)

    def test_garchx_garch21(self):
        """Test GARCH(2,1)-X generation."""
        n = 500
        d = 5
        rng = np.random.default_rng(42)
        X = np.abs(rng.standard_normal((n, d))) + 0.1
        w = rng.standard_normal(n)
        omega = 0.1
        alpha = np.array([0.2, 0.15])
        beta = np.array([0.4])
        gamma = np.array([0.25, 0.0, 0.3, 0.4, 0.0])

        eps, sigma2 = generate_garchx(n, omega, alpha, beta, gamma, X, w)
        assert eps.shape == (n,)
        assert np.all(sigma2 > 0)


# ---------------------------------------------------------------------------
# Full scenario tests
# ---------------------------------------------------------------------------

class TestScenarioGeneration:
    """Tests for full scenario generation."""

    def test_scenario_output_shapes(self):
        eps, sigma2, X = generate_scenario(
            n=500, garch_order=(1, 1), covariate_type="independent",
            d=5, dist="normal",
            omega=0.1, alpha=np.array([0.2]), beta=np.array([0.4]),
            gamma=GAMMA_PARAMS[5], burn_in=100, rng=np.random.default_rng(42)
        )
        assert eps.shape == (500,)
        assert sigma2.shape == (500,)
        assert X.shape == (500, 5)

    def test_scenario_covariates_positive(self):
        eps, sigma2, X = generate_scenario(
            n=500, garch_order=(1, 1), covariate_type="correlated",
            d=8, dist="t5",
            omega=0.1, alpha=np.array([0.2]), beta=np.array([0.4]),
            gamma=GAMMA_PARAMS[8], burn_in=100, rng=np.random.default_rng(42)
        )
        assert np.all(X > 0)

    def test_scenario_sigma2_positive(self):
        eps, sigma2, X = generate_scenario(
            n=500, garch_order=(2, 1), covariate_type="independent",
            d=5, dist="t7",
            omega=0.1, alpha=np.array([0.2, 0.15]), beta=np.array([0.4]),
            gamma=GAMMA_PARAMS[5], burn_in=100, rng=np.random.default_rng(42)
        )
        assert np.all(sigma2 > 0)

    def test_scenario_params_consistency(self):
        """Verify SCENARIO_PARAMS and GAMMA_PARAMS are consistent."""
        assert "garch11" in SCENARIO_PARAMS
        assert "garch21" in SCENARIO_PARAMS
        assert 5 in GAMMA_PARAMS
        assert 8 in GAMMA_PARAMS
        assert len(GAMMA_PARAMS[5]) == 5
        assert len(GAMMA_PARAMS[8]) == 8

    def test_true_support_consistency(self):
        """Verify TRUE_SUPPORT matches nonzero entries in GAMMA_PARAMS."""
        for d in [5, 8]:
            gamma = GAMMA_PARAMS[d]
            expected_support = np.where(gamma != 0)[0]
            np.testing.assert_array_equal(TRUE_SUPPORT[d], expected_support)

    def test_invalid_covariate_type_raises(self):
        with pytest.raises(ValueError):
            generate_scenario(
                n=100, garch_order=(1, 1), covariate_type="invalid",
                d=5, dist="normal",
                omega=0.1, alpha=np.array([0.2]), beta=np.array([0.4]),
                gamma=GAMMA_PARAMS[5], burn_in=50
            )
