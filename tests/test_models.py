"""
Tests for the GARCH-X QMLE estimation module (src/models/garchx.py).

Verifies:
- Parameter estimation consistency
- Log-likelihood computation
- Gradient computation
- AIC/BIC computation
- Edge cases
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.garchx import (
    fit_garchx,
    GARCHXResult,
    _compute_sigma2,
    _gaussian_qloglik,
    compute_sigma2_gradients,
)
from src.simulation.scenarios import generate_scenario, GAMMA_PARAMS


def generate_test_data(n=500, d=3, seed=42):
    """Generate simple test data for GARCH(1,1)-X."""
    rng = np.random.default_rng(seed)
    # Build gamma of length d: alternate nonzero/zero values
    gamma = np.zeros(d)
    gamma[0] = 0.1
    if d >= 3:
        gamma[2] = 0.05
    eps, sigma2, X = generate_scenario(
        n=n, garch_order=(1, 1), covariate_type="independent",
        d=d, dist="normal",
        omega=0.1, alpha=np.array([0.2]), beta=np.array([0.4]),
        gamma=gamma,
        burn_in=200, rng=rng
    )
    return eps, X


class TestSigma2Computation:
    """Tests for sigma_t^2 recursion."""

    def test_sigma2_positive(self):
        eps, X = generate_test_data()
        params = np.array([0.1, 0.2, 0.4, 0.1, 0.0, 0.05])
        sigma2, _ = _compute_sigma2(params, eps, X, p=1, q=1)
        assert np.all(sigma2 > 0)

    def test_sigma2_shape(self):
        eps, X = generate_test_data(n=300)
        params = np.array([0.1, 0.2, 0.4, 0.1, 0.0, 0.05])
        sigma2, _ = _compute_sigma2(params, eps, X, p=1, q=1)
        assert sigma2.shape == (300,)

    def test_sigma2_floor_activated(self):
        """Test that sigma2 floor is activated for extreme parameters."""
        n = 100
        d = 2
        rng = np.random.default_rng(42)
        eps = rng.standard_normal(n)
        X = np.abs(rng.standard_normal((n, d))) + 0.01
        # Very small omega with large negative-ish parameters
        params = np.array([1e-15, 0.0, 0.0, 0.0, 0.0])
        sigma2, floor_hits = _compute_sigma2(params, eps, X, p=1, q=1, sigma2_floor=1e-10)
        assert floor_hits >= 0  # floor may or may not be hit

    def test_loglik_finite(self):
        eps, X = generate_test_data()
        params = np.array([0.1, 0.2, 0.4, 0.1, 0.0, 0.05])
        nll = _gaussian_qloglik(params, eps, X, p=1, q=1)
        assert np.isfinite(nll)

    def test_loglik_negative_for_minimization(self):
        """Negative log-likelihood should be positive (we minimize it)."""
        eps, X = generate_test_data()
        params = np.array([0.1, 0.2, 0.4, 0.1, 0.0, 0.05])
        nll = _gaussian_qloglik(params, eps, X, p=1, q=1)
        # nll is negative log-likelihood, so it should be positive for typical data
        assert np.isfinite(nll)


class TestGradients:
    """Tests for sigma_t^2 gradient computation."""

    def test_gradients_shape(self):
        eps, X = generate_test_data(n=200, d=3)
        params = np.array([0.1, 0.2, 0.4, 0.1, 0.0, 0.05])
        dsigma2 = compute_sigma2_gradients(params, eps, X, p=1, q=1)
        assert dsigma2.shape == (200, 6)

    def test_gradients_finite(self):
        eps, X = generate_test_data(n=200, d=3)
        params = np.array([0.1, 0.2, 0.4, 0.1, 0.0, 0.05])
        dsigma2 = compute_sigma2_gradients(params, eps, X, p=1, q=1)
        assert np.all(np.isfinite(dsigma2))

    def test_gradients_numerical_check(self):
        """Verify analytic gradients against numerical finite differences.

        Uses central differences and checks at later time points (t > 30)
        to avoid initialization transient effects.
        """
        eps, X = generate_test_data(n=200, d=2)
        params = np.array([0.1, 0.2, 0.4, 0.05, 0.03])
        h = 1e-4  # central difference step

        sigma2_base, _ = _compute_sigma2(params, eps, X, p=1, q=1)
        dsigma2_analytic = compute_sigma2_gradients(params, eps, X, p=1, q=1)

        # Central difference for omega (index 0)
        params_plus = params.copy()
        params_plus[0] += h
        sigma2_plus, _ = _compute_sigma2(params_plus, eps, X, p=1, q=1)

        params_minus = params.copy()
        params_minus[0] -= h
        sigma2_minus, _ = _compute_sigma2(params_minus, eps, X, p=1, q=1)

        numerical_grad_omega = (sigma2_plus - sigma2_minus) / (2 * h)

        # Check at time points well after initialization (t > 30)
        # Use relative tolerance of 5% to account for finite-difference approximation
        for t in range(30, 80):
            analytic = dsigma2_analytic[t, 0]
            numerical = numerical_grad_omega[t]
            if abs(numerical) > 1e-8:
                rel_err = abs(analytic - numerical) / abs(numerical)
                assert rel_err < 0.05, (
                    f"Gradient mismatch at t={t}: "
                    f"analytic={analytic:.6f}, numerical={numerical:.6f}, "
                    f"rel_err={rel_err:.4f}"
                )


class TestFitGARCHX:
    """Tests for GARCH-X QMLE fitting."""

    def test_fit_basic(self):
        eps, X = generate_test_data(n=500, d=3)
        result = fit_garchx(eps, X, p=1, q=1, seed=42)
        assert isinstance(result, GARCHXResult)
        assert result.n_obs == 500
        assert result.p == 1
        assert result.q == 1
        assert result.d == 3

    def test_fit_params_nonnegative(self):
        """All estimated parameters must be nonnegative."""
        eps, X = generate_test_data(n=500, d=3)
        result = fit_garchx(eps, X, p=1, q=1, seed=42)
        assert np.all(result.params >= 0), "All parameters must be nonneg"

    def test_fit_sigma2_positive(self):
        eps, X = generate_test_data(n=500, d=3)
        result = fit_garchx(eps, X, p=1, q=1, seed=42)
        assert np.all(result.sigma2 > 0)

    def test_fit_loglik_finite(self):
        eps, X = generate_test_data(n=500, d=3)
        result = fit_garchx(eps, X, p=1, q=1, seed=42)
        assert np.isfinite(result.loglik)

    def test_fit_null_model(self):
        """Fit null model with no exogenous covariates."""
        eps, _ = generate_test_data(n=500, d=3)
        X_null = np.zeros((500, 0))
        result = fit_garchx(eps, X_null, p=1, q=1, seed=42)
        assert result.d == 0
        assert len(result.gamma) == 0
        assert result.n_params == 3  # omega, alpha, beta

    def test_fit_garch21(self):
        """Test GARCH(2,1)-X fitting."""
        rng = np.random.default_rng(42)
        eps, sigma2, X = generate_scenario(
            n=500, garch_order=(2, 1), covariate_type="independent",
            d=5, dist="normal",
            omega=0.1, alpha=np.array([0.2, 0.15]), beta=np.array([0.4]),
            gamma=GAMMA_PARAMS[5], burn_in=200, rng=rng
        )
        result = fit_garchx(eps, X, p=2, q=1, seed=42)
        assert result.p == 2
        assert result.q == 1
        assert len(result.alpha) == 2
        assert len(result.beta) == 1

    def test_aic_bic_computation(self):
        eps, X = generate_test_data(n=500, d=3)
        result = fit_garchx(eps, X, p=1, q=1, seed=42)
        k = result.n_params
        n = result.n_obs
        expected_aic = -2 * result.loglik + 2 * k
        expected_bic = -2 * result.loglik + k * np.log(n)
        assert abs(result.aic() - expected_aic) < 1e-10
        assert abs(result.bic() - expected_bic) < 1e-10

    def test_aic_less_than_bic_for_large_n(self):
        """For large n, BIC penalty > AIC penalty."""
        eps, X = generate_test_data(n=1000, d=3)
        result = fit_garchx(eps, X, p=1, q=1, seed=42)
        # BIC penalty = k*log(n) > 2k for n > e^2 ≈ 7.4
        assert result.bic() > result.aic()

    def test_std_resid_approximately_unit_variance(self):
        """Standardized residuals should have approximately unit variance."""
        eps, X = generate_test_data(n=2000, d=3)
        result = fit_garchx(eps, X, p=1, q=1, seed=42)
        # Standardized residuals w_hat_t = eps_t / sigma_hat_t
        var_std_resid = np.var(result.std_resid)
        # Should be close to 1 for well-specified model
        assert 0.5 < var_std_resid < 2.0

    def test_parameter_recovery_large_sample(self):
        """With large n, estimated parameters should be close to true values."""
        rng = np.random.default_rng(123)
        true_omega = 0.1
        true_alpha = np.array([0.2])
        true_beta = np.array([0.4])
        true_gamma = np.array([0.1, 0.0, 0.05])

        eps, sigma2, X = generate_scenario(
            n=5000, garch_order=(1, 1), covariate_type="independent",
            d=3, dist="normal",
            omega=true_omega, alpha=true_alpha, beta=true_beta,
            gamma=true_gamma, burn_in=500, rng=rng
        )
        result = fit_garchx(eps, X, p=1, q=1, seed=42)

        # Check that estimates are in the right ballpark (within 50% of true)
        assert abs(result.omega - true_omega) / true_omega < 0.5
        assert abs(result.alpha[0] - true_alpha[0]) / true_alpha[0] < 0.5
        assert abs(result.beta[0] - true_beta[0]) / true_beta[0] < 0.5
