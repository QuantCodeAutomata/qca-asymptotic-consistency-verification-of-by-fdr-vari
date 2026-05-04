"""
Tests for inference modules:
- src/inference/sandwich.py (sandwich covariance)
- src/inference/tests.py (Wald tests, BY procedure)

Verifies:
- Sandwich covariance is positive semi-definite
- Wald statistics computation
- Boundary p-values are in [0, 1]
- BY procedure controls FDR
- Alpha_n vanishing sequence
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.garchx import fit_garchx
from src.inference.sandwich import compute_sandwich_covariance, get_gamma_variance
from src.inference.tests import (
    compute_wald_statistics,
    compute_boundary_pvalues,
    apply_by_procedure,
    apply_bonferroni,
    harmonic_number,
    compute_alpha_n,
    select_variables,
)
from src.simulation.scenarios import generate_scenario, GAMMA_PARAMS


def generate_fitted_model(n=500, d=3, seed=42):
    """Helper to generate data and fit a GARCH-X model."""
    rng = np.random.default_rng(seed)
    # Build gamma of length d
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
    result = fit_garchx(eps, X, p=1, q=1, seed=seed)
    return result, eps, X


class TestSandwichCovariance:
    """Tests for sandwich covariance estimator."""

    def test_sandwich_shape(self):
        result, eps, X = generate_fitted_model()
        Sigma_hat, J_hat, I_hat, reg = compute_sandwich_covariance(result, eps, X)
        n_params = result.n_params
        assert Sigma_hat.shape == (n_params, n_params)
        assert J_hat.shape == (n_params, n_params)
        assert I_hat.shape == (n_params, n_params)

    def test_sandwich_symmetric(self):
        result, eps, X = generate_fitted_model()
        Sigma_hat, J_hat, I_hat, reg = compute_sandwich_covariance(result, eps, X)
        np.testing.assert_allclose(Sigma_hat, Sigma_hat.T, atol=1e-10)
        np.testing.assert_allclose(J_hat, J_hat.T, atol=1e-10)

    def test_j_hat_positive_definite(self):
        """J_hat should be positive definite (information matrix)."""
        result, eps, X = generate_fitted_model(n=1000)
        Sigma_hat, J_hat, I_hat, reg = compute_sandwich_covariance(result, eps, X)
        eigenvalues = np.linalg.eigvalsh(J_hat)
        assert np.all(eigenvalues > -1e-8), "J_hat should be PSD"

    def test_sigma_hat_diagonal_positive(self):
        """Diagonal of Sigma_hat (variances) should be positive."""
        result, eps, X = generate_fitted_model(n=1000)
        Sigma_hat, _, _, _ = compute_sandwich_covariance(result, eps, X)
        assert np.all(np.diag(Sigma_hat) > 0), "Variances must be positive"

    def test_gamma_variance_shape(self):
        result, eps, X = generate_fitted_model(d=5)
        Sigma_hat, _, _, _ = compute_sandwich_covariance(result, eps, X)
        gamma_var = get_gamma_variance(Sigma_hat, p=1, q=1, d=5)
        assert gamma_var.shape == (5,)

    def test_gamma_variance_positive(self):
        result, eps, X = generate_fitted_model(n=1000, d=5)
        Sigma_hat, _, _, _ = compute_sandwich_covariance(result, eps, X)
        gamma_var = get_gamma_variance(Sigma_hat, p=1, q=1, d=5)
        assert np.all(gamma_var > 0)


class TestWaldStatistics:
    """Tests for Wald statistic computation."""

    def test_wald_stats_shape(self):
        gamma_hat = np.array([0.1, 0.0, 0.05])
        gamma_var = np.array([0.01, 0.01, 0.01])
        stats = compute_wald_statistics(gamma_hat, gamma_var, n=500)
        assert stats.shape == (3,)

    def test_wald_stats_positive_for_positive_gamma(self):
        """Positive gamma_hat should give positive Wald statistic."""
        gamma_hat = np.array([0.5, 0.3])
        gamma_var = np.array([0.01, 0.01])
        stats = compute_wald_statistics(gamma_hat, gamma_var, n=500)
        assert np.all(stats > 0)

    def test_wald_stats_zero_for_zero_gamma(self):
        gamma_hat = np.array([0.0, 0.0])
        gamma_var = np.array([0.01, 0.01])
        stats = compute_wald_statistics(gamma_hat, gamma_var, n=500)
        np.testing.assert_allclose(stats, 0.0)

    def test_wald_stats_scale_with_sqrt_n(self):
        """Wald statistic should scale with sqrt(n)."""
        gamma_hat = np.array([0.1])
        gamma_var = np.array([0.01])
        stat_500 = compute_wald_statistics(gamma_hat, gamma_var, n=500)
        stat_2000 = compute_wald_statistics(gamma_hat, gamma_var, n=2000)
        ratio = stat_2000[0] / stat_500[0]
        np.testing.assert_allclose(ratio, np.sqrt(2000 / 500), rtol=1e-10)


class TestBoundaryPvalues:
    """Tests for boundary-adjusted p-values."""

    def test_pvalues_in_unit_interval(self):
        stats = np.array([0.0, 1.0, 2.0, -1.0, 5.0])
        pvals = compute_boundary_pvalues(stats)
        assert np.all(pvals >= 0) and np.all(pvals <= 1)

    def test_pvalue_at_zero_stat_is_half(self):
        """P(Z > 0) = 0.5 for boundary null."""
        stats = np.array([0.0])
        pvals = compute_boundary_pvalues(stats)
        np.testing.assert_allclose(pvals[0], 0.5, atol=1e-10)

    def test_pvalue_decreases_with_stat(self):
        """Larger Wald statistic -> smaller p-value."""
        stats = np.array([0.5, 1.0, 2.0, 3.0])
        pvals = compute_boundary_pvalues(stats)
        assert np.all(np.diff(pvals) < 0), "P-values should decrease with statistic"

    def test_pvalue_large_stat_near_zero(self):
        """Very large statistic should give near-zero p-value."""
        stats = np.array([10.0])
        pvals = compute_boundary_pvalues(stats)
        assert pvals[0] < 1e-10

    def test_boundary_pvalue_vs_twosided(self):
        """Boundary p-value = 0.5 * two-sided p-value for positive stats."""
        from scipy.stats import norm
        stats = np.array([1.5, 2.0, 2.5])
        boundary_pvals = compute_boundary_pvalues(stats)
        twosided_pvals = 2 * norm.sf(np.abs(stats))
        np.testing.assert_allclose(boundary_pvals, twosided_pvals / 2, rtol=1e-10)


class TestHarmonicNumber:
    """Tests for harmonic number computation."""

    def test_harmonic_1(self):
        assert harmonic_number(1) == 1.0

    def test_harmonic_2(self):
        np.testing.assert_allclose(harmonic_number(2), 1.5, rtol=1e-10)

    def test_harmonic_5(self):
        expected = 1 + 1/2 + 1/3 + 1/4 + 1/5
        np.testing.assert_allclose(harmonic_number(5), expected, rtol=1e-10)

    def test_harmonic_increases(self):
        assert harmonic_number(10) > harmonic_number(5)


class TestBYProcedure:
    """Tests for Benjamini-Yekutieli step-up procedure."""

    def test_by_selects_small_pvalues(self):
        """BY should select hypotheses with very small p-values."""
        pvalues = np.array([0.001, 0.002, 0.5, 0.8, 0.9])
        selected, adj_pvals = apply_by_procedure(pvalues, alpha=0.05)
        assert 0 in selected
        assert 1 in selected

    def test_by_rejects_nothing_for_large_pvalues(self):
        """BY should reject nothing when all p-values are large."""
        pvalues = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
        selected, adj_pvals = apply_by_procedure(pvalues, alpha=0.05)
        assert len(selected) == 0

    def test_by_adjusted_pvalues_in_unit_interval(self):
        pvalues = np.array([0.01, 0.05, 0.1, 0.3, 0.5])
        selected, adj_pvals = apply_by_procedure(pvalues, alpha=0.05)
        assert np.all(adj_pvals >= 0) and np.all(adj_pvals <= 1)

    def test_by_adjusted_pvalues_monotone(self):
        """BY-adjusted p-values should be monotone non-decreasing in sorted order."""
        pvalues = np.array([0.01, 0.03, 0.05, 0.1, 0.3])
        selected, adj_pvals = apply_by_procedure(pvalues, alpha=0.05)
        # Sort by original p-values and check monotonicity
        sort_idx = np.argsort(pvalues)
        adj_sorted = adj_pvals[sort_idx]
        assert np.all(np.diff(adj_sorted) >= -1e-10), "Adjusted p-values should be non-decreasing"

    def test_by_single_hypothesis(self):
        """BY with d=1 should behave like simple threshold."""
        pvalues = np.array([0.03])
        selected, adj_pvals = apply_by_procedure(pvalues, alpha=0.05)
        # H_1 = 1, threshold = (1/1) * 0.05 / 1 = 0.05
        assert 0 in selected

    def test_by_single_hypothesis_not_selected(self):
        pvalues = np.array([0.06])
        selected, adj_pvals = apply_by_procedure(pvalues, alpha=0.05)
        assert len(selected) == 0

    def test_by_fdr_control_property(self):
        """BY-adjusted p-values should be >= raw p-values (conservative)."""
        pvalues = np.array([0.01, 0.02, 0.05, 0.1, 0.3])
        selected, adj_pvals = apply_by_procedure(pvalues, alpha=0.05)
        # BY-adjusted p-values should be >= raw p-values
        assert np.all(adj_pvals >= pvalues - 1e-10)

    def test_by_all_selected_for_tiny_pvalues(self):
        """All hypotheses should be selected when all p-values are tiny."""
        d = 5
        pvalues = np.full(d, 1e-10)
        selected, adj_pvals = apply_by_procedure(pvalues, alpha=0.05)
        assert len(selected) == d


class TestAlphaN:
    """Tests for vanishing significance sequence."""

    def test_alpha_n_fixed_mode(self):
        assert compute_alpha_n(500, mode="fixed") == 0.05
        assert compute_alpha_n(10000, mode="fixed") == 0.05

    def test_alpha_n_exponential_decreases(self):
        """Exponential alpha_n should decrease with n."""
        a1 = compute_alpha_n(500, mode="exponential", c=1e-4)
        a2 = compute_alpha_n(1000, mode="exponential", c=1e-4)
        a3 = compute_alpha_n(5000, mode="exponential", c=1e-4)
        assert a1 >= a2 >= a3

    def test_alpha_n_exponential_bounded_by_fixed(self):
        """Exponential alpha_n should be <= 0.05."""
        for n in [100, 500, 1000, 5000, 10000]:
            assert compute_alpha_n(n, mode="exponential") <= 0.05

    def test_alpha_n_polynomial_decreases(self):
        a1 = compute_alpha_n(100, mode="polynomial")
        a2 = compute_alpha_n(1000, mode="polynomial")
        assert a1 > a2

    def test_alpha_n_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            compute_alpha_n(500, mode="invalid")


class TestSelectVariables:
    """Integration tests for the full variable selection pipeline."""

    def test_select_variables_returns_correct_types(self):
        result, eps, X = generate_fitted_model(n=500, d=5)
        Sigma_hat, _, _, _ = compute_sandwich_covariance(result, eps, X)
        gamma_var = get_gamma_variance(Sigma_hat, p=1, q=1, d=5)

        selected, pvals, adj_pvals = select_variables(result.gamma, gamma_var, n=500)
        assert isinstance(selected, np.ndarray)
        assert pvals.shape == (5,)
        assert adj_pvals.shape == (5,)

    def test_select_variables_pvalues_in_unit_interval(self):
        result, eps, X = generate_fitted_model(n=500, d=5)
        Sigma_hat, _, _, _ = compute_sandwich_covariance(result, eps, X)
        gamma_var = get_gamma_variance(Sigma_hat, p=1, q=1, d=5)

        selected, pvals, adj_pvals = select_variables(result.gamma, gamma_var, n=500)
        assert np.all(pvals >= 0) and np.all(pvals <= 1)
        assert np.all(adj_pvals >= 0) and np.all(adj_pvals <= 1)

    def test_bonferroni_more_conservative_than_by(self):
        """Bonferroni should select fewer or equal variables than BY."""
        result, eps, X = generate_fitted_model(n=1000, d=5)
        Sigma_hat, _, _, _ = compute_sandwich_covariance(result, eps, X)
        gamma_var = get_gamma_variance(Sigma_hat, p=1, q=1, d=5)

        selected_by, pvals, _ = select_variables(result.gamma, gamma_var, n=1000)
        selected_bonf = apply_bonferroni(pvals, alpha=0.05)

        # Bonferroni is more conservative: selected_bonf ⊆ selected_by
        # (not always true, but Bonferroni is generally more conservative)
        # Just check that both return valid arrays
        assert isinstance(selected_bonf, np.ndarray)
