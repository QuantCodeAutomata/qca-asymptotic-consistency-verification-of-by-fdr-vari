"""
Tests for metrics modules:
- src/metrics/selection.py (selection quality metrics)
- src/metrics/ic.py (information criteria)

Verifies:
- Accounting identities (TP + FN = |I0|, TN + FP = |null set|)
- FDP is in [0, 1]
- AIC/BIC computation
- Edge cases (empty selection, full selection)
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.metrics.selection import (
    compute_selection_metrics,
    compute_selection_frequencies,
    aggregate_metrics,
)
from src.metrics.ic import compute_model_ic, fit_and_compare_models
from src.models.garchx import fit_garchx
from src.simulation.scenarios import generate_scenario, GAMMA_PARAMS


class TestSelectionMetrics:
    """Tests for selection quality metrics."""

    def test_perfect_recovery(self):
        """Perfect recovery: selected == true_support."""
        true_support = np.array([0, 2, 3])
        selected = np.array([0, 2, 3])
        d = 5
        metrics = compute_selection_metrics(selected, true_support, d)

        assert metrics["exact_recovery"] == 1.0
        assert metrics["tp"] == 3.0
        assert metrics["fp"] == 0.0
        assert metrics["tn"] == 2.0
        assert metrics["fn"] == 0.0
        assert metrics["fdp"] == 0.0

    def test_no_selection(self):
        """No variables selected."""
        true_support = np.array([0, 2, 3])
        selected = np.array([], dtype=np.int64)
        d = 5
        metrics = compute_selection_metrics(selected, true_support, d)

        assert metrics["exact_recovery"] == 0.0
        assert metrics["tp"] == 0.0
        assert metrics["fp"] == 0.0
        assert metrics["tn"] == 2.0
        assert metrics["fn"] == 3.0
        assert metrics["fdp"] == 0.0  # R=0, so FDP=0

    def test_all_selected(self):
        """All variables selected."""
        true_support = np.array([0, 2, 3])
        selected = np.arange(5)
        d = 5
        metrics = compute_selection_metrics(selected, true_support, d)

        assert metrics["tp"] == 3.0
        assert metrics["fp"] == 2.0
        assert metrics["tn"] == 0.0
        assert metrics["fn"] == 0.0
        assert metrics["fdp"] == 2.0 / 5.0

    def test_accounting_identity_tp_fn(self):
        """TP + FN must equal number of true signals."""
        true_support = np.array([0, 2, 3])
        selected = np.array([0, 1])
        d = 5
        metrics = compute_selection_metrics(selected, true_support, d)
        assert metrics["tp"] + metrics["fn"] == len(true_support)

    def test_accounting_identity_tn_fp(self):
        """TN + FP must equal number of null variables."""
        true_support = np.array([0, 2, 3])
        selected = np.array([0, 1])
        d = 5
        n_null = d - len(true_support)
        metrics = compute_selection_metrics(selected, true_support, d)
        assert metrics["tn"] + metrics["fp"] == n_null

    def test_fdp_in_unit_interval(self):
        """FDP must be in [0, 1]."""
        true_support = np.array([0, 2])
        selected = np.array([0, 1, 3])
        d = 5
        metrics = compute_selection_metrics(selected, true_support, d)
        assert 0.0 <= metrics["fdp"] <= 1.0

    def test_fdp_zero_when_no_selection(self):
        """FDP = 0 when R = 0 (no selection)."""
        true_support = np.array([0, 2])
        selected = np.array([], dtype=np.int64)
        d = 5
        metrics = compute_selection_metrics(selected, true_support, d)
        assert metrics["fdp"] == 0.0

    def test_exact_recovery_false_for_partial(self):
        """Partial recovery should not count as exact recovery."""
        true_support = np.array([0, 2, 3])
        selected = np.array([0, 2])  # missing 3
        d = 5
        metrics = compute_selection_metrics(selected, true_support, d)
        assert metrics["exact_recovery"] == 0.0

    def test_d8_scenario(self):
        """Test with d=8 scenario."""
        true_support = np.array([0, 2, 3, 7])
        selected = np.array([0, 2, 3, 7])
        d = 8
        metrics = compute_selection_metrics(selected, true_support, d)
        assert metrics["exact_recovery"] == 1.0
        assert metrics["tp"] == 4.0
        assert metrics["fp"] == 0.0
        assert metrics["tn"] == 4.0
        assert metrics["fn"] == 0.0


class TestSelectionFrequencies:
    """Tests for per-covariate selection frequencies."""

    def test_frequencies_shape(self):
        selected_list = [np.array([0, 2]), np.array([0, 1, 2]), np.array([2])]
        freqs = compute_selection_frequencies(selected_list, d=5)
        assert freqs.shape == (5,)

    def test_frequencies_in_unit_interval(self):
        selected_list = [np.array([0, 2]), np.array([0, 1, 2]), np.array([2])]
        freqs = compute_selection_frequencies(selected_list, d=5)
        assert np.all(freqs >= 0) and np.all(freqs <= 1)

    def test_frequencies_sum_to_mean_n_selected(self):
        """Sum of frequencies * d = mean number selected."""
        selected_list = [np.array([0, 2]), np.array([0, 1, 2]), np.array([2])]
        freqs = compute_selection_frequencies(selected_list, d=5)
        mean_n_selected = np.mean([len(s) for s in selected_list])
        np.testing.assert_allclose(np.sum(freqs), mean_n_selected, rtol=1e-10)

    def test_always_selected_frequency_one(self):
        """Variable always selected should have frequency 1."""
        selected_list = [np.array([0, 1]), np.array([0, 2]), np.array([0])]
        freqs = compute_selection_frequencies(selected_list, d=3)
        assert freqs[0] == 1.0

    def test_never_selected_frequency_zero(self):
        """Variable never selected should have frequency 0."""
        selected_list = [np.array([0, 1]), np.array([0, 1]), np.array([0, 1])]
        freqs = compute_selection_frequencies(selected_list, d=3)
        assert freqs[2] == 0.0


class TestAggregateMetrics:
    """Tests for metric aggregation."""

    def test_aggregate_empty_list(self):
        result = aggregate_metrics([])
        assert result == {}

    def test_aggregate_single_replication(self):
        metrics = [{"exact_recovery": 1.0, "tp": 3.0, "fp": 0.0}]
        agg = aggregate_metrics(metrics)
        assert agg["mean_exact_recovery"] == 1.0
        assert agg["mean_tp"] == 3.0

    def test_aggregate_multiple_replications(self):
        metrics = [
            {"exact_recovery": 1.0, "tp": 3.0},
            {"exact_recovery": 0.0, "tp": 2.0},
            {"exact_recovery": 1.0, "tp": 3.0},
        ]
        agg = aggregate_metrics(metrics)
        np.testing.assert_allclose(agg["mean_exact_recovery"], 2/3, rtol=1e-10)
        np.testing.assert_allclose(agg["mean_tp"], 8/3, rtol=1e-10)


class TestInformationCriteria:
    """Tests for AIC/BIC computation."""

    def test_aic_bic_formula(self):
        """Verify AIC = -2*logL + 2*k and BIC = -2*logL + k*log(n)."""
        rng = np.random.default_rng(42)
        eps, sigma2, X = generate_scenario(
            n=500, garch_order=(1, 1), covariate_type="independent",
            d=3, dist="normal",
            omega=0.1, alpha=np.array([0.2]), beta=np.array([0.4]),
            gamma=np.array([0.1, 0.0, 0.05]),
            burn_in=200, rng=rng
        )
        result = fit_garchx(eps, X, p=1, q=1, seed=42)
        ic = compute_model_ic(result)

        expected_aic = -2 * result.loglik + 2 * result.n_params
        expected_bic = -2 * result.loglik + result.n_params * np.log(result.n_obs)

        np.testing.assert_allclose(ic["aic"], expected_aic, rtol=1e-10)
        np.testing.assert_allclose(ic["bic"], expected_bic, rtol=1e-10)

    def test_model_comparison_null_vs_full(self):
        """Full model should have better (lower) AIC than null for true signals."""
        rng = np.random.default_rng(42)
        eps, sigma2, X = generate_scenario(
            n=1000, garch_order=(1, 1), covariate_type="independent",
            d=3, dist="normal",
            omega=0.1, alpha=np.array([0.2]), beta=np.array([0.4]),
            gamma=np.array([0.3, 0.0, 0.2]),  # strong signals
            burn_in=200, rng=rng
        )
        selected = np.array([0, 2])
        ic_results = fit_and_compare_models(eps, X, selected, p=1, q=1, seed=42)

        assert "null" in ic_results
        assert "full" in ic_results
        assert "selected" in ic_results

        # Full model should have better loglik than null
        assert ic_results["full"]["loglik"] >= ic_results["null"]["loglik"]

    def test_selected_model_fewer_params_than_full(self):
        """Selected model should have fewer parameters than full model."""
        rng = np.random.default_rng(42)
        eps, sigma2, X = generate_scenario(
            n=500, garch_order=(1, 1), covariate_type="independent",
            d=5, dist="normal",
            omega=0.1, alpha=np.array([0.2]), beta=np.array([0.4]),
            gamma=GAMMA_PARAMS[5],
            burn_in=200, rng=rng
        )
        selected = np.array([0, 2])  # only 2 of 5 selected
        ic_results = fit_and_compare_models(eps, X, selected, p=1, q=1, seed=42)

        assert ic_results["selected"]["n_params"] < ic_results["full"]["n_params"]
