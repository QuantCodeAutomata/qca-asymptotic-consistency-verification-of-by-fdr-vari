"""
Wald tests and Benjamini-Yekutieli FDR procedure for GARCH-X variable selection.

Implements:
1. One-sided Wald statistics: t_n(k) = sqrt(n) * gamma_hat_k / sqrt(var_hat(gamma_hat_k))
2. Boundary-adjusted p-values: pi_k = P(Z > |t_n(k)|) = 0.5 * P(chi_1^2 > t_n(k)^2)
3. Benjamini-Yekutieli step-up rule with harmonic correction H_d
4. Vanishing significance sequence alpha_n for asymptotic consistency

Custom — Context7 found no library equivalent for this exact boundary-null
BY testing pipeline for GARCH-X models.
"""

from __future__ import annotations

from typing import Optional, Set, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm, chi2


# ---------------------------------------------------------------------------
# Wald statistics
# ---------------------------------------------------------------------------

def compute_wald_statistics(
    gamma_hat: NDArray[np.float64],
    gamma_var: NDArray[np.float64],
    n: int,
) -> NDArray[np.float64]:
    """
    Compute one-sided Wald statistics for exogenous coefficients.

    t_n(k) = sqrt(n) * gamma_hat_k / sqrt(var_hat(gamma_hat_k))

    Parameters
    ----------
    gamma_hat : NDArray[np.float64]
        Estimated exogenous coefficients, shape (d,).
    gamma_var : NDArray[np.float64]
        Variance estimates for gamma_hat, shape (d,).
    n : int
        Sample size.

    Returns
    -------
    NDArray[np.float64]
        Wald statistics, shape (d,).
    """
    # Clip variance to avoid division by zero
    var_safe = np.maximum(gamma_var, 1e-20)
    return np.sqrt(n) * gamma_hat / np.sqrt(var_safe)


# ---------------------------------------------------------------------------
# Boundary-adjusted p-values
# ---------------------------------------------------------------------------

def compute_boundary_pvalues(
    wald_stats: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Compute boundary-null p-values for one-sided Wald tests.

    Under H0: gamma_k = 0 (boundary null), the test statistic has a
    chi-bar-square distribution. The p-value is:
        pi_k = 0.5 * P(chi_1^2 > t_n(k)^2) = P(Z > |t_n(k)|)

    This is the boundary-adjusted form, NOT the ordinary two-sided p-value.

    Parameters
    ----------
    wald_stats : NDArray[np.float64]
        Wald statistics t_n(k), shape (d,).

    Returns
    -------
    NDArray[np.float64]
        Boundary-adjusted p-values pi_k, shape (d,).
    """
    # pi_k = P(Z > |t_n(k)|) = 1 - Phi(|t_n(k)|)
    # Using scipy.stats.norm.sf for numerical precision
    return norm.sf(np.abs(wald_stats))


# ---------------------------------------------------------------------------
# Benjamini-Yekutieli step-up procedure
# ---------------------------------------------------------------------------

def harmonic_number(d: int) -> float:
    """
    Compute the d-th harmonic number H_d = sum_{l=1}^d 1/l.

    Parameters
    ----------
    d : int
        Upper limit.

    Returns
    -------
    float
        H_d value.
    """
    return float(np.sum(1.0 / np.arange(1, d + 1)))


def apply_by_procedure(
    pvalues: NDArray[np.float64],
    alpha: float,
) -> Tuple[NDArray[np.int64], NDArray[np.float64]]:
    """
    Apply the Benjamini-Yekutieli step-up multiple testing procedure.

    The BY procedure controls FDR under arbitrary dependence by using
    the harmonic correction H_d = sum_{l=1}^d 1/l.

    Step-up rule:
        Sort p-values: pi_(1) <= pi_(2) <= ... <= pi_(d)
        Find ell = max{k : pi_(k) <= (k/d) * alpha / H_d}
        Reject hypotheses 1, ..., ell (in sorted order)

    Parameters
    ----------
    pvalues : NDArray[np.float64]
        Raw p-values, shape (d,).
    alpha : float
        Nominal significance level.

    Returns
    -------
    selected_indices : NDArray[np.int64]
        Original indices of selected (rejected) hypotheses.
    adjusted_pvalues : NDArray[np.float64]
        BY-adjusted p-values (monotone), shape (d,).
    """
    d = len(pvalues)
    H_d = harmonic_number(d)

    # Sort p-values and track original indices
    sort_idx = np.argsort(pvalues)
    sorted_pvals = pvalues[sort_idx]

    # BY thresholds: (k/d) * alpha / H_d for k = 1, ..., d
    k_vals = np.arange(1, d + 1)
    thresholds = (k_vals / d) * alpha / H_d

    # Find the largest k such that pi_(k) <= threshold_k
    ell = 0
    for k in range(d, 0, -1):
        if sorted_pvals[k - 1] <= thresholds[k - 1]:
            ell = k
            break

    # Selected hypotheses: the first ell in sorted order
    if ell > 0:
        selected_sorted = sort_idx[:ell]
    else:
        selected_sorted = np.array([], dtype=np.int64)

    # Compute BY-adjusted p-values using the standard monotone formula:
    # p_tilde_(k) = min_{j >= k} { (d * H_d / j) * pi_(j) }, truncated at 1
    adjusted_sorted = np.zeros(d)
    for k in range(d - 1, -1, -1):
        adj = (d * H_d / (k + 1)) * sorted_pvals[k]
        if k == d - 1:
            adjusted_sorted[k] = min(adj, 1.0)
        else:
            adjusted_sorted[k] = min(adj, adjusted_sorted[k + 1], 1.0)

    # Map back to original order
    adjusted_pvalues = np.empty(d)
    adjusted_pvalues[sort_idx] = adjusted_sorted

    return selected_sorted.astype(np.int64), adjusted_pvalues


def compute_alpha_n(
    n: int,
    alpha_fixed: float = 0.05,
    c: float = 1e-4,
    mode: str = "exponential",
) -> float:
    """
    Compute the vanishing significance sequence alpha_n.

    The theorem requires alpha_n -> 0 as n -> infinity.

    Primary specification (exponential decay):
        alpha_n = min(0.05, exp(-c * n))
        where c is chosen small enough to keep values representable.

    Sensitivity check (polynomial decay):
        alpha_n = min(0.05, n^{-a})

    Parameters
    ----------
    n : int
        Sample size.
    alpha_fixed : float
        Fixed level for finite-sample simulations (default 0.05).
    c : float
        Decay constant for exponential mode (default 1e-4).
    mode : str
        'fixed' for finite-sample, 'exponential' for asymptotic theorem,
        'polynomial' for sensitivity check.

    Returns
    -------
    float
        Significance level alpha_n.
    """
    if mode == "fixed":
        return alpha_fixed
    elif mode == "exponential":
        # alpha_n = min(0.05, exp(-c * n))
        # c = 1e-4 keeps values representable for n up to 50000
        return min(alpha_fixed, float(np.exp(-c * n)))
    elif mode == "polynomial":
        # alpha_n = min(0.05, n^{-0.5}) as sensitivity check
        return min(alpha_fixed, float(n ** (-0.5)))
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'fixed', 'exponential', or 'polynomial'.")


# ---------------------------------------------------------------------------
# Full variable selection pipeline
# ---------------------------------------------------------------------------

def select_variables(
    gamma_hat: NDArray[np.float64],
    gamma_var: NDArray[np.float64],
    n: int,
    alpha: float = 0.05,
) -> Tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Full variable selection pipeline: Wald -> boundary p-values -> BY.

    Parameters
    ----------
    gamma_hat : NDArray[np.float64]
        Estimated exogenous coefficients, shape (d,).
    gamma_var : NDArray[np.float64]
        Variance estimates for gamma_hat, shape (d,).
    n : int
        Sample size.
    alpha : float
        Significance level (use alpha_n for asymptotic, 0.05 for finite-sample).

    Returns
    -------
    selected : NDArray[np.int64]
        Indices of selected covariates (0-indexed).
    pvalues : NDArray[np.float64]
        Raw boundary-adjusted p-values, shape (d,).
    adjusted_pvalues : NDArray[np.float64]
        BY-adjusted p-values, shape (d,).
    """
    wald_stats = compute_wald_statistics(gamma_hat, gamma_var, n)
    pvalues = compute_boundary_pvalues(wald_stats)
    selected, adjusted_pvalues = apply_by_procedure(pvalues, alpha)
    return selected, pvalues, adjusted_pvalues


# ---------------------------------------------------------------------------
# Bonferroni comparison (sensitivity benchmark)
# ---------------------------------------------------------------------------

def apply_bonferroni(
    pvalues: NDArray[np.float64],
    alpha: float,
) -> NDArray[np.int64]:
    """
    Apply Bonferroni correction as a sensitivity benchmark.

    Rejects H_k if pi_k <= alpha / d.

    Parameters
    ----------
    pvalues : NDArray[np.float64]
        Raw p-values, shape (d,).
    alpha : float
        Nominal significance level.

    Returns
    -------
    NDArray[np.int64]
        Indices of selected covariates.
    """
    d = len(pvalues)
    threshold = alpha / d
    return np.where(pvalues <= threshold)[0].astype(np.int64)
