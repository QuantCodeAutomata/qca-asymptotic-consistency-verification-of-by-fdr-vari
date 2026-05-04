"""
Experiment 3: Empirical replication on S&P 500 daily volatility with nine
macro-financial and commodity covariates.

Fits GARCH(1,1)-X to S&P 500 daily log returns with nine candidate exogenous
covariates, applies BY-FDR variable selection, and compares null, full, and
selected models by AIC/BIC.

Expected outcomes:
- NASDAQ and crude oil selected at BY-adjusted 0.05 level
- Steel marginal (adjusted p ≈ 0.07)
- Selected model more parsimonious than full model
"""

from __future__ import annotations

import os
import sys
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.garchx import fit_garchx, GARCHXResult
from src.inference.sandwich import compute_sandwich_covariance, get_gamma_variance
from src.inference.tests import (
    compute_wald_statistics,
    compute_boundary_pvalues,
    apply_by_procedure,
    apply_bonferroni,
)
from src.metrics.ic import compute_model_ic

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

ALPHA = 0.05
COVARIATE_NAMES = ["NASDAQ", "DowJones", "CrudeOil", "NatGas", "Gold",
                   "Palladium", "Rice", "Steel", "Wheat"]


def load_data() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load processed S&P 500 data for GARCH-X estimation.

    Returns
    -------
    eps : np.ndarray
        S&P 500 log returns (response), shape (n,).
    X : np.ndarray
        Lagged exogenous covariate matrix, shape (n, 9).
    covariate_names : List[str]
        Names of the nine covariates.
    """
    processed_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "processed", "sp500_garchx_data.csv"
    )

    if not os.path.exists(processed_path):
        print("Processed data not found. Downloading...")
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
        from download_data import load_or_download
        df = load_or_download()
    else:
        df = pd.read_csv(processed_path, index_col="date", parse_dates=True)

    # Extract response
    eps = df["returns"].values.astype(np.float64)

    # Extract lagged covariates
    lag_cols = [f"{name}_lag1" for name in COVARIATE_NAMES]
    available_cols = [c for c in lag_cols if c in df.columns]

    if len(available_cols) < len(lag_cols):
        missing = set(lag_cols) - set(available_cols)
        warnings.warn(f"Missing covariate columns: {missing}")

    X = df[available_cols].values.astype(np.float64)
    cov_names = [c.replace("_lag1", "") for c in available_cols]

    print(f"Data loaded: n={len(eps)}, d={X.shape[1]}")
    print(f"Covariates: {cov_names}")
    print(f"Date range: {df.index[0].date()} to {df.index[-1].date()}")

    return eps, X, cov_names


def scale_covariates(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scale covariates by their sample median to improve optimization stability.

    Preserves positivity. Scaling is documented and applied consistently.

    Parameters
    ----------
    X : np.ndarray
        Covariate matrix, shape (n, d).

    Returns
    -------
    X_scaled : np.ndarray
        Scaled covariate matrix.
    scale_factors : np.ndarray
        Median scale factors, shape (d,).
    """
    scale_factors = np.median(X, axis=0)
    scale_factors = np.maximum(scale_factors, 1e-10)  # avoid division by zero
    X_scaled = X / scale_factors
    return X_scaled, scale_factors


def fit_full_model(
    eps: np.ndarray,
    X: np.ndarray,
    p: int = 1,
    q: int = 1,
) -> GARCHXResult:
    """
    Fit the full GARCH(1,1)-X model with all nine covariates.

    Parameters
    ----------
    eps : np.ndarray
        Response series.
    X : np.ndarray
        Lagged covariate matrix.
    p : int
        ARCH order.
    q : int
        GARCH order.

    Returns
    -------
    GARCHXResult
        Fitted model result.
    """
    print(f"\nFitting full GARCH({p},{q})-X model with {X.shape[1]} covariates...")
    result = fit_garchx(eps, X, p=p, q=q, n_restarts=5, seed=42)
    print(f"  Converged: {result.converged}")
    print(f"  Log-likelihood: {result.loglik:.4f}")
    print(f"  AIC: {result.aic():.4f}, BIC: {result.bic():.4f}")
    return result


def run_variable_selection(
    result: GARCHXResult,
    eps: np.ndarray,
    X: np.ndarray,
    covariate_names: List[str],
    alpha: float = ALPHA,
) -> pd.DataFrame:
    """
    Run BY-FDR variable selection on the fitted GARCH-X model.

    Parameters
    ----------
    result : GARCHXResult
        Fitted full model.
    eps : np.ndarray
        Response series.
    X : np.ndarray
        Lagged covariate matrix.
    covariate_names : List[str]
        Names of covariates.
    alpha : float
        Significance level.

    Returns
    -------
    pd.DataFrame
        Results table with estimates, test statistics, and p-values.
    """
    n = result.n_obs
    p = result.p
    q = result.q
    d = result.d

    print("\nComputing sandwich covariance...")
    Sigma_hat, J_hat, I_hat, regularized = compute_sandwich_covariance(result, eps, X)
    if regularized:
        print("  WARNING: Regularization applied to J_hat")

    gamma_var = get_gamma_variance(Sigma_hat, p, q, d)
    gamma_se = np.sqrt(np.maximum(gamma_var, 1e-20))

    print("Computing Wald statistics and p-values...")
    wald_stats = compute_wald_statistics(result.gamma, gamma_var, n)
    pvalues = compute_boundary_pvalues(wald_stats)
    selected_by, adj_pvalues = apply_by_procedure(pvalues, alpha)
    selected_bonf = apply_bonferroni(pvalues, alpha)

    # Build results table
    rows = []
    for k, name in enumerate(covariate_names):
        rows.append({
            "covariate": name,
            "gamma_hat": result.gamma[k],
            "std_error": gamma_se[k],
            "wald_stat": wald_stats[k],
            "raw_pvalue": pvalues[k],
            "by_adj_pvalue": adj_pvalues[k],
            "selected_by": k in selected_by,
            "selected_bonf": k in selected_bonf,
        })

    df_results = pd.DataFrame(rows)
    df_results = df_results.sort_values("raw_pvalue")

    print(f"\nSelected by BY (alpha={alpha}): {[covariate_names[k] for k in selected_by]}")
    print(f"Selected by Bonferroni: {[covariate_names[k] for k in selected_bonf]}")

    return df_results, selected_by


def compare_models(
    eps: np.ndarray,
    X: np.ndarray,
    X_scaled: np.ndarray,
    selected_by: np.ndarray,
    covariate_names: List[str],
    p: int = 1,
    q: int = 1,
) -> pd.DataFrame:
    """
    Fit and compare null, full, selected, and selected+marginal models.

    Parameters
    ----------
    eps : np.ndarray
        Response series.
    X : np.ndarray
        Full covariate matrix (unscaled).
    X_scaled : np.ndarray
        Scaled covariate matrix.
    selected_by : np.ndarray
        Indices of BY-selected covariates.
    covariate_names : List[str]
        Names of covariates.
    p : int
        ARCH order.
    q : int
        GARCH order.

    Returns
    -------
    pd.DataFrame
        Model comparison table.
    """
    n = len(eps)
    d = X_scaled.shape[1]

    models = {}

    # (a) Null model: no exogenous covariates
    print("\nFitting null model...")
    X_null = np.zeros((n, 0))
    null_result = fit_garchx(eps, X_null, p=p, q=q, seed=42)
    models["null"] = null_result

    # (b) Full model: all nine covariates
    print("Fitting full model...")
    full_result = fit_garchx(eps, X_scaled, p=p, q=q, seed=42)
    models["full"] = full_result

    # (c) Selected model: NASDAQ and crude oil (indices from BY selection)
    if len(selected_by) > 0:
        print(f"Fitting selected model ({[covariate_names[k] for k in selected_by]})...")
        X_sel = X_scaled[:, selected_by]
        sel_result = fit_garchx(eps, X_sel, p=p, q=q, seed=42)
        models["selected"] = sel_result
    else:
        print("No variables selected; selected model = null model")
        models["selected"] = null_result

    # (d) Selected + marginal (NASDAQ, crude oil, steel)
    # Find steel index
    steel_idx = None
    for k, name in enumerate(covariate_names):
        if name.lower() == "steel":
            steel_idx = k
            break

    if steel_idx is not None and steel_idx not in selected_by:
        sel_plus_idx = np.append(selected_by, steel_idx)
        print(f"Fitting selected+marginal model ({[covariate_names[k] for k in sel_plus_idx]})...")
        X_sel_plus = X_scaled[:, sel_plus_idx]
        sel_plus_result = fit_garchx(eps, X_sel_plus, p=p, q=q, seed=42)
        models["selected_plus_steel"] = sel_plus_result

    # Build comparison table
    rows = []
    for model_name, res in models.items():
        ic = compute_model_ic(res)
        rows.append({
            "model": model_name,
            "n_params": ic["n_params"],
            "loglik": ic["loglik"],
            "aic": ic["aic"],
            "bic": ic["bic"],
        })

    df_compare = pd.DataFrame(rows)
    return df_compare


def plot_results(
    df_selection: pd.DataFrame,
    df_compare: pd.DataFrame,
    eps: np.ndarray,
    full_result: GARCHXResult,
    save_dir: str = RESULTS_DIR,
) -> None:
    """
    Create visualization plots for exp_3 results.

    Parameters
    ----------
    df_selection : pd.DataFrame
        Variable selection results table.
    df_compare : pd.DataFrame
        Model comparison table.
    eps : np.ndarray
        Response series.
    full_result : GARCHXResult
        Fitted full model.
    save_dir : str
        Directory to save plots.
    """
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 1: BY-adjusted p-values
    ax = axes[0, 0]
    df_sorted = df_selection.sort_values("by_adj_pvalue")
    colors = ["green" if sel else "steelblue" for sel in df_sorted["selected_by"]]
    bars = ax.barh(df_sorted["covariate"], df_sorted["by_adj_pvalue"], color=colors)
    ax.axvline(x=ALPHA, color="red", linestyle="--", label=f"α={ALPHA}")
    ax.set_xlabel("BY-Adjusted P-value")
    ax.set_title("BY-Adjusted P-values for Exogenous Coefficients\n(green = selected)")
    ax.legend()

    # Plot 2: Gamma estimates with confidence intervals
    ax = axes[0, 1]
    df_sorted2 = df_selection.sort_values("gamma_hat", ascending=False)
    y_pos = np.arange(len(df_sorted2))
    ax.barh(y_pos, df_sorted2["gamma_hat"], xerr=1.96 * df_sorted2["std_error"],
            color=["green" if sel else "steelblue" for sel in df_sorted2["selected_by"]],
            alpha=0.7, capsize=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted2["covariate"])
    ax.axvline(x=0, color="black", linestyle="-", linewidth=0.5)
    ax.set_xlabel("Estimated γ (with 95% CI)")
    ax.set_title("Estimated Exogenous Coefficients\n(green = selected by BY)")

    # Plot 3: AIC/BIC comparison
    ax = axes[1, 0]
    x = np.arange(len(df_compare))
    width = 0.35
    ax.bar(x - width/2, df_compare["aic"], width, label="AIC", color="steelblue", alpha=0.8)
    ax.bar(x + width/2, df_compare["bic"], width, label="BIC", color="orange", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(df_compare["model"], rotation=15)
    ax.set_ylabel("Information Criterion")
    ax.set_title("Model Comparison: AIC and BIC")
    ax.legend()

    # Plot 4: Conditional variance from full model
    ax = axes[1, 1]
    sigma = np.sqrt(full_result.sigma2)
    ax.plot(sigma, linewidth=0.5, color="steelblue", alpha=0.8)
    ax.set_xlabel("Time (trading days)")
    ax.set_ylabel("Conditional Std Dev (σ_t)")
    ax.set_title("Fitted Conditional Volatility — Full GARCH(1,1)-X Model")

    plt.suptitle("Exp 3: S&P 500 GARCH-X Variable Selection (BY-FDR)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "exp3_results.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Plot saved to {save_dir}/exp3_results.png")


def save_results(
    df_selection: pd.DataFrame,
    df_compare: pd.DataFrame,
    save_dir: str = RESULTS_DIR,
) -> None:
    """Save results to CSV files."""
    df_selection.to_csv(os.path.join(save_dir, "exp3_selection_results.csv"), index=False)
    df_compare.to_csv(os.path.join(save_dir, "exp3_model_comparison.csv"), index=False)
    print(f"Results saved to {save_dir}")


def run_exp3() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the full empirical experiment.

    Returns
    -------
    df_selection : pd.DataFrame
        Variable selection results.
    df_compare : pd.DataFrame
        Model comparison results.
    """
    print("=" * 70)
    print("Experiment 3: S&P 500 GARCH-X Empirical Application")
    print("=" * 70)

    # Load data
    eps, X, covariate_names = load_data()

    # Scale covariates for numerical stability
    X_scaled, scale_factors = scale_covariates(X)
    print(f"\nCovariate scale factors (medians):")
    for name, sf in zip(covariate_names, scale_factors):
        print(f"  {name}: {sf:.4f}")

    # Fit full model
    full_result = fit_full_model(eps, X_scaled)

    # Variable selection
    df_selection, selected_by = run_variable_selection(
        full_result, eps, X_scaled, covariate_names
    )

    print("\nVariable Selection Results:")
    print(df_selection.to_string(index=False))

    # Model comparison
    df_compare = compare_models(eps, X, X_scaled, selected_by, covariate_names)

    print("\nModel Comparison:")
    print(df_compare.to_string(index=False))

    # Sensitivity check: alternative alpha levels
    print("\nSensitivity check at alpha=0.10:")
    _, adj_pvalues_10 = apply_by_procedure(
        df_selection.sort_index()["raw_pvalue"].values, alpha=0.10
    )

    # Plots
    plot_results(df_selection, df_compare, eps, full_result)

    # Save
    save_results(df_selection, df_compare)

    # Paper benchmark comparison
    print("\n" + "=" * 60)
    print("Paper Benchmark Comparison:")
    print("Expected: NASDAQ and CrudeOil selected (adj p ≈ 0.046)")
    print("Expected: Steel marginal (adj p ≈ 0.071)")
    print("=" * 60)
    for _, row in df_selection.iterrows():
        marker = "*** SELECTED ***" if row["selected_by"] else ""
        print(f"  {row['covariate']:12s}: adj_p={row['by_adj_pvalue']:.4f} {marker}")

    return df_selection, df_compare


if __name__ == "__main__":
    df_selection, df_compare = run_exp3()
    print("\nExp 3 complete.")
