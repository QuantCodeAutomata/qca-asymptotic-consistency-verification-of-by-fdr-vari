"""
Monte Carlo runner for GARCH-X variable selection experiments.

Provides parallel execution of Monte Carlo replications across
configuration cells using joblib for parallelization.
"""

from __future__ import annotations

import traceback
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from joblib import Parallel, delayed

from src.simulation.scenarios import (
    generate_scenario,
    SCENARIO_PARAMS,
    GAMMA_PARAMS,
    TRUE_SUPPORT,
)
from src.models.garchx import fit_garchx
from src.inference.sandwich import compute_sandwich_covariance, get_gamma_variance
from src.inference.tests import select_variables, compute_alpha_n, apply_bonferroni
from src.metrics.selection import compute_selection_metrics


def run_single_replication(
    rep_id: int,
    n: int,
    garch_order: Tuple[int, int],
    covariate_type: str,
    d: int,
    dist: str,
    omega: float,
    alpha_garch: NDArray[np.float64],
    beta_garch: NDArray[np.float64],
    gamma_true: NDArray[np.float64],
    true_support: NDArray[np.int64],
    alpha_level: float,
    burn_in: int = 1000,
    base_seed: int = 42,
    compute_ic: bool = False,
    n_restarts: int = 1,
    extra_alpha_levels: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Run a single Monte Carlo replication.

    Parameters
    ----------
    rep_id : int
        Replication index (used for seeding).
    n : int
        Sample size.
    garch_order : Tuple[int, int]
        (p, q) GARCH order.
    covariate_type : str
        'independent' or 'correlated'.
    d : int
        Number of covariates.
    dist : str
        Innovation distribution.
    omega : float
        True GARCH-X intercept.
    alpha_garch : NDArray
        True ARCH coefficients.
    beta_garch : NDArray
        True GARCH coefficients.
    gamma_true : NDArray
        True exogenous coefficients.
    true_support : NDArray[np.int64]
        Indices of truly nonzero gamma.
    alpha_level : float
        Primary significance level for BY procedure.
    burn_in : int
        Burn-in observations.
    base_seed : int
        Base random seed.
    compute_ic : bool
        Whether to compute AIC/BIC for model comparison.
    n_restarts : int
        Number of QMLE restarts.
    extra_alpha_levels : List[float], optional
        Additional alpha levels to evaluate BY selection (no extra estimation cost).

    Returns
    -------
    Dict[str, Any]
        Replication results including metrics and selection info.
    """
    seed = base_seed + rep_id * 1000
    rng = np.random.default_rng(seed)

    p, q = garch_order

    try:
        # Generate data
        eps, sigma2_true, X_lagged = generate_scenario(
            n=n,
            garch_order=garch_order,
            covariate_type=covariate_type,
            d=d,
            dist=dist,
            omega=omega,
            alpha=alpha_garch,
            beta=beta_garch,
            gamma=gamma_true,
            burn_in=burn_in,
            rng=rng,
        )

        # Fit full GARCH-X model
        result = fit_garchx(
            eps=eps,
            X=X_lagged,
            p=p,
            q=q,
            seed=seed + 1,
            n_restarts=n_restarts,
        )

        if not result.converged:
            warnings.warn(f"Rep {rep_id}: optimization did not converge", RuntimeWarning)

        # Compute sandwich covariance
        Sigma_hat, J_hat, I_hat, regularized = compute_sandwich_covariance(
            result=result,
            eps=eps,
            X=X_lagged,
        )

        gamma_var = get_gamma_variance(Sigma_hat, p, q, d)

        # Variable selection via BY (primary alpha level)
        selected, pvalues, adj_pvalues = select_variables(
            gamma_hat=result.gamma,
            gamma_var=gamma_var,
            n=n,
            alpha=alpha_level,
        )

        # Bonferroni comparison
        selected_bonf = apply_bonferroni(pvalues, alpha_level)

        # Compute selection metrics
        metrics = compute_selection_metrics(selected, true_support, d)
        metrics_bonf = compute_selection_metrics(selected_bonf, true_support, d)

        # Per-covariate selection indicator
        sel_indicator = np.zeros(d)
        sel_indicator[selected] = 1.0

        result_dict = {
            "rep_id": rep_id,
            "converged": result.converged,
            "regularized": regularized,
            "n_floor_hits": result.n_sigma2_floor_hits,
            "gamma_hat": result.gamma.copy(),
            "gamma_var": gamma_var.copy(),
            "pvalues": pvalues.copy(),
            "adj_pvalues": adj_pvalues.copy(),
            "selected": selected.copy(),
            "selected_bonf": selected_bonf.copy(),
            "sel_indicator": sel_indicator.copy(),
            "metrics_by": metrics,
            "metrics_bonf": metrics_bonf,
            "loglik": result.loglik,
            "aic": result.aic(),
            "bic": result.bic(),
            "failed": False,
        }

        # Extra alpha levels (free — reuse pvalues, no re-estimation)
        if extra_alpha_levels:
            extra_results = {}
            for a in extra_alpha_levels:
                sel_a, _, adj_a = select_variables(
                    gamma_hat=result.gamma,
                    gamma_var=gamma_var,
                    n=n,
                    alpha=a,
                )
                sel_ind_a = np.zeros(d)
                sel_ind_a[sel_a] = 1.0
                extra_results[a] = {
                    "selected": sel_a.copy(),
                    "sel_indicator": sel_ind_a.copy(),
                    "metrics_by": compute_selection_metrics(sel_a, true_support, d),
                }
            result_dict["extra_alpha"] = extra_results

        # Optionally compute IC for model comparison
        if compute_ic:
            from src.metrics.ic import fit_and_compare_models
            ic_results = fit_and_compare_models(
                eps=eps,
                X=X_lagged,
                selected_indices=selected,
                p=p,
                q=q,
                seed=seed + 2,
            )
            result_dict["ic_comparison"] = ic_results

        return result_dict

    except Exception as e:
        return {
            "rep_id": rep_id,
            "failed": True,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


def run_monte_carlo(
    n: int,
    garch_order: Tuple[int, int],
    covariate_type: str,
    d: int,
    dist: str,
    omega: float,
    alpha_garch: NDArray[np.float64],
    beta_garch: NDArray[np.float64],
    gamma_true: NDArray[np.float64],
    true_support: NDArray[np.int64],
    n_reps: int = 500,
    alpha_level: float = 0.05,
    burn_in: int = 1000,
    base_seed: int = 42,
    n_jobs: int = -1,
    compute_ic: bool = False,
    n_restarts: int = 1,
    extra_alpha_levels: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Run a full Monte Carlo experiment for one configuration cell.

    Parameters
    ----------
    n : int
        Sample size.
    garch_order : Tuple[int, int]
        (p, q) GARCH order.
    covariate_type : str
        'independent' or 'correlated'.
    d : int
        Number of covariates.
    dist : str
        Innovation distribution.
    omega : float
        True GARCH-X intercept.
    alpha_garch : NDArray
        True ARCH coefficients.
    beta_garch : NDArray
        True GARCH coefficients.
    gamma_true : NDArray
        True exogenous coefficients.
    true_support : NDArray[np.int64]
        Indices of truly nonzero gamma.
    n_reps : int
        Number of Monte Carlo replications.
    alpha_level : float
        Primary significance level.
    burn_in : int
        Burn-in observations.
    base_seed : int
        Base random seed.
    n_jobs : int
        Number of parallel jobs (-1 = all CPUs).
    compute_ic : bool
        Whether to compute IC for model comparison.
    n_restarts : int
        Number of QMLE restarts.
    extra_alpha_levels : List[float], optional
        Additional alpha levels for BY selection (no extra estimation cost).

    Returns
    -------
    Dict[str, Any]
        Aggregated results over replications.
    """
    rep_results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(run_single_replication)(
            rep_id=i,
            n=n,
            garch_order=garch_order,
            covariate_type=covariate_type,
            d=d,
            dist=dist,
            omega=omega,
            alpha_garch=alpha_garch,
            beta_garch=beta_garch,
            gamma_true=gamma_true,
            true_support=true_support,
            alpha_level=alpha_level,
            burn_in=burn_in,
            base_seed=base_seed,
            compute_ic=compute_ic,
            n_restarts=n_restarts,
            extra_alpha_levels=extra_alpha_levels,
        )
        for i in range(n_reps)
    )

    # Separate successful and failed replications
    successful = [r for r in rep_results if not r.get("failed", False)]
    failed = [r for r in rep_results if r.get("failed", False)]

    n_failed = len(failed)
    n_success = len(successful)

    if n_success == 0:
        return {
            "n_reps": n_reps,
            "n_failed": n_failed,
            "n_success": 0,
            "error": "All replications failed",
        }

    # Aggregate metrics
    metrics_by_list = [r["metrics_by"] for r in successful]
    metrics_bonf_list = [r["metrics_bonf"] for r in successful]

    # Selection frequencies
    sel_indicators = np.array([r["sel_indicator"] for r in successful])
    sel_freq = sel_indicators.mean(axis=0)

    # Aggregate BY metrics
    agg_by = {
        "mean_exact_recovery": np.mean([m["exact_recovery"] for m in metrics_by_list]),
        "mean_tp": np.mean([m["tp"] for m in metrics_by_list]),
        "mean_fp": np.mean([m["fp"] for m in metrics_by_list]),
        "mean_tn": np.mean([m["tn"] for m in metrics_by_list]),
        "mean_fn": np.mean([m["fn"] for m in metrics_by_list]),
        "mean_fdp": np.mean([m["fdp"] for m in metrics_by_list]),
        "mean_n_selected": np.mean([m["n_selected"] for m in metrics_by_list]),
    }

    # Aggregate Bonferroni metrics
    agg_bonf = {
        "mean_exact_recovery": np.mean([m["exact_recovery"] for m in metrics_bonf_list]),
        "mean_tp": np.mean([m["tp"] for m in metrics_bonf_list]),
        "mean_fp": np.mean([m["fp"] for m in metrics_bonf_list]),
        "mean_fdp": np.mean([m["fdp"] for m in metrics_bonf_list]),
    }

    # IC comparison
    ic_summary = {}
    if compute_ic and "ic_comparison" in successful[0]:
        for model_name in ["null", "full", "selected"]:
            aic_vals = [r["ic_comparison"][model_name]["aic"] for r in successful
                        if "ic_comparison" in r and not np.isnan(r["ic_comparison"][model_name]["aic"])]
            bic_vals = [r["ic_comparison"][model_name]["bic"] for r in successful
                        if "ic_comparison" in r and not np.isnan(r["ic_comparison"][model_name]["bic"])]
            ic_summary[model_name] = {
                "mean_aic": np.mean(aic_vals) if aic_vals else np.nan,
                "mean_bic": np.mean(bic_vals) if bic_vals else np.nan,
            }

    # Aggregate extra alpha levels
    extra_agg: Dict[float, Dict[str, Any]] = {}
    if extra_alpha_levels:
        for a in extra_alpha_levels:
            reps_with_extra = [r for r in successful if "extra_alpha" in r and a in r["extra_alpha"]]
            if reps_with_extra:
                m_list = [r["extra_alpha"][a]["metrics_by"] for r in reps_with_extra]
                si_list = np.array([r["extra_alpha"][a]["sel_indicator"] for r in reps_with_extra])
                extra_agg[a] = {
                    "mean_exact_recovery": np.mean([m["exact_recovery"] for m in m_list]),
                    "mean_tp": np.mean([m["tp"] for m in m_list]),
                    "mean_fp": np.mean([m["fp"] for m in m_list]),
                    "mean_tn": np.mean([m["tn"] for m in m_list]),
                    "mean_fn": np.mean([m["fn"] for m in m_list]),
                    "mean_fdp": np.mean([m["fdp"] for m in m_list]),
                    "mean_n_selected": np.mean([m["n_selected"] for m in m_list]),
                    "sel_freq": si_list.mean(axis=0),
                }

    return {
        "n_reps": n_reps,
        "n_failed": n_failed,
        "n_success": n_success,
        "failure_rate": n_failed / n_reps,
        "by": agg_by,
        "bonferroni": agg_bonf,
        "sel_freq": sel_freq,
        "ic": ic_summary,
        "extra_alpha": extra_agg,
        "raw": successful,  # store for further analysis
    }
