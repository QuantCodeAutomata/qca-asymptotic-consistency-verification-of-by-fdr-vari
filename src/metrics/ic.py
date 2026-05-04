"""
Information criteria computation for GARCH-X model comparison.

Computes AIC and BIC for null, full, and selected GARCH-X models.
AIC = -2*logL + 2*k
BIC = -2*logL + k*log(n)
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

from src.models.garchx import fit_garchx, GARCHXResult


def compute_model_ic(
    result: GARCHXResult,
) -> Dict[str, float]:
    """
    Compute AIC and BIC for a fitted GARCH-X model.

    Parameters
    ----------
    result : GARCHXResult
        Fitted model result.

    Returns
    -------
    Dict[str, float]
        Dictionary with 'aic', 'bic', 'loglik', 'n_params'.
    """
    return {
        "aic": result.aic(),
        "bic": result.bic(),
        "loglik": result.loglik,
        "n_params": result.n_params,
    }


def fit_and_compare_models(
    eps: NDArray[np.float64],
    X: NDArray[np.float64],
    selected_indices: NDArray[np.int64],
    p: int = 1,
    q: int = 1,
    seed: Optional[int] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Fit null, full, and selected GARCH-X models and compare by AIC/BIC.

    Parameters
    ----------
    eps : NDArray[np.float64]
        Residual series, shape (n,).
    X : NDArray[np.float64]
        Full lagged exogenous covariate matrix, shape (n, d).
    selected_indices : NDArray[np.int64]
        Indices of selected covariates for the selected model.
    p : int
        ARCH order.
    q : int
        GARCH order.
    seed : int, optional
        Random seed for optimization restarts.

    Returns
    -------
    Dict[str, Dict[str, float]]
        IC metrics for 'null', 'full', and 'selected' models.
    """
    n, d = X.shape
    results = {}

    # Null model: no exogenous covariates (d=0)
    X_null = np.zeros((n, 0))
    try:
        null_result = fit_garchx(eps, X_null, p=p, q=q, seed=seed)
        results["null"] = compute_model_ic(null_result)
    except Exception as e:
        results["null"] = {"aic": np.nan, "bic": np.nan, "loglik": np.nan, "n_params": 1 + p + q}

    # Full model: all covariates
    try:
        full_result = fit_garchx(eps, X, p=p, q=q, seed=seed)
        results["full"] = compute_model_ic(full_result)
    except Exception as e:
        results["full"] = {"aic": np.nan, "bic": np.nan, "loglik": np.nan, "n_params": 1 + p + q + d}

    # Selected model: only selected covariates
    if len(selected_indices) > 0:
        X_sel = X[:, selected_indices]
        try:
            sel_result = fit_garchx(eps, X_sel, p=p, q=q, seed=seed)
            results["selected"] = compute_model_ic(sel_result)
        except Exception as e:
            results["selected"] = {
                "aic": np.nan, "bic": np.nan, "loglik": np.nan,
                "n_params": 1 + p + q + len(selected_indices)
            }
    else:
        # No variables selected: same as null
        results["selected"] = results["null"].copy()

    return results
