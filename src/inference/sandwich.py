"""
Robust sandwich covariance estimator for GARCH-X QMLE.

Implements the Francq-Thieu sandwich covariance:
    Sigma_hat = J_hat^{-1} I_hat J_hat^{-1}

where:
    J_hat = (1/n) sum_t (1/sigma_t^4) * (d sigma_t^2/d theta) (d sigma_t^2/d theta)'
    I_hat = (1/n) sum_t (w_hat_t^2 - 1)^2 / (4 sigma_t^4) *
                        (d sigma_t^2/d theta) (d sigma_t^2/d theta)'

with w_hat_t = eps_t / sigma_hat_t being the standardized residuals.

Custom — Context7 found no library equivalent for this exact GARCH-X
sandwich covariance following Francq-Thieu convention.
"""

from __future__ import annotations

import warnings
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from src.models.garchx import GARCHXResult, compute_sigma2_gradients


def compute_sandwich_covariance(
    result: GARCHXResult,
    eps: NDArray[np.float64],
    X: NDArray[np.float64],
    regularization: float = 1e-8,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], bool]:
    """
    Compute the robust sandwich covariance matrix for GARCH-X QMLE.

    Following Francq-Thieu convention:
        J_hat = (1/n) sum_t [1/(2*sigma_t^4)] * grad_t * grad_t'
        I_hat = (1/n) sum_t [(w_hat_t^2 - 1)^2 / (4*sigma_t^4)] * grad_t * grad_t'
        Sigma_hat = J_hat^{-1} I_hat J_hat^{-1}

    where grad_t = d(sigma_t^2)/d(theta).

    Parameters
    ----------
    result : GARCHXResult
        Fitted GARCH-X model result.
    eps : NDArray[np.float64]
        Residual series, shape (n,).
    X : NDArray[np.float64]
        Lagged exogenous covariates, shape (n, d).
    regularization : float
        Ridge regularization added to J_hat before inversion if singular.

    Returns
    -------
    Sigma_hat : NDArray[np.float64]
        Sandwich covariance matrix, shape (n_params, n_params).
    J_hat : NDArray[np.float64]
        Hessian component, shape (n_params, n_params).
    I_hat : NDArray[np.float64]
        Score outer-product component, shape (n_params, n_params).
    regularized : bool
        True if regularization was applied.
    """
    n = result.n_obs
    p = result.p
    q = result.q
    params = result.params
    sigma2 = result.sigma2
    std_resid = result.std_resid  # w_hat_t = eps_t / sigma_hat_t

    # Compute gradients d(sigma_t^2)/d(theta), shape (n, n_params)
    dsigma2 = compute_sigma2_gradients(params, eps, X, p, q)

    # Compute J_hat and I_hat
    # J_hat = (1/n) sum_t [1/(2*sigma_t^4)] * grad_t * grad_t'
    # I_hat = (1/n) sum_t [(w_hat_t^2 - 1)^2 / (4*sigma_t^4)] * grad_t * grad_t'
    n_params = len(params)
    J_hat = np.zeros((n_params, n_params))
    I_hat = np.zeros((n_params, n_params))

    max_lag = max(p, q)

    for t in range(max_lag, n):
        s4 = sigma2[t] ** 2
        g = dsigma2[t]  # shape (n_params,)
        outer = np.outer(g, g)

        # J contribution: 1/(2*sigma_t^4)
        J_hat += outer / (2.0 * s4)

        # I contribution: (w_hat_t^2 - 1)^2 / (4*sigma_t^4)
        w2 = std_resid[t] ** 2
        I_hat += ((w2 - 1.0) ** 2 / (4.0 * s4)) * outer

    J_hat /= n
    I_hat /= n

    # Invert J_hat with regularization if needed
    regularized = False
    try:
        J_inv = np.linalg.inv(J_hat)
        # Check condition number
        cond = np.linalg.cond(J_hat)
        if cond > 1e12:
            raise np.linalg.LinAlgError("Ill-conditioned J_hat")
    except np.linalg.LinAlgError:
        warnings.warn(
            f"J_hat is singular or ill-conditioned; applying regularization {regularization}",
            RuntimeWarning,
            stacklevel=2,
        )
        J_reg = J_hat + regularization * np.eye(n_params)
        J_inv = np.linalg.inv(J_reg)
        regularized = True

    # Sandwich: Sigma_hat = J^{-1} I J^{-1}
    Sigma_hat = J_inv @ I_hat @ J_inv

    return Sigma_hat, J_hat, I_hat, regularized


def get_gamma_variance(
    Sigma_hat: NDArray[np.float64],
    p: int,
    q: int,
    d: int,
) -> NDArray[np.float64]:
    """
    Extract the diagonal variance estimates for gamma coefficients.

    Parameters
    ----------
    Sigma_hat : NDArray[np.float64]
        Full sandwich covariance matrix, shape (n_params, n_params).
    p : int
        ARCH order.
    q : int
        GARCH order.
    d : int
        Number of exogenous covariates.

    Returns
    -------
    NDArray[np.float64]
        Variance estimates for gamma_1, ..., gamma_d, shape (d,).
    """
    gamma_start = 1 + p + q
    gamma_end = gamma_start + d
    return np.diag(Sigma_hat)[gamma_start:gamma_end]
