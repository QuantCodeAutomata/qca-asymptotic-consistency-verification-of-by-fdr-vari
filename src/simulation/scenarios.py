"""
GARCH-X simulation scenarios module.

Generates synthetic data for GARCH-X Monte Carlo experiments following
the Francq-Thieu methodology. Implements independent and correlated
covariate designs with GARCH(1,1)-X and GARCH(2,1)-X processes.

Custom — Context7 found no library equivalent for nonneg GARCH-X with
exogenous variance regressors and the exact scenario specifications.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import Literal, Optional, Tuple


# ---------------------------------------------------------------------------
# Innovation generators
# ---------------------------------------------------------------------------

def generate_innovations(
    n: int,
    dist: Literal["normal", "t5", "t7"],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """
    Generate i.i.d. innovations w_t with mean 0 and variance 1.

    Parameters
    ----------
    n : int
        Number of observations.
    dist : str
        Distribution: 'normal', 't5' (standardized t with 5 df),
        or 't7' (standardized t with 7 df).
    rng : np.random.Generator
        NumPy random generator for reproducibility.

    Returns
    -------
    NDArray[np.float64]
        Array of shape (n,) with unit-variance innovations.
    """
    if dist == "normal":
        return rng.standard_normal(n)
    elif dist == "t5":
        nu = 5
        raw = rng.standard_t(nu, size=n)
        # Standardize to unit variance: Var(t_nu) = nu/(nu-2)
        return raw / np.sqrt(nu / (nu - 2))
    elif dist == "t7":
        nu = 7
        raw = rng.standard_t(nu, size=n)
        return raw / np.sqrt(nu / (nu - 2))
    else:
        raise ValueError(f"Unknown distribution: {dist}. Use 'normal', 't5', or 't7'.")


# ---------------------------------------------------------------------------
# Covariate generators
# ---------------------------------------------------------------------------

def generate_independent_covariates(
    n_total: int,
    d: int,
    burn_in: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """
    Generate independent positive covariates via AR(1)-type latent processes.

    For each covariate i (1-indexed), simulate:
        y_{i,t} = phi_i * y_{i,t-1} + e_{i,t},  phi_i = 0.2 + 0.01*i
        X_{i,t} = exp(y_{i,t})

    Parameters
    ----------
    n_total : int
        Total observations including burn-in.
    d : int
        Number of covariates.
    burn_in : int
        Number of initial observations to discard.
    rng : np.random.Generator
        Random generator.

    Returns
    -------
    NDArray[np.float64]
        Array of shape (n_total - burn_in, d) with positive covariate values.
    """
    n_keep = n_total - burn_in
    X_full = np.zeros((n_total, d))

    for i in range(d):
        phi_i = 0.2 + 0.01 * (i + 1)  # i is 1-indexed in the paper
        e = rng.standard_normal(n_total)
        y = np.zeros(n_total)
        y[0] = e[0] / np.sqrt(1 - phi_i**2)  # stationary initialization
        for t in range(1, n_total):
            y[t] = phi_i * y[t - 1] + e[t]
        X_full[:, i] = np.exp(y)

    return X_full[burn_in:, :]


def generate_correlated_covariates(
    n_total: int,
    d: int,
    burn_in: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """
    Generate correlated positive covariates via multivariate Gaussian with
    exponential-decay covariance.

    Z_t ~ N(0, Sigma),  Sigma_{ij} = exp(-0.5 * |i - j|)
    X_t = |Z_t|  (elementwise absolute value)

    Parameters
    ----------
    n_total : int
        Total observations including burn-in.
    d : int
        Number of covariates.
    burn_in : int
        Number of initial observations to discard.
    rng : np.random.Generator
        Random generator.

    Returns
    -------
    NDArray[np.float64]
        Array of shape (n_total - burn_in, d) with positive covariate values.
    """
    # Build exponential-decay covariance matrix
    idx = np.arange(d)
    Sigma = np.exp(-0.5 * np.abs(idx[:, None] - idx[None, :]))

    # Cholesky decomposition for efficient sampling
    L = np.linalg.cholesky(Sigma)
    Z_raw = rng.standard_normal((n_total, d))
    Z = Z_raw @ L.T  # shape (n_total, d)
    X_full = np.abs(Z)

    return X_full[burn_in:, :]


# ---------------------------------------------------------------------------
# GARCH-X process generator
# ---------------------------------------------------------------------------

def generate_garchx(
    n: int,
    omega: float,
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    gamma: NDArray[np.float64],
    X: NDArray[np.float64],
    innovations: NDArray[np.float64],
    sigma2_floor: float = 1e-10,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Generate a GARCH-X process recursively.

    Model:
        sigma_t^2 = omega + sum_i alpha_i * eps_{t-i}^2
                          + sum_j beta_j * sigma_{t-j}^2
                          + gamma' * X_{t-1}
        eps_t = sigma_t * w_t

    Parameters
    ----------
    n : int
        Number of observations to generate.
    omega : float
        Intercept (must be > 0).
    alpha : NDArray
        ARCH coefficients, shape (p,).
    beta : NDArray
        GARCH coefficients, shape (q,).
    gamma : NDArray
        Exogenous coefficients, shape (d,).
    X : NDArray
        Exogenous covariate matrix, shape (n, d). X[t] is used as X_{t-1}
        in the variance equation (already lagged by caller).
    innovations : NDArray
        Pre-generated unit-variance innovations w_t, shape (n,).
    sigma2_floor : float
        Minimum value for sigma_t^2 to avoid numerical issues.

    Returns
    -------
    eps : NDArray[np.float64]
        Residuals epsilon_t, shape (n,).
    sigma2 : NDArray[np.float64]
        Conditional variances sigma_t^2, shape (n,).
    """
    p = len(alpha)  # ARCH order
    q = len(beta)   # GARCH order
    max_lag = max(p, q)

    eps = np.zeros(n)
    sigma2 = np.zeros(n)

    # Stationary initialization: sigma^2 = omega / (1 - sum(alpha) - sum(beta))
    denom = 1.0 - np.sum(alpha) - np.sum(beta)
    if denom <= 0:
        sigma2_init = omega / 0.01  # fallback for near-integrated processes
    else:
        sigma2_init = omega / denom

    # Initialize with stationary variance
    for t in range(max_lag):
        sigma2[t] = sigma2_init
        eps[t] = np.sqrt(sigma2_init) * innovations[t]

    # Recursive generation
    for t in range(max_lag, n):
        s2 = omega
        for i in range(p):
            s2 += alpha[i] * eps[t - 1 - i] ** 2
        for j in range(q):
            s2 += beta[j] * sigma2[t - 1 - j]
        s2 += np.dot(gamma, X[t])  # X[t] is X_{t-1} (already lagged)
        sigma2[t] = max(s2, sigma2_floor)
        eps[t] = np.sqrt(sigma2[t]) * innovations[t]

    return eps, sigma2


# ---------------------------------------------------------------------------
# Full scenario generator
# ---------------------------------------------------------------------------

def generate_scenario(
    n: int,
    garch_order: Tuple[int, int],
    covariate_type: Literal["independent", "correlated"],
    d: int,
    dist: Literal["normal", "t5", "t7"],
    omega: float,
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    gamma: NDArray[np.float64],
    burn_in: int = 1000,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Generate a complete GARCH-X scenario for Monte Carlo simulation.

    Parameters
    ----------
    n : int
        Number of observations to retain (after burn-in).
    garch_order : Tuple[int, int]
        (p, q) GARCH order.
    covariate_type : str
        'independent' or 'correlated'.
    d : int
        Number of candidate exogenous covariates.
    dist : str
        Innovation distribution: 'normal', 't5', 't7'.
    omega : float
        GARCH-X intercept.
    alpha : NDArray
        ARCH coefficients.
    beta : NDArray
        GARCH coefficients.
    gamma : NDArray
        True exogenous coefficients (some may be zero).
    burn_in : int
        Number of burn-in observations to discard.
    rng : np.random.Generator, optional
        Random generator. If None, a new default generator is created.

    Returns
    -------
    eps : NDArray[np.float64]
        Observed residuals (response), shape (n,).
    sigma2 : NDArray[np.float64]
        True conditional variances, shape (n,).
    X_lagged : NDArray[np.float64]
        Lagged exogenous covariates X_{t-1}, shape (n, d).
    """
    if rng is None:
        rng = np.random.default_rng()

    n_total = n + burn_in

    # Generate covariates (n_total rows, then discard burn-in)
    if covariate_type == "independent":
        X_raw = generate_independent_covariates(n_total, d, burn_in=0, rng=rng)
    elif covariate_type == "correlated":
        X_raw = generate_correlated_covariates(n_total, d, burn_in=0, rng=rng)
    else:
        raise ValueError(f"Unknown covariate_type: {covariate_type}")

    # Generate innovations for the full series
    w = generate_innovations(n_total, dist, rng)

    # Build lagged covariate matrix: X_lagged[t] = X_raw[t-1]
    # We need X_{t-1} for t = 1, ..., n_total-1
    # For the GARCH-X recursion, X[t] in generate_garchx is X_{t-1}
    # We pass X_raw shifted by 1 (X_raw[0] is used for t=1, etc.)
    X_lagged_full = np.zeros_like(X_raw)
    X_lagged_full[1:] = X_raw[:-1]
    X_lagged_full[0] = X_raw[0]  # initialization: use first value

    # Generate GARCH-X process
    eps_full, sigma2_full = generate_garchx(
        n=n_total,
        omega=omega,
        alpha=np.asarray(alpha, dtype=np.float64),
        beta=np.asarray(beta, dtype=np.float64),
        gamma=np.asarray(gamma, dtype=np.float64),
        X=X_lagged_full,
        innovations=w,
    )

    # Discard burn-in
    eps = eps_full[burn_in:]
    sigma2 = sigma2_full[burn_in:]
    X_lagged = X_lagged_full[burn_in:]

    return eps, sigma2, X_lagged


# ---------------------------------------------------------------------------
# Scenario parameter definitions (paper Table 1 / Section 4)
# ---------------------------------------------------------------------------

SCENARIO_PARAMS = {
    "garch11": {
        "garch_order": (1, 1),
        "omega": 0.1,
        "alpha": np.array([0.2]),
        "beta": np.array([0.4]),
    },
    "garch21": {
        "garch_order": (2, 1),
        "omega": 0.1,
        "alpha": np.array([0.2, 0.15]),
        "beta": np.array([0.4]),
    },
}

GAMMA_PARAMS = {
    5: np.array([0.25, 0.0, 0.3, 0.4, 0.0]),
    8: np.array([0.2, 0.0, 0.3, 0.3, 0.0, 0.0, 0.0, 0.8]),
}

TRUE_SUPPORT = {
    5: np.array([0, 2, 3]),   # 0-indexed positions of nonzero gamma
    8: np.array([0, 2, 3, 7]),
}
