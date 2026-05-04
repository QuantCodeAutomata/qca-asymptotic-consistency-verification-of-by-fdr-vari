"""
GARCH-X Quasi-Maximum Likelihood Estimation module.

Implements constrained Gaussian QMLE for the nonnegative GARCH-X model:
    sigma_t^2 = omega + sum_i alpha_i * eps_{t-i}^2
                      + sum_j beta_j * sigma_{t-j}^2
                      + gamma' * X_{t-1}

with constraints omega > 0, alpha_i >= 0, beta_j >= 0, gamma_k >= 0.

Custom — Context7 confirmed arch library does not support exogenous
regressors in the variance equation with this exact specification.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, OptimizeResult

# Numba JIT for inner loops — Context7 confirmed numba available
try:
    from numba import njit as _njit
    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False
    def _njit(*args, **kwargs):  # type: ignore[misc]
        def decorator(fn):
            return fn
        return decorator if args and callable(args[0]) else decorator


# ---------------------------------------------------------------------------
# Data class for estimation results
# ---------------------------------------------------------------------------

@dataclass
class GARCHXResult:
    """Container for GARCH-X estimation results."""

    params: NDArray[np.float64]          # [omega, alpha..., beta..., gamma...]
    loglik: float                         # Maximized quasi-log-likelihood
    converged: bool
    n_obs: int
    p: int                                # ARCH order
    q: int                                # GARCH order
    d: int                                # Number of exogenous covariates
    sigma2: NDArray[np.float64]           # Fitted conditional variances
    std_resid: NDArray[np.float64]        # Standardized residuals w_hat_t
    opt_result: Optional[OptimizeResult] = field(default=None, repr=False)
    n_sigma2_floor_hits: int = 0          # Count of sigma2 floor activations

    @property
    def omega(self) -> float:
        return float(self.params[0])

    @property
    def alpha(self) -> NDArray[np.float64]:
        return self.params[1:1 + self.p]

    @property
    def beta(self) -> NDArray[np.float64]:
        return self.params[1 + self.p:1 + self.p + self.q]

    @property
    def gamma(self) -> NDArray[np.float64]:
        return self.params[1 + self.p + self.q:]

    @property
    def n_params(self) -> int:
        return 1 + self.p + self.q + self.d

    def aic(self) -> float:
        """Akaike Information Criterion: -2*logL + 2*k."""
        return -2.0 * self.loglik + 2.0 * self.n_params

    def bic(self) -> float:
        """Bayesian Information Criterion: -2*logL + k*log(n)."""
        return -2.0 * self.loglik + self.n_params * np.log(self.n_obs)


# ---------------------------------------------------------------------------
# Core recursion — numba-JIT inner loops for speed
# ---------------------------------------------------------------------------

@_njit(cache=True)
def _compute_sigma2_nb(
    omega: float,
    alpha: NDArray,
    beta: NDArray,
    gamma: NDArray,
    eps: NDArray,
    X: NDArray,
    p: int,
    q: int,
    sigma2_floor: float,
    sigma2_init: float,
) -> Tuple[NDArray, int]:
    """Numba-JIT inner loop for sigma_t^2 recursion."""
    n = len(eps)
    sigma2 = np.empty(n)
    floor_hits = 0
    max_lag = p if p > q else q
    _SIGMA2_CAP = 1e15

    for t in range(max_lag):
        sigma2[t] = sigma2_init

    for t in range(max_lag, n):
        s2 = omega
        for i in range(p):
            s2 += alpha[i] * eps[t - 1 - i] * eps[t - 1 - i]
        for j in range(q):
            s2 += beta[j] * sigma2[t - 1 - j]
        for k in range(len(gamma)):
            s2 += gamma[k] * X[t, k]
        if s2 < sigma2_floor:
            s2 = sigma2_floor
            floor_hits += 1
        elif s2 > _SIGMA2_CAP:
            s2 = _SIGMA2_CAP
        sigma2[t] = s2

    return sigma2, floor_hits


def _compute_sigma2(
    params: NDArray[np.float64],
    eps: NDArray[np.float64],
    X: NDArray[np.float64],
    p: int,
    q: int,
    sigma2_floor: float = 1e-10,
) -> Tuple[NDArray[np.float64], int]:
    """
    Compute conditional variance sequence sigma_t^2 given parameters.

    Parameters
    ----------
    params : NDArray
        Parameter vector [omega, alpha_1,...,alpha_p, beta_1,...,beta_q,
        gamma_1,...,gamma_d].
    eps : NDArray
        Residual series, shape (n,).
    X : NDArray
        Lagged exogenous covariates, shape (n, d).
    p : int
        ARCH order.
    q : int
        GARCH order.
    sigma2_floor : float
        Minimum value for sigma_t^2.

    Returns
    -------
    sigma2 : NDArray[np.float64]
        Conditional variances, shape (n,).
    floor_hits : int
        Number of times the floor was activated.
    """
    omega = float(params[0])
    alpha = np.ascontiguousarray(params[1:1 + p], dtype=np.float64)
    beta = np.ascontiguousarray(params[1 + p:1 + p + q], dtype=np.float64)
    gamma = np.ascontiguousarray(params[1 + p + q:], dtype=np.float64)

    denom = 1.0 - np.sum(alpha) - np.sum(beta)
    sigma2_init = omega / denom if denom > 0 else omega / 0.01

    eps_c = np.ascontiguousarray(eps, dtype=np.float64)
    X_c = np.ascontiguousarray(X, dtype=np.float64)

    return _compute_sigma2_nb(omega, alpha, beta, gamma, eps_c, X_c, p, q, sigma2_floor, sigma2_init)


def _gaussian_qloglik(
    params: NDArray[np.float64],
    eps: NDArray[np.float64],
    X: NDArray[np.float64],
    p: int,
    q: int,
    sigma2_floor: float = 1e-10,
) -> float:
    """
    Compute the Gaussian quasi-log-likelihood (negative, for minimization).

    L(theta) = -0.5 * sum_t [log(sigma_t^2) + eps_t^2 / sigma_t^2]

    Parameters
    ----------
    params : NDArray
        Parameter vector.
    eps : NDArray
        Residual series.
    X : NDArray
        Lagged exogenous covariates.
    p : int
        ARCH order.
    q : int
        GARCH order.
    sigma2_floor : float
        Minimum sigma_t^2 value.

    Returns
    -------
    float
        Negative quasi-log-likelihood (for minimization).
    """
    sigma2, _ = _compute_sigma2(params, eps, X, p, q, sigma2_floor)
    # Avoid log(0)
    sigma2 = np.maximum(sigma2, sigma2_floor)
    loglik = -0.5 * np.sum(np.log(sigma2) + eps**2 / sigma2)
    if not np.isfinite(loglik):
        return 1e20  # large penalty for invalid parameters
    return -loglik  # return negative for minimization


# ---------------------------------------------------------------------------
# Gradient of sigma_t^2 w.r.t. parameters (for sandwich covariance)
# ---------------------------------------------------------------------------

@_njit(cache=True)
def _compute_sigma2_gradients_nb(
    beta: NDArray,
    eps: NDArray,
    X: NDArray,
    sigma2: NDArray,
    p: int,
    q: int,
    n_params: int,
    d: int,
) -> NDArray:
    """Numba-JIT inner loop for sigma_t^2 gradient recursion."""
    n = len(eps)
    dsigma2 = np.zeros((n, n_params))
    max_lag = p if p > q else q

    for t in range(max_lag, n):
        # d/d(omega)
        dsigma2[t, 0] = 1.0
        for j in range(q):
            dsigma2[t, 0] += beta[j] * dsigma2[t - 1 - j, 0]

        # d/d(alpha_i)
        for i in range(p):
            dsigma2[t, 1 + i] = eps[t - 1 - i] * eps[t - 1 - i]
            for j in range(q):
                dsigma2[t, 1 + i] += beta[j] * dsigma2[t - 1 - j, 1 + i]

        # d/d(beta_j)
        for j in range(q):
            dsigma2[t, 1 + p + j] = sigma2[t - 1 - j]
            for j2 in range(q):
                dsigma2[t, 1 + p + j] += beta[j2] * dsigma2[t - 1 - j2, 1 + p + j]

        # d/d(gamma_k)
        for k in range(d):
            dsigma2[t, 1 + p + q + k] = X[t, k]
            for j in range(q):
                dsigma2[t, 1 + p + q + k] += beta[j] * dsigma2[t - 1 - j, 1 + p + q + k]

    return dsigma2


def compute_sigma2_gradients(
    params: NDArray[np.float64],
    eps: NDArray[np.float64],
    X: NDArray[np.float64],
    p: int,
    q: int,
    sigma2_floor: float = 1e-10,
) -> NDArray[np.float64]:
    """
    Compute d(sigma_t^2) / d(theta) for each t using the recursion.

    The gradient satisfies:
        d(sigma_t^2)/d(omega) = 1 + sum_j beta_j * d(sigma_{t-j}^2)/d(omega)
        d(sigma_t^2)/d(alpha_i) = eps_{t-1-i}^2 + sum_j beta_j * d(sigma_{t-j}^2)/d(alpha_i)
        d(sigma_t^2)/d(beta_j) = sigma_{t-1-j}^2 + sum_j' beta_j' * d(sigma_{t-j'}^2)/d(beta_j)
        d(sigma_t^2)/d(gamma_k) = X_{t,k} + sum_j beta_j * d(sigma_{t-j}^2)/d(gamma_k)

    Parameters
    ----------
    params : NDArray
        Parameter vector [omega, alpha..., beta..., gamma...].
    eps : NDArray
        Residual series, shape (n,).
    X : NDArray
        Lagged exogenous covariates, shape (n, d).
    p : int
        ARCH order.
    q : int
        GARCH order.
    sigma2_floor : float
        Minimum sigma_t^2 value.

    Returns
    -------
    NDArray[np.float64]
        Gradient array, shape (n, n_params).
    """
    n_params = 1 + p + q + X.shape[1]
    d = X.shape[1]

    beta = np.ascontiguousarray(params[1 + p:1 + p + q], dtype=np.float64)
    sigma2, _ = _compute_sigma2(params, eps, X, p, q, sigma2_floor)

    eps_c = np.ascontiguousarray(eps, dtype=np.float64)
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    sigma2_c = np.ascontiguousarray(sigma2, dtype=np.float64)

    return _compute_sigma2_gradients_nb(beta, eps_c, X_c, sigma2_c, p, q, n_params, d)


# ---------------------------------------------------------------------------
# QMLE fitting
# ---------------------------------------------------------------------------

def _get_arch_warm_start(
    eps: NDArray[np.float64],
    p: int,
    q: int,
    d: int,
) -> Optional[NDArray[np.float64]]:
    """
    Use the arch package to fit a plain GARCH(p,q) model and return
    the fitted parameters as a warm-start vector for GARCH-X.

    Parameters
    ----------
    eps : NDArray[np.float64]
        Residual series.
    p : int
        ARCH order.
    q : int
        GARCH order.
    d : int
        Number of exogenous covariates (gamma initialized to 0.01).

    Returns
    -------
    NDArray[np.float64] or None
        Warm-start parameter vector, or None if arch fitting fails.
    """
    try:
        from arch import arch_model
        am = arch_model(eps, vol="GARCH", p=p, q=q, dist="normal", mean="Zero")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = am.fit(disp="off", show_warning=False)
        arch_params = res.params  # [omega, alpha_1,..., beta_1,...]
        x0 = np.zeros(1 + p + q + d)
        x0[0] = max(float(arch_params.get("omega", 0.01)), 1e-6)
        for i in range(p):
            key = f"alpha[{i+1}]"
            x0[1 + i] = max(float(arch_params.get(key, 0.1)), 0.0)
        for j in range(q):
            key = f"beta[{j+1}]"
            x0[1 + p + j] = max(float(arch_params.get(key, 0.3)), 0.0)
        x0[1 + p + q:] = 0.01  # gamma: small positive start
        return x0
    except Exception:
        return None


def fit_garchx(
    eps: NDArray[np.float64],
    X: NDArray[np.float64],
    p: int = 1,
    q: int = 1,
    sigma2_floor: float = 1e-10,
    n_restarts: int = 3,
    seed: Optional[int] = None,
    use_arch_warmstart: bool = False,
    use_slsqp: bool = False,
) -> GARCHXResult:
    """
    Fit a GARCH-X model by constrained Gaussian QMLE.

    Minimizes the negative Gaussian quasi-log-likelihood subject to:
        omega > 0, alpha_i >= 0, beta_j >= 0, gamma_k >= 0

    Uses scipy.optimize.minimize with L-BFGS-B method and lower bounds.

    Parameters
    ----------
    eps : NDArray[np.float64]
        Residual series (response), shape (n,).
    X : NDArray[np.float64]
        Lagged exogenous covariates, shape (n, d).
    p : int
        ARCH order.
    q : int
        GARCH order.
    sigma2_floor : float
        Minimum sigma_t^2 for numerical stability.
    n_restarts : int
        Number of random restarts to avoid local optima.
    seed : int, optional
        Random seed for restarts.
    use_arch_warmstart : bool
        If True, use arch package to get a warm-start parameter vector.
        Slower but may improve convergence for empirical applications.
    use_slsqp : bool
        If True, also try SLSQP in addition to L-BFGS-B.
        Slower but may find better solutions in some cases.

    Returns
    -------
    GARCHXResult
        Estimation results.
    """
    n = len(eps)
    if X.ndim == 1:
        X = X.reshape(n, -1)
    d = X.shape[1]
    n_params = 1 + p + q + d

    # Parameter bounds: omega > 1e-6, others >= 0
    bounds = [(1e-6, None)] + [(0.0, None)] * (p + q + d)

    rng = np.random.default_rng(seed)
    eps_var = float(np.var(eps))

    def neg_loglik(params: NDArray) -> float:
        return _gaussian_qloglik(params, eps, X, p, q, sigma2_floor)

    best_result = None
    best_val = np.inf

    # ── Build starting points ───────────────────────────────────────────────
    starts = []

    # 1. Optional arch warm start
    if use_arch_warmstart:
        arch_x0 = _get_arch_warm_start(eps, p, q, d)
        if arch_x0 is not None:
            starts.append(arch_x0)
            arch_x0_lg = arch_x0.copy()
            arch_x0_lg[1 + p + q:] = 0.1
            starts.append(arch_x0_lg)

    # 2. Default start: small positive values
    x0_default = np.zeros(n_params)
    x0_default[0] = eps_var * 0.1
    x0_default[1:1 + p] = 0.1
    x0_default[1 + p:1 + p + q] = 0.3
    x0_default[1 + p + q:] = 0.01
    starts.append(x0_default)

    # 3. Moderate gamma start
    x0_mod = x0_default.copy()
    x0_mod[1 + p + q:] = 0.1
    starts.append(x0_mod)

    # 4. Random restarts
    for _ in range(max(0, n_restarts - len(starts))):
        x0_rand = np.abs(rng.standard_normal(n_params)) * 0.1
        x0_rand[0] = max(float(x0_rand[0]), 1e-4)
        starts.append(x0_rand)

    # ── Optimization methods ────────────────────────────────────────────────
    methods = ["L-BFGS-B"]
    if use_slsqp:
        methods.append("SLSQP")

    # ── Optimize from each starting point ──────────────────────────────────
    for x0 in starts:
        x0 = np.clip(x0, [b[0] if b[0] is not None else -np.inf for b in bounds], np.inf)
        for method in methods:
            opts = {"maxiter": 2000, "ftol": 1e-12}
            if method == "L-BFGS-B":
                opts["gtol"] = 1e-8
            try:
                result = minimize(
                    neg_loglik,
                    x0,
                    method=method,
                    bounds=bounds,
                    options=opts,
                )
                if np.isfinite(result.fun) and result.fun < best_val:
                    best_val = result.fun
                    best_result = result
            except Exception:
                continue

    if best_result is None:
        raise RuntimeError("GARCH-X optimization failed for all starting points.")

    params_hat = best_result.x
    sigma2_hat, floor_hits = _compute_sigma2(params_hat, eps, X, p, q, sigma2_floor)
    sigma2_hat = np.maximum(sigma2_hat, sigma2_floor)
    std_resid = eps / np.sqrt(sigma2_hat)

    loglik = -best_val

    return GARCHXResult(
        params=params_hat,
        loglik=loglik,
        converged=best_result.success,
        n_obs=n,
        p=p,
        q=q,
        d=d,
        sigma2=sigma2_hat,
        std_resid=std_resid,
        opt_result=best_result,
        n_sigma2_floor_hits=floor_hits,
    )
