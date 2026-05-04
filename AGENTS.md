# AGENTS.md — Repository Knowledge Base

## Project Overview
This repository implements asymptotic consistency verification of BY-FDR variable selection in GARCH-X models, following Francq-Thieu methodology.

## Key Architecture Decisions

### Custom GARCH-X Implementation
- The `arch` library does NOT support exogenous regressors in the variance equation (only in mean equation)
- All GARCH-X estimation is custom: `src/models/garchx.py`
- Constrained QMLE via `scipy.optimize.minimize` with L-BFGS-B and lower bounds

### Sandwich Covariance Convention
- Follows Francq-Thieu: Σ̂ = Ĵ⁻¹ Î Ĵ⁻¹
- J_hat = (1/n) Σ_t [1/(2σ_t^4)] * grad_t * grad_t'
- I_hat = (1/n) Σ_t [(ŵ_t^2 - 1)^2 / (4σ_t^4)] * grad_t * grad_t'
- Gradients computed analytically via recursion in `compute_sigma2_gradients`

### Boundary-Adjusted P-values
- π_k = P(Z > |t_n(k)|) = 0.5 * P(χ²_1 > t_n(k)²)
- NOT the ordinary two-sided Wald p-value
- Implemented in `src/inference/tests.py::compute_boundary_pvalues`

### BY Procedure
- Uses harmonic correction H_d = Σ_{l=1}^d 1/l
- Threshold: (k/d) * α / H_d for k-th ordered p-value
- Adjusted p-values: p̃_(k) = min_{j≥k} {(d*H_d/j) * π_(j)}, truncated at 1

### Vanishing Alpha_n (Exp 1)
- Primary: α_n = min(0.05, exp(-c*n)) with c=1e-4
- Sensitivity: α_n = min(0.05, n^{-0.5})
- Fixed α=0.05 for finite-sample simulations (Exp 2)

## Module Structure
```
src/
├── simulation/
│   ├── scenarios.py    # Data generation (covariates + GARCH-X)
│   └── monte_carlo.py  # Parallel MC runner
├── models/
│   └── garchx.py       # QMLE estimation, GARCHXResult dataclass
├── inference/
│   ├── sandwich.py     # Sandwich covariance estimator
│   └── tests.py        # Wald stats, boundary p-values, BY procedure
└── metrics/
    ├── selection.py    # TP/FP/TN/FN/FDP metrics
    └── ic.py           # AIC/BIC computation
```

## Scenario Parameters (Paper Table 1)
- GARCH(1,1)-X: ω=0.1, α=0.2, β=0.4
- GARCH(2,1)-X: ω=0.1, α=(0.2,0.15), β=0.4
- d=5: γ=(0.25,0,0.3,0.4,0), true support={0,2,3}
- d=8: γ=(0.2,0,0.3,0.3,0,0,0,0.8), true support={0,2,3,7}

## Data Sources (Exp 3)
- S&P 500: ^GSPC (Yahoo Finance)
- NASDAQ: ^IXIC, DowJones: ^DJI
- Commodities: CL=F (crude), NG=F (natgas), GC=F (gold), PA=F (palladium)
- Rice: ZR=F, Steel: SLX (ETF proxy), Wheat: ZW=F
- Period: 2000-01-01 to 2025-05-31

## Known Issues / Notes
- Optimization may not converge for very small n or extreme parameters
- Sandwich covariance may need regularization (logged when applied)
- sigma_t^2 floor = 1e-10 (logged when activated)
- Parallel execution uses joblib with loky backend

## Running Experiments
```bash
python exp/run_exp1.py  # ~30-60 min with N_JOBS=-1
python exp/run_exp2.py  # ~60-120 min with N_JOBS=-1
python exp/run_exp3.py  # ~5-10 min (requires internet for data)
pytest tests/ -v        # ~5-10 min
```
