# GARCH-X Variable Selection via BY-FDR Control

This repository implements and verifies the asymptotic consistency of Benjamini–Yekutieli (BY) FDR-controlled variable selection in nonnegative GARCH-X models, following the methodology of Francq & Thieu.

## Overview

The project contains three experiments:

1. **exp_1**: Asymptotic consistency verification — large-sample simulation study showing convergence of the selected covariate set to the true support as n → ∞.
2. **exp_2**: Finite-sample Monte Carlo replication — reproduces the paper's four simulation scenario families across 96 configuration cells.
3. **exp_3**: Empirical application — fits GARCH(1,1)-X to S&P 500 daily returns with nine macro-financial/commodity covariates.

## Repository Structure

```
├── data/               # Raw and processed data
│   ├── raw/
│   └── processed/
├── src/                # Core implementation
│   ├── simulation/     # GARCH-X data generation
│   ├── models/         # QMLE estimation
│   ├── inference/      # Sandwich covariance, Wald tests, BY procedure
│   └── metrics/        # Selection metrics, information criteria
├── exp/                # Experiment scripts
├── tests/              # pytest tests
├── results/            # Outputs: tables, plots, RESULTS.md
└── AGENTS.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run asymptotic consistency experiment
python exp/run_exp1.py

# Run finite-sample Monte Carlo replication
python exp/run_exp2.py

# Run empirical S&P 500 application
python exp/run_exp3.py

# Run all tests
pytest tests/ -v
```

## Key Methodology

- **GARCH-X model**: σ²_t = ω + Σ αᵢ ε²_{t-i} + Σ βⱼ σ²_{t-j} + γ' X_{t-1}
- **Estimation**: Constrained Gaussian QMLE with nonnegativity constraints
- **Covariance**: Robust sandwich estimator Σ̂ = Ĵ⁻¹ Î Ĵ⁻¹
- **Test statistic**: One-sided Wald tₙ(k) = √n · γ̂_k / √var̂(γ̂_k)
- **P-value**: Boundary-adjusted πₖ = P(Z > |tₙ(k)|)
- **Selection**: Benjamini–Yekutieli step-up rule

## Environment Variables

```bash
export MASSIVE_TOKEN=your_api_key  # For data download (exp_3)
```
