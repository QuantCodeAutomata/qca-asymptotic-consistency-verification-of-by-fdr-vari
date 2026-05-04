"""
Experiment 1: Asymptotic consistency verification of BY-FDR variable selection
in GARCH-X models.

Tests whether the estimated selected covariate set converges to the true
support I0 as sample size n increases, using vanishing significance sequence
alpha_n = min(0.05, exp(-c*n)) as required by the theorem.

Scenarios:
- GARCH(1,1)-X and GARCH(2,1)-X
- Independent and correlated covariates
- d in {5, 8}
- Innovations: Normal, t5, t7
- n in {500, 1000, 5000, 10000} (optionally 20000, 50000)
- 500 Monte Carlo replications per configuration
"""

from __future__ import annotations

import os
import sys
import json
import time
import warnings
from itertools import product
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.simulation.scenarios import SCENARIO_PARAMS, GAMMA_PARAMS, TRUE_SUPPORT
from src.simulation.monte_carlo import run_monte_carlo
from src.inference.tests import compute_alpha_n

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Sample sizes for asymptotic study
SAMPLE_SIZES = [500, 1000, 5000, 10000]

# Number of Monte Carlo replications
N_REPS = 500

# Burn-in
BURN_IN = 1000

# Vanishing alpha_n decay constant
C_DECAY = 1e-4

# Parallel jobs
N_JOBS = -1


def run_exp1(
    sample_sizes: List[int] = SAMPLE_SIZES,
    n_reps: int = N_REPS,
    n_jobs: int = N_JOBS,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run the asymptotic consistency experiment.

    Parameters
    ----------
    sample_sizes : List[int]
        Sample sizes to evaluate.
    n_reps : int
        Number of Monte Carlo replications per configuration.
    n_jobs : int
        Number of parallel jobs.
    verbose : bool
        Print progress.

    Returns
    -------
    pd.DataFrame
        Results table with all configurations and metrics.
    """
    configs = list(product(
        ["garch11", "garch21"],       # GARCH order
        ["independent", "correlated"], # Covariate type
        [5, 8],                        # Dimension
        ["normal", "t5", "t7"],        # Innovation distribution
    ))

    all_results = []

    for cfg_idx, (garch_key, cov_type, d, dist) in enumerate(configs):
        sp = SCENARIO_PARAMS[garch_key]
        gamma_true = GAMMA_PARAMS[d]
        true_support = TRUE_SUPPORT[d]
        p, q = sp["garch_order"]

        for n in sample_sizes:
            # Vanishing alpha_n for asymptotic theorem
            alpha_n = compute_alpha_n(n, mode="exponential", c=C_DECAY)

            if verbose:
                print(
                    f"[{cfg_idx+1}/{len(configs)}] "
                    f"GARCH({p},{q})-X | {cov_type} | d={d} | {dist} | "
                    f"n={n} | alpha_n={alpha_n:.6f}"
                )

            t0 = time.time()
            mc_result = run_monte_carlo(
                n=n,
                garch_order=(p, q),
                covariate_type=cov_type,
                d=d,
                dist=dist,
                omega=sp["omega"],
                alpha_garch=sp["alpha"],
                beta_garch=sp["beta"],
                gamma_true=gamma_true,
                true_support=true_support,
                n_reps=n_reps,
                alpha_level=alpha_n,
                burn_in=BURN_IN,
                base_seed=42 + cfg_idx * 100,
                n_jobs=n_jobs,
                compute_ic=False,
            )
            elapsed = time.time() - t0

            row = {
                "garch_order": f"({p},{q})",
                "covariate_type": cov_type,
                "d": d,
                "dist": dist,
                "n": n,
                "alpha_n": alpha_n,
                "n_reps": n_reps,
                "n_failed": mc_result["n_failed"],
                "failure_rate": mc_result["failure_rate"],
                "elapsed_s": elapsed,
            }

            # BY metrics
            by = mc_result["by"]
            row.update({
                "by_exact_recovery": by["mean_exact_recovery"],
                "by_mean_tp": by["mean_tp"],
                "by_mean_fp": by["mean_fp"],
                "by_mean_tn": by["mean_tn"],
                "by_mean_fn": by["mean_fn"],
                "by_mean_fdp": by["mean_fdp"],
                "by_mean_n_selected": by["mean_n_selected"],
            })

            # Per-covariate selection frequencies
            sel_freq = mc_result["sel_freq"]
            for k in range(d):
                row[f"sel_freq_k{k+1}"] = sel_freq[k]

            all_results.append(row)

            if verbose:
                print(
                    f"  -> exact_recovery={by['mean_exact_recovery']:.3f}, "
                    f"tp={by['mean_tp']:.2f}, fp={by['mean_fp']:.2f}, "
                    f"fn={by['mean_fn']:.2f}, fdp={by['mean_fdp']:.3f} "
                    f"[{elapsed:.1f}s]"
                )

    df = pd.DataFrame(all_results)
    return df


def plot_convergence(df: pd.DataFrame, save_dir: str = RESULTS_DIR) -> None:
    """
    Plot convergence of support recovery metrics vs sample size.

    Parameters
    ----------
    df : pd.DataFrame
        Results from run_exp1.
    save_dir : str
        Directory to save plots.
    """
    sns.set_style("whitegrid")
    sns.set_palette("tab10")

    # Plot 1: Exact recovery probability vs n for key configurations
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    plot_configs = [
        ("garch11", "independent", 5, "normal", "GARCH(1,1)-X Indep d=5 Normal"),
        ("garch11", "correlated", 5, "t5", "GARCH(1,1)-X Corr d=5 t5"),
        ("garch21", "independent", 8, "normal", "GARCH(2,1)-X Indep d=8 Normal"),
        ("garch21", "correlated", 8, "t7", "GARCH(2,1)-X Corr d=8 t7"),
    ]

    for ax, (garch_key, cov_type, d, dist, title) in zip(axes, plot_configs):
        sp = SCENARIO_PARAMS[garch_key]
        p, q = sp["garch_order"]
        mask = (
            (df["garch_order"] == f"({p},{q})") &
            (df["covariate_type"] == cov_type) &
            (df["d"] == d) &
            (df["dist"] == dist)
        )
        sub = df[mask].sort_values("n")
        if len(sub) == 0:
            continue

        ax.plot(sub["n"], sub["by_exact_recovery"], "o-", label="Exact Recovery", linewidth=2)
        ax.plot(sub["n"], sub["by_mean_tp"] / d, "s--", label="TP Rate", linewidth=2)
        ax.plot(sub["n"], sub["by_mean_fp"] / (d - len(TRUE_SUPPORT[d])), "^:", label="FP Rate", linewidth=2)
        ax.set_xscale("log")
        ax.set_xlabel("Sample Size n (log scale)")
        ax.set_ylabel("Rate")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
        ax.set_ylim(-0.05, 1.05)

    plt.suptitle("Exp 1: Asymptotic Consistency — BY-FDR Variable Selection in GARCH-X\n"
                 r"(vanishing $\alpha_n = \min(0.05, e^{-cn})$, c=1e-4)",
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "exp1_convergence_recovery.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 2: False positive and false negative rates vs n
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for dist_label, dist_val in [("Normal", "normal"), ("t5", "t5"), ("t7", "t7")]:
        for cov_label, cov_val in [("Indep", "independent"), ("Corr", "correlated")]:
            mask = (
                (df["garch_order"] == "(1,1)") &
                (df["covariate_type"] == cov_val) &
                (df["d"] == 5) &
                (df["dist"] == dist_val)
            )
            sub = df[mask].sort_values("n")
            if len(sub) == 0:
                continue
            label = f"{dist_label} {cov_label}"
            axes[0].plot(sub["n"], sub["by_mean_fp"], "o-", label=label, linewidth=1.5)
            axes[1].plot(sub["n"], sub["by_mean_fn"], "o-", label=label, linewidth=1.5)

    for ax, title in zip(axes, ["Mean False Positives vs n", "Mean False Negatives vs n"]):
        ax.set_xscale("log")
        ax.set_xlabel("Sample Size n (log scale)")
        ax.set_ylabel("Count")
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2)

    plt.suptitle("Exp 1: FP and FN Convergence — GARCH(1,1)-X d=5", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "exp1_fp_fn_convergence.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 3: Per-covariate selection frequencies for d=5 GARCH(1,1)-X Normal
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    true_support_5 = TRUE_SUPPORT[5]

    for ax, cov_type in zip(axes, ["independent", "correlated"]):
        mask = (
            (df["garch_order"] == "(1,1)") &
            (df["covariate_type"] == cov_type) &
            (df["d"] == 5) &
            (df["dist"] == "normal")
        )
        sub = df[mask].sort_values("n")
        if len(sub) == 0:
            continue

        x = np.arange(5)
        width = 0.2
        n_vals = sub["n"].values
        colors = plt.cm.viridis(np.linspace(0, 1, len(n_vals)))

        for i, (n_val, color) in enumerate(zip(n_vals, colors)):
            row = sub[sub["n"] == n_val].iloc[0]
            freqs = [row[f"sel_freq_k{k+1}"] for k in range(5)]
            ax.bar(x + i * width, freqs, width, label=f"n={n_val}", color=color, alpha=0.8)

        ax.set_xticks(x + width * (len(n_vals) - 1) / 2)
        ax.set_xticklabels([f"γ{k+1}" + (" ✓" if k in true_support_5 else " ✗") for k in range(5)])
        ax.set_ylabel("Selection Frequency")
        ax.set_title(f"GARCH(1,1)-X d=5 Normal — {cov_type.capitalize()} Covariates")
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.axhline(y=1.0, color="green", linestyle="--", alpha=0.5, label="Target (true)")
        ax.axhline(y=0.0, color="red", linestyle="--", alpha=0.5, label="Target (null)")

    plt.suptitle("Exp 1: Per-Covariate Selection Frequencies (✓=true signal, ✗=null)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "exp1_selection_frequencies.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Plots saved to {save_dir}")


def save_results(df: pd.DataFrame, save_dir: str = RESULTS_DIR) -> None:
    """Save results to CSV and update RESULTS.md."""
    csv_path = os.path.join(save_dir, "exp1_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")


if __name__ == "__main__":
    print("=" * 70)
    print("Experiment 1: Asymptotic Consistency of BY-FDR in GARCH-X Models")
    print("=" * 70)

    df = run_exp1(
        sample_sizes=SAMPLE_SIZES,
        n_reps=N_REPS,
        n_jobs=N_JOBS,
        verbose=True,
    )

    save_results(df)
    plot_convergence(df)

    print("\nSummary Table (BY exact recovery probability):")
    pivot = df.pivot_table(
        values="by_exact_recovery",
        index=["garch_order", "covariate_type", "d", "dist"],
        columns="n",
        aggfunc="mean",
    )
    print(pivot.to_string())
    print("\nExp 1 complete.")
