"""
Experiment 2: Finite-sample Monte Carlo replication of the paper's four
GARCH-X simulation scenarios.

Reproduces the paper's simulation evidence for variable selection in GARCH-X
models using one-sided Wald tests, boundary-adjusted p-values, and the
Benjamini-Yekutieli FDR procedure.

96 configuration cells: 4 scenarios x 2 dimensions x 3 distributions x 4 sample sizes
500 replications per cell
Fixed alpha = 0.05 for finite-sample simulations
"""

from __future__ import annotations

import os
import sys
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.simulation.scenarios import SCENARIO_PARAMS, GAMMA_PARAMS, TRUE_SUPPORT
from src.simulation.monte_carlo import run_monte_carlo

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SAMPLE_SIZES = [500, 1000, 5000, 10000]
N_REPS = 500
BURN_IN = 1000
ALPHA_FIXED = 0.05
N_JOBS = -1

# Scenario definitions
SCENARIOS = {
    1: {"garch_key": "garch11", "cov_type": "independent", "label": "Sc1: GARCH(1,1)-X Indep"},
    2: {"garch_key": "garch11", "cov_type": "correlated",  "label": "Sc2: GARCH(1,1)-X Corr"},
    3: {"garch_key": "garch21", "cov_type": "independent", "label": "Sc3: GARCH(2,1)-X Indep"},
    4: {"garch_key": "garch21", "cov_type": "correlated",  "label": "Sc4: GARCH(2,1)-X Corr"},
}


def run_exp2(
    sample_sizes: List[int] = SAMPLE_SIZES,
    n_reps: int = N_REPS,
    n_jobs: int = N_JOBS,
    verbose: bool = True,
    compute_ic: bool = True,
) -> pd.DataFrame:
    """
    Run the finite-sample Monte Carlo replication experiment.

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
    compute_ic : bool
        Whether to compute AIC/BIC for model comparison.

    Returns
    -------
    pd.DataFrame
        Results table with all 96 configuration cells.
    """
    all_results = []
    total_configs = len(SCENARIOS) * 2 * 3 * len(sample_sizes)
    cfg_count = 0

    for sc_id, sc_info in SCENARIOS.items():
        garch_key = sc_info["garch_key"]
        cov_type = sc_info["cov_type"]
        sp = SCENARIO_PARAMS[garch_key]
        p, q = sp["garch_order"]

        for d in [5, 8]:
            gamma_true = GAMMA_PARAMS[d]
            true_support = TRUE_SUPPORT[d]

            for dist in ["normal", "t5", "t7"]:
                for n in sample_sizes:
                    cfg_count += 1

                    if verbose:
                        print(
                            f"[{cfg_count}/{total_configs}] "
                            f"Sc{sc_id} | d={d} | {dist} | n={n}"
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
                        alpha_level=ALPHA_FIXED,
                        burn_in=BURN_IN,
                        base_seed=100 + sc_id * 1000 + d * 100,
                        n_jobs=n_jobs,
                        compute_ic=compute_ic,
                    )
                    elapsed = time.time() - t0

                    row = {
                        "scenario": sc_id,
                        "scenario_label": sc_info["label"],
                        "garch_order": f"({p},{q})",
                        "covariate_type": cov_type,
                        "d": d,
                        "dist": dist,
                        "n": n,
                        "alpha": ALPHA_FIXED,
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

                    # Bonferroni metrics
                    bonf = mc_result["bonferroni"]
                    row.update({
                        "bonf_exact_recovery": bonf["mean_exact_recovery"],
                        "bonf_mean_tp": bonf["mean_tp"],
                        "bonf_mean_fp": bonf["mean_fp"],
                        "bonf_mean_fdp": bonf["mean_fdp"],
                    })

                    # Per-covariate selection frequencies
                    sel_freq = mc_result["sel_freq"]
                    for k in range(d):
                        row[f"sel_freq_k{k+1}"] = sel_freq[k]

                    # IC comparison
                    if compute_ic and mc_result["ic"]:
                        for model_name in ["null", "full", "selected"]:
                            if model_name in mc_result["ic"]:
                                row[f"ic_{model_name}_aic"] = mc_result["ic"][model_name]["mean_aic"]
                                row[f"ic_{model_name}_bic"] = mc_result["ic"][model_name]["mean_bic"]

                    all_results.append(row)

                    if verbose:
                        print(
                            f"  -> exact_recovery={by['mean_exact_recovery']:.3f}, "
                            f"tp={by['mean_tp']:.2f}, fp={by['mean_fp']:.2f}, "
                            f"fn={by['mean_fn']:.2f} [{elapsed:.1f}s]"
                        )

    df = pd.DataFrame(all_results)
    return df


def plot_exp2_results(df: pd.DataFrame, save_dir: str = RESULTS_DIR) -> None:
    """
    Create visualization plots for exp_2 results.

    Parameters
    ----------
    df : pd.DataFrame
        Results from run_exp2.
    save_dir : str
        Directory to save plots.
    """
    sns.set_style("whitegrid")

    # Plot 1: Exact recovery probability by scenario, d, dist, n
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    for row_idx, d in enumerate([5, 8]):
        for col_idx, sc_id in enumerate([1, 2, 3, 4]):
            ax = axes[row_idx, col_idx]
            sc_info = SCENARIOS[sc_id]

            for dist, marker in [("normal", "o"), ("t5", "s"), ("t7", "^")]:
                mask = (
                    (df["scenario"] == sc_id) &
                    (df["d"] == d) &
                    (df["dist"] == dist)
                )
                sub = df[mask].sort_values("n")
                if len(sub) == 0:
                    continue
                ax.plot(sub["n"], sub["by_exact_recovery"],
                        marker=marker, linestyle="-", label=dist, linewidth=1.5)

            ax.set_xscale("log")
            ax.set_xlabel("n")
            ax.set_ylabel("Exact Recovery Prob.")
            ax.set_title(f"{sc_info['label']}\nd={d}", fontsize=9)
            ax.legend(fontsize=7)
            ax.set_ylim(-0.05, 1.05)

    plt.suptitle("Exp 2: Exact Support Recovery Probability by Scenario\n(BY, α=0.05)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "exp2_exact_recovery.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 2: Mean TP and FP by scenario
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax_idx, (sc_id, d) in enumerate([(1, 5), (2, 5), (3, 8), (4, 8)]):
        ax = axes[ax_idx // 2, ax_idx % 2]
        sc_info = SCENARIOS[sc_id]

        for dist, marker in [("normal", "o"), ("t5", "s"), ("t7", "^")]:
            mask = (
                (df["scenario"] == sc_id) &
                (df["d"] == d) &
                (df["dist"] == dist)
            )
            sub = df[mask].sort_values("n")
            if len(sub) == 0:
                continue
            ax.plot(sub["n"], sub["by_mean_tp"], marker=marker, linestyle="-",
                    label=f"TP {dist}", linewidth=1.5)
            ax.plot(sub["n"], sub["by_mean_fp"], marker=marker, linestyle="--",
                    label=f"FP {dist}", linewidth=1.5, alpha=0.7)

        n_true = len(TRUE_SUPPORT[d])
        ax.axhline(y=n_true, color="green", linestyle=":", alpha=0.7, label=f"True signals ({n_true})")
        ax.axhline(y=0, color="red", linestyle=":", alpha=0.7, label="FP target (0)")
        ax.set_xscale("log")
        ax.set_xlabel("n")
        ax.set_ylabel("Count")
        ax.set_title(f"{sc_info['label']} d={d}", fontsize=10)
        ax.legend(fontsize=7, ncol=2)

    plt.suptitle("Exp 2: Mean True Positives (solid) and False Positives (dashed)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "exp2_tp_fp.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 3: AIC/BIC comparison (if available)
    if "ic_null_aic" in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        for ax, ic_type in zip(axes, ["aic", "bic"]):
            mask = (df["scenario"] == 1) & (df["d"] == 5) & (df["dist"] == "normal")
            sub = df[mask].sort_values("n")
            if len(sub) == 0:
                continue

            for model, color in [("null", "blue"), ("full", "red"), ("selected", "green")]:
                col = f"ic_{model}_{ic_type}"
                if col in sub.columns:
                    ax.plot(sub["n"], sub[col], "o-", label=model.capitalize(),
                            color=color, linewidth=2)

            ax.set_xscale("log")
            ax.set_xlabel("n")
            ax.set_ylabel(ic_type.upper())
            ax.set_title(f"Sc1 d=5 Normal — {ic_type.upper()} Comparison")
            ax.legend()

        plt.suptitle("Exp 2: Model Comparison by AIC/BIC", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "exp2_ic_comparison.png"), dpi=150, bbox_inches="tight")
        plt.close()

    print(f"Plots saved to {save_dir}")


def print_benchmark_comparison(df: pd.DataFrame) -> None:
    """
    Print comparison against paper benchmark values.

    Paper benchmark: Scenario 1 d=5 Normal:
    - n=500: avg correctly selected ≈ 1.96
    - n>=5000: avg correctly selected ≈ 3.00
    """
    print("\n" + "=" * 60)
    print("Benchmark Comparison (Scenario 1, d=5, Normal)")
    print("Paper: avg TP ≈ 1.96 at n=500, ≈ 3.00 at n>=5000")
    print("=" * 60)

    mask = (df["scenario"] == 1) & (df["d"] == 5) & (df["dist"] == "normal")
    sub = df[mask].sort_values("n")
    if len(sub) > 0:
        print(sub[["n", "by_mean_tp", "by_mean_fp", "by_exact_recovery"]].to_string(index=False))


def save_results(df: pd.DataFrame, save_dir: str = RESULTS_DIR) -> None:
    """Save results to CSV."""
    csv_path = os.path.join(save_dir, "exp2_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")


if __name__ == "__main__":
    print("=" * 70)
    print("Experiment 2: Finite-Sample Monte Carlo Replication")
    print("=" * 70)

    df = run_exp2(
        sample_sizes=SAMPLE_SIZES,
        n_reps=N_REPS,
        n_jobs=N_JOBS,
        verbose=True,
        compute_ic=True,
    )

    save_results(df)
    plot_exp2_results(df)
    print_benchmark_comparison(df)

    print("\nSummary Table (BY exact recovery, d=5):")
    pivot = df[df["d"] == 5].pivot_table(
        values="by_exact_recovery",
        index=["scenario", "dist"],
        columns="n",
        aggfunc="mean",
    )
    print(pivot.round(3).to_string())
    print("\nExp 2 complete.")
