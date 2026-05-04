"""
Selection quality metrics for GARCH-X variable selection experiments.

Computes per-replication and aggregated metrics for support recovery:
- Exact set recovery
- True/false positives and negatives
- False discovery proportion
- Per-covariate selection frequencies
"""

from __future__ import annotations

from typing import Dict, List, Set

import numpy as np
from numpy.typing import NDArray


def compute_selection_metrics(
    selected: NDArray[np.int64],
    true_support: NDArray[np.int64],
    d: int,
) -> Dict[str, float]:
    """
    Compute support recovery metrics for a single replication.

    Parameters
    ----------
    selected : NDArray[np.int64]
        Indices of selected covariates (0-indexed).
    true_support : NDArray[np.int64]
        Indices of truly relevant covariates (0-indexed).
    d : int
        Total number of candidate covariates.

    Returns
    -------
    Dict[str, float]
        Dictionary with keys:
        - 'exact_recovery': 1 if selected == true_support, else 0
        - 'tp': true positives (correctly selected)
        - 'fp': false positives (incorrectly selected)
        - 'tn': true negatives (correctly excluded)
        - 'fn': false negatives (incorrectly excluded)
        - 'fdp': false discovery proportion V/R (0 if R=0)
        - 'n_selected': total number selected
    """
    selected_set = set(selected.tolist())
    true_set = set(true_support.tolist())
    null_set = set(range(d)) - true_set

    tp = len(selected_set & true_set)
    fp = len(selected_set & null_set)
    tn = len(null_set - selected_set)
    fn = len(true_set - selected_set)

    exact_recovery = 1.0 if selected_set == true_set else 0.0

    R = len(selected_set)
    fdp = fp / R if R > 0 else 0.0

    # Validate accounting identities
    assert tp + fn == len(true_set), "TP + FN must equal number of true signals"
    assert tn + fp == len(null_set), "TN + FP must equal number of nulls"

    return {
        "exact_recovery": exact_recovery,
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "fdp": fdp,
        "n_selected": float(R),
    }


def compute_selection_frequencies(
    selected_list: List[NDArray[np.int64]],
    d: int,
) -> NDArray[np.float64]:
    """
    Compute per-covariate selection frequencies over replications.

    Parameters
    ----------
    selected_list : List[NDArray[np.int64]]
        List of selected index arrays, one per replication.
    d : int
        Total number of candidate covariates.

    Returns
    -------
    NDArray[np.float64]
        Selection frequency for each covariate, shape (d,).
    """
    n_reps = len(selected_list)
    counts = np.zeros(d)
    for sel in selected_list:
        counts[sel] += 1
    return counts / n_reps


def aggregate_metrics(
    metrics_list: List[Dict[str, float]],
) -> Dict[str, float]:
    """
    Aggregate per-replication metrics over Monte Carlo replications.

    Parameters
    ----------
    metrics_list : List[Dict[str, float]]
        List of metric dictionaries, one per replication.

    Returns
    -------
    Dict[str, float]
        Aggregated metrics with mean values.
    """
    if not metrics_list:
        return {}

    keys = metrics_list[0].keys()
    aggregated = {}
    for key in keys:
        values = [m[key] for m in metrics_list]
        aggregated[f"mean_{key}"] = float(np.mean(values))
        aggregated[f"std_{key}"] = float(np.std(values))

    return aggregated
