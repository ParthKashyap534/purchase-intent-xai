"""Business-value threshold optimization off the Precision-Recall curve."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class ThresholdEvaluation:
    """Container for threshold sweep results and chosen business operating point."""

    optimal_threshold: float
    net_profit: float
    baseline_profit_at_05: float
    curve_df: pd.DataFrame
    metrics_at_optimal: dict[str, float]
    confusion_matrix_values: list[list[int]]


def compute_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute imbalance-aware classification metrics at a given probability cutoff."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def optimize_business_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    conversion_value: float,
    intervention_cost: float,
) -> ThresholdEvaluation:
    """Select the probability threshold maximizing expected net business value."""
    y_true_arr = np.asarray(y_true, dtype=int)
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rows: list[dict[str, float]] = []

    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        tp = int(np.sum((y_true_arr == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true_arr == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true_arr == 1) & (y_pred == 0)))

        targeted_sessions = tp + fp
        net_profit = (tp * conversion_value) - (targeted_sessions * intervention_cost)
        prec = tp / targeted_sessions if targeted_sessions > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_val = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        rows.append(
            {
                "threshold": float(thresh),
                "net_profit": float(net_profit),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1_val),
                "targeted_sessions": float(targeted_sessions),
                "captured_buyers": float(tp),
            }
        )

    curve_df = pd.DataFrame(rows)
    best_idx = int(curve_df["net_profit"].idxmax())
    best_row = curve_df.loc[best_idx]
    optimal_thresh = float(best_row["threshold"])

    row_05 = curve_df.loc[(curve_df["threshold"] - 0.50).abs().idxmin()]
    baseline_profit = float(row_05["net_profit"])

    best_preds = (y_proba >= optimal_thresh).astype(int)
    cm = confusion_matrix(y_true_arr, best_preds).tolist()
    metrics_opt = compute_classification_metrics(y_true_arr, y_proba, optimal_thresh)

    return ThresholdEvaluation(
        optimal_threshold=optimal_thresh,
        net_profit=float(best_row["net_profit"]),
        baseline_profit_at_05=baseline_profit,
        curve_df=curve_df,
        metrics_at_optimal=metrics_opt,
        confusion_matrix_values=cm,
    )