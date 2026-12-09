"""Domain-driven behavioural feature engineering and multi-lens feature selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from src.config.settings import AppSettings, get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

ENGINEERED_NUMERIC_FEATURES: list[str] = [
    "TotalPages",
    "TotalDuration",
    "ProductPageShare",
    "ProductTimeShare",
    "AvgTimePerProductPage",
    "BounceToExitRatio",
    "IsReturningVisitor",
]


class BehaviouralFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create high-intent session ratio features inside a scikit-learn Pipeline."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> BehaviouralFeatureEngineer:
        """Stateless transformer fit method."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute engineered behavioural ratios without mutating the input DataFrame."""
        df = X.copy()

        total_pages = df["Administrative"] + df["Informational"] + df["ProductRelated"]
        total_duration = (
            df["Administrative_Duration"]
            + df["Informational_Duration"]
            + df["ProductRelated_Duration"]
        )

        df["TotalPages"] = total_pages
        df["TotalDuration"] = total_duration
        df["ProductPageShare"] = df["ProductRelated"] / (total_pages + 1e-5)
        df["ProductTimeShare"] = df["ProductRelated_Duration"] / (total_duration + 1e-5)
        df["AvgTimePerProductPage"] = df["ProductRelated_Duration"] / (
            df["ProductRelated"] + 1.0
        )
        df["BounceToExitRatio"] = df["BounceRates"] / (df["ExitRates"] + 1e-5)
        df["IsReturningVisitor"] = (
            df["VisitorType"].astype(str) == "Returning_Visitor"
        ).astype(float)

        return df


def evaluate_feature_importance_two_lenses(
    X_train_transformed: np.ndarray,
    y_train: pd.Series,
    X_val_transformed: np.ndarray,
    y_val: pd.Series,
    feature_names: list[str],
    settings: AppSettings | None = None,
) -> pd.DataFrame:
    """Evaluate feature importance via tree impurity AND permutation importance."""
    cfg = settings or get_settings()
    probe = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=cfg.project.random_seed,
        n_jobs=-1,
    )
    probe.fit(X_train_transformed, y_train)

    perm = permutation_importance(
        probe,
        X_val_transformed,
        y_val,
        scoring="average_precision",
        n_repeats=5,
        random_state=cfg.project.random_seed,
        n_jobs=-1,
    )

    report = pd.DataFrame(
        {
            "feature": feature_names,
            "model_importance": probe.feature_importances_,
            "permutation_pr_auc_drop": perm.importances_mean,
        }
    ).sort_values(by="permutation_pr_auc_drop", ascending=False)

    logger.info(
        "Evaluated %d transformed features across model-based & permutation lenses.",
        len(report),
    )
    return report.reset_index(drop=True)