"""Leakage-safe preprocessing ColumnTransformer and full feature pipeline."""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

from src.config.settings import AppSettings, get_settings
from src.features.engineering import (
    ENGINEERED_NUMERIC_FEATURES,
    BehaviouralFeatureEngineer,
)


def build_feature_and_preprocessing_pipeline(
    settings: AppSettings | None = None,
    include_page_values: bool | None = None,
) -> Pipeline:
    """Construct an end-to-end leak-free feature + preprocessing pipeline."""
    cfg = settings or get_settings()
    use_pv = (
        cfg.data.include_page_values
        if include_page_values is None
        else include_page_values
    )

    skewed_cols = (
        cfg.data.numeric_count_columns
        + cfg.data.numeric_duration_columns
        + ["TotalPages", "TotalDuration", "AvgTimePerProductPage"]
    )
    rate_cols = [
        col
        for col in (
            cfg.data.numeric_rate_columns
            + ["ProductPageShare", "ProductTimeShare", "BounceToExitRatio", "IsReturningVisitor"]
        )
        if use_pv or col != "PageValues"
    ]
    categorical_cols = cfg.data.all_categorical_columns

    skewed_numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", RobustScaler()),
        ]
    )

    rate_numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("skewed_num", skewed_numeric_transformer, skewed_cols),
            ("rate_num", rate_numeric_transformer, rate_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineer", BehaviouralFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def get_expected_engineered_columns() -> list[str]:
    """Return names of domain features added by BehaviouralFeatureEngineer."""
    return list(ENGINEERED_NUMERIC_FEATURES)