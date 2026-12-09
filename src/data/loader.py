"""Schema-validating data ingestion layer for e-commerce sessions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from src.config.settings import AppSettings, get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataIngestionError(Exception):
    """Raised when the dataset file cannot be found or read."""


class SchemaValidationError(Exception):
    """Raised when the dataset violates expected columns, dtypes, or value constraints."""


class SessionDataLoader:
    """Validates, normalizes types, and loads session data from disk."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def load(
        self, csv_path: str | Path | None = None, drop_duplicates: bool = True
    ) -> pd.DataFrame:
        """Load ecommerce_sessions.csv, validate schema, and normalize column types."""
        target_path = Path(csv_path) if csv_path is not None else self.settings.paths.dataset_csv

        if not target_path.exists():
            msg = f"Dataset file not found at '{target_path.resolve()}'."
            logger.error(msg)
            raise DataIngestionError(msg)

        try:
            df = pd.read_csv(target_path)
        except Exception as exc:
            msg = f"Failed to parse CSV at '{target_path}': {exc}"
            logger.error(msg)
            raise DataIngestionError(msg) from exc

        if df.empty:
            msg = f"Dataset at '{target_path}' is empty (0 rows)."
            logger.error(msg)
            raise SchemaValidationError(msg)

        cleaned_df = self.validate_and_normalize(df, drop_duplicates=drop_duplicates)
        logger.info(
            "Loaded %d valid sessions (%d columns) from %s | Positive conversion rate: %.2f%%",
            len(cleaned_df),
            cleaned_df.shape[1],
            target_path,
            cleaned_df[self.settings.data.target_column].mean() * 100,
        )
        return cleaned_df

    def validate_and_normalize(
        self, df: pd.DataFrame, drop_duplicates: bool = True
    ) -> pd.DataFrame:
        """Validate columns, dtypes, and target integrity; cast int-coded IDs to string."""
        data_cfg = self.settings.data
        target_col = data_cfg.target_column
        expected_cols = set(data_cfg.all_feature_columns + [target_col])

        missing_cols = sorted(expected_cols - set(df.columns))
        if missing_cols:
            msg = f"Missing required dataset columns: {missing_cols}"
            logger.error(msg)
            raise SchemaValidationError(msg)

        validated = df[data_cfg.all_feature_columns + [target_col]].copy()

        raw_numeric_cols = (
            data_cfg.numeric_count_columns
            + data_cfg.numeric_duration_columns
            + data_cfg.numeric_rate_columns
        )
        for col in raw_numeric_cols:
            if not is_numeric_dtype(validated[col]):
                msg = f"Column '{col}' must be numeric, found dtype '{validated[col].dtype}'."
                logger.error(msg)
                raise SchemaValidationError(msg)

        if validated[target_col].isnull().any():
            msg = f"Target column '{target_col}' contains null values."
            logger.error(msg)
            raise SchemaValidationError(msg)

        unique_targets = set(validated[target_col].unique())
        if not unique_targets.issubset({0, 1}):
            msg = (
                f"Target column '{target_col}' must contain only {{0, 1}}, found {unique_targets}."
            )
            logger.error(msg)
            raise SchemaValidationError(msg)
        validated[target_col] = validated[target_col].astype(int)

        for col in data_cfg.boolean_columns:
            valid_bool = is_bool_dtype(validated[col]) or set(
                validated[col].dropna().unique()
            ).issubset({0, 1})
            if not valid_bool:
                msg = f"Boolean column '{col}' contains invalid values."
                logger.error(msg)
                raise SchemaValidationError(msg)
            validated[col] = validated[col].astype(bool).astype(str)

        for col in data_cfg.categorical_int_id_columns + data_cfg.categorical_string_columns:
            if validated[col].isnull().any():
                validated[col] = validated[col].fillna("Missing")
            validated[col] = validated[col].astype(str)

        if drop_duplicates:
            before_count = len(validated)
            validated = validated.drop_duplicates().reset_index(drop=True)
            removed = before_count - len(validated)
            if removed > 0:
                logger.warning("Removed %d exact duplicate session rows.", removed)

        return validated


def load_sessions_data(
    csv_path: str | Path | None = None,
    settings: AppSettings | None = None,
) -> pd.DataFrame:
    """Convenience single-entry loader shared across notebooks, API, and dashboard."""
    loader = SessionDataLoader(settings=settings)
    return loader.load(csv_path=csv_path)
