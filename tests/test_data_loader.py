"""Unit tests for schema-validating session data ingestion."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype, is_string_dtype
import pytest

from src.config.settings import get_settings
from src.data.loader import (
    DataIngestionError,
    SchemaValidationError,
    SessionDataLoader,
    load_sessions_data,
)


def _sample_valid_df() -> pd.DataFrame:
    """Construct a small valid DataFrame matching the 18-column schema."""
    return pd.DataFrame(
        {
            "Administrative": [2, 0],
            "Administrative_Duration": [35.5, 0.0],
            "Informational": [0, 1],
            "Informational_Duration": [0.0, 15.0],
            "ProductRelated": [25, 4],
            "ProductRelated_Duration": [820.0, 45.0],
            "BounceRates": [0.01, 0.05],
            "ExitRates": [0.02, 0.08],
            "PageValues": [42.5, 0.0],
            "SpecialDay": [0.0, 0.4],
            "Month": ["Nov", "May"],
            "OperatingSystems": [1, 2],
            "Browser": [1, 2],
            "Region": [1, 3],
            "TrafficType": [2, 7],
            "VisitorType": ["Returning_Visitor", "New_Visitor"],
            "Weekend": [False, True],
            "Converted": [1, 0],
        }
    )


def test_real_dataset_loads_cleanly() -> None:
    """Verify the bundled 12,000-row dataset loads and passes all schema checks."""
    settings = get_settings()
    if not settings.paths.dataset_csv.exists():
        pytest.skip("Dataset CSV not present in test workspace.")

    df = load_sessions_data()
    assert df.shape == (12000, 18)
    for id_col in settings.data.categorical_int_id_columns:
        assert is_string_dtype(df[id_col])
        assert not is_numeric_dtype(df[id_col])


def test_missing_file_raises_ingestion_error() -> None:
    """Verify missing CSV files fail loudly with DataIngestionError."""
    loader = SessionDataLoader()
    with pytest.raises(DataIngestionError):
        loader.load(csv_path=Path("dataset/non_existent_file.csv"))


def test_missing_column_raises_schema_error(tmp_path: Path) -> None:
    """Verify dropping a required column raises SchemaValidationError."""
    bad_df = _sample_valid_df().drop(columns=["PageValues"])
    bad_csv = tmp_path / "bad_schema.csv"
    bad_df.to_csv(bad_csv, index=False)

    loader = SessionDataLoader()
    with pytest.raises(SchemaValidationError):
        loader.load(csv_path=bad_csv)


def test_invalid_target_values_raise_schema_error(tmp_path: Path) -> None:
    """Verify non-binary values in Converted raise SchemaValidationError."""
    bad_df = _sample_valid_df()
    bad_df.loc[0, "Converted"] = 99
    bad_csv = tmp_path / "bad_target.csv"
    bad_df.to_csv(bad_csv, index=False)

    loader = SessionDataLoader()
    with pytest.raises(SchemaValidationError):
        loader.load(csv_path=bad_csv)
