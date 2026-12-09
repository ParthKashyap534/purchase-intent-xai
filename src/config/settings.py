"""Typed configuration loader driven by src/config/config.yaml."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    """Project metadata and global deterministic seed."""

    name: str
    version: str
    random_seed: int = Field(default=42, ge=0)


class PathsConfig(BaseModel):
    """Canonical repository file and directory paths."""

    dataset_csv: Path
    data_dictionary_csv: Path
    artifacts_dir: Path
    preprocessor_file: Path
    model_file: Path
    pipeline_file: Path
    thin_slice_file: Path
    mlflow_tracking_uri: str
    mlflow_experiment_name: str


class DataConfig(BaseModel):
    """Schema definitions and split parameters."""

    target_column: str
    test_size: float = Field(default=0.20, gt=0.0, lt=1.0)
    cv_folds: int = Field(default=5, ge=2)
    include_page_values: bool = True
    numeric_count_columns: list[str]
    numeric_duration_columns: list[str]
    numeric_rate_columns: list[str]
    categorical_string_columns: list[str]
    categorical_int_id_columns: list[str]
    boolean_columns: list[str]

    @property
    def all_numeric_columns(self) -> list[str]:
        """Return all continuous and count numeric feature columns."""
        cols = (
            self.numeric_count_columns + self.numeric_duration_columns + self.numeric_rate_columns
        )
        if not self.include_page_values:
            cols = [col for col in cols if col != "PageValues"]
        return cols

    @property
    def all_categorical_columns(self) -> list[str]:
        """Return all categorical feature columns including int-coded IDs."""
        return (
            self.categorical_string_columns + self.categorical_int_id_columns + self.boolean_columns
        )

    @property
    def all_feature_columns(self) -> list[str]:
        """Return all 17 expected input feature columns."""
        return (
            self.numeric_count_columns
            + self.numeric_duration_columns
            + self.numeric_rate_columns
            + self.categorical_string_columns
            + self.categorical_int_id_columns
            + self.boolean_columns
        )


class BusinessConfig(BaseModel):
    """Economic assumptions for value-based decision thresholding."""

    conversion_value: float = Field(gt=0.0)
    intervention_cost: float = Field(ge=0.0)
    default_threshold: float = Field(gt=0.0, lt=1.0)


class ApiConfig(BaseModel):
    """REST service host and port settings."""

    host: str = "0.0.0.0"
    port: int = 8000


class AppSettings(BaseModel):
    """Root application configuration object."""

    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    business: BusinessConfig
    api: ApiConfig


@lru_cache(maxsize=1)
def get_settings(config_path: str | Path = "src/config/config.yaml") -> AppSettings:
    """Load and validate application settings from YAML once."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {path.resolve()}")

    with path.open("r", encoding="utf-8") as handle:
        raw_config: dict[str, Any] = yaml.safe_load(handle)

    return AppSettings(**raw_config)
