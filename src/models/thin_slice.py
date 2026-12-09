"""Thin end-to-end baseline slice: CSV -> baseline pipeline -> saved artifact -> prediction."""

from __future__ import annotations

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config.settings import get_settings
from src.data.loader import load_sessions_data
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_thin_slice() -> float:
    """Train a fast baseline pipeline, persist it, and score one sample session."""
    settings = get_settings()
    df = load_sessions_data(settings=settings)

    target_col = settings.data.target_column
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=settings.data.test_size,
        random_state=settings.project.random_seed,
        stratify=y,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), settings.data.all_numeric_columns),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                settings.data.all_categorical_columns,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=settings.project.random_seed,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    artifact_path = settings.paths.thin_slice_file
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifact_path)
    logger.info("Saved thin-slice artifact to %s", artifact_path)

    loaded_pipeline: Pipeline = joblib.load(artifact_path)
    sample_row = X_test.iloc[[0]]
    purchase_prob = float(loaded_pipeline.predict_proba(sample_row)[0, 1])
    logger.info("Thin-slice single-session purchase probability: %.4f", purchase_prob)
    return purchase_prob


if __name__ == "__main__":
    run_thin_slice()
