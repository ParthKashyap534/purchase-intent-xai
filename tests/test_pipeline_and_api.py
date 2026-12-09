"""Automated tests for preprocessing pipeline, business threshold, and FastAPI endpoints."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from src.api.app import app
from src.config.settings import get_settings
from src.data.loader import load_sessions_data
from src.models.threshold import optimize_business_threshold
from src.preprocessing.pipeline import build_feature_and_preprocessing_pipeline


def test_feature_and_preprocessing_pipeline_shape_and_nulls() -> None:
    """Verify leakage-safe pipeline engineers features and outputs finite numeric matrix."""
    settings = get_settings()
    df = load_sessions_data(settings=settings).head(100)
    X = df.drop(columns=[settings.data.target_column])
    y = df[settings.data.target_column]

    pipe = build_feature_and_preprocessing_pipeline(settings=settings)
    X_transformed = pipe.fit_transform(X, y)

    assert X_transformed.shape[0] == 100
    assert X_transformed.shape[1] > X.shape[1]
    assert not np.isnan(X_transformed).any()


def test_business_threshold_optimizer() -> None:
    """Verify profit-maximizing threshold selection works on synthetic probabilities."""
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_proba = np.array([0.05, 0.12, 0.25, 0.30, 0.72, 0.91])

    res = optimize_business_threshold(
        y_true=y_true,
        y_proba=y_proba,
        conversion_value=2000.0,
        intervention_cost=150.0,
    )
    assert 0.05 <= res.optimal_threshold <= 0.95
    assert res.net_profit >= res.baseline_profit_at_05


def test_fastapi_health_predict_and_explain() -> None:
    """Verify /health, /predict, and /explain return valid 200 responses."""
    sample_payload = {
        "Administrative": 2,
        "Administrative_Duration": 40.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 28,
        "ProductRelated_Duration": 890.0,
        "BounceRates": 0.01,
        "ExitRates": 0.02,
        "PageValues": 45.0,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
    }

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"

        pred = client.post("/predict", json=sample_payload)
        assert pred.status_code == 200
        pred_data = pred.json()
        assert 0.0 <= pred_data["purchase_probability"] <= 1.0
        assert isinstance(pred_data["predicted_purchase"], bool)

        exp = client.post("/explain", json=sample_payload)
        assert exp.status_code == 200
        exp_data = exp.json()
        assert len(exp_data["shap_top_drivers"]) > 0
        assert len(exp_data["lime_top_rules"]) > 0