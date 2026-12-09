"""FastAPI real-time purchase intent scoring and XAI explanation service."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ExplanationResponse,
    FeatureDriver,
    PredictionResponse,
    SessionFeaturesRequest,
)
from src.config.settings import get_settings
from src.explain.explainer import PurchaseIntentExplainer
from src.utils.logger import get_logger

logger = get_logger(__name__)
APP_STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load trained pipeline and SHAP/LIME explainer once on startup."""
    settings = get_settings()
    logger.info("Loading PurchaseIntentExplainer and champion pipeline for API serving...")
    explainer = PurchaseIntentExplainer(settings=settings)
    APP_STATE["settings"] = settings
    APP_STATE["explainer"] = explainer
    yield
    APP_STATE.clear()


app = FastAPI(
    title="E-Commerce Purchase Intent XAI API",
    description="Real-time purchase propensity scoring with SHAP & LIME explanations.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_explainer() -> PurchaseIntentExplainer:
    explainer = APP_STATE.get("explainer")
    if explainer is None:
        settings = get_settings()
        explainer = PurchaseIntentExplainer(settings=settings)
        APP_STATE["explainer"] = explainer
    return explainer


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Liveness and model readiness check."""
    explainer = _get_explainer()
    return {
        "status": "healthy",
        "model_name": explainer.metadata.get("best_model_name", "Champion"),
        "optimal_threshold": explainer.metadata.get("optimal_threshold", 0.35),
    }


@app.get("/metadata")
def model_metadata() -> dict[str, Any]:
    """Return champion model metrics, threshold, and business ROI assumptions."""
    explainer = _get_explainer()
    return {
        "project_version": explainer.metadata.get("project_version", "1.0.0"),
        "best_model_name": explainer.metadata.get("best_model_name"),
        "optimal_threshold": explainer.metadata.get("optimal_threshold"),
        "metrics_at_optimal": explainer.metadata.get("metrics_at_optimal"),
        "net_profit": explainer.metadata.get("net_profit"),
        "baseline_profit_at_05": explainer.metadata.get("baseline_profit_at_05"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_session(session: SessionFeaturesRequest) -> PredictionResponse:
    """Score a single browsing session and return business intervention decision."""
    try:
        explainer = _get_explainer()
        df_row = session.to_model_dataframe()
        prob = float(explainer.pipeline.predict_proba(df_row)[0, 1])
        threshold = float(explainer.metadata.get("optimal_threshold", 0.35))
        will_buy = prob >= threshold
        action = (
            "Trigger Real-Time Retention Offer / Live Chat"
            if will_buy
            else "Standard Experience (Save Promo Budget)"
        )
        return PredictionResponse(
            model_name=str(explainer.metadata.get("best_model_name", "Champion")),
            purchase_probability=round(prob, 4),
            optimal_threshold=round(threshold, 2),
            predicted_purchase=will_buy,
            recommended_action=action,
        )
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/explain", response_model=ExplanationResponse)
def explain_session(session: SessionFeaturesRequest) -> ExplanationResponse:
    """Score a session and return local SHAP + LIME feature attributions."""
    try:
        explainer = _get_explainer()
        df_row = session.to_model_dataframe()
        exp = explainer.explain_session(df_row, top_k=6)
        threshold = float(exp.threshold)
        will_buy = exp.purchase_probability >= threshold
        action = (
            "Trigger Real-Time Retention Offer / Live Chat"
            if will_buy
            else "Standard Experience (Save Promo Budget)"
        )

        shap_drivers = [
            FeatureDriver(
                feature=str(row["feature"]),
                impact=round(float(row["shap_impact"]), 4),
                direction=str(row["direction"]),
            )
            for _, row in exp.shap_contributions.iterrows()
        ]
        lime_rules = [
            FeatureDriver(
                feature=str(row["rule"]),
                impact=round(float(row["lime_weight"]), 4),
                direction=str(row["direction"]),
            )
            for _, row in exp.lime_contributions.iterrows()
        ]

        return ExplanationResponse(
            model_name=str(explainer.metadata.get("best_model_name", "Champion")),
            purchase_probability=round(exp.purchase_probability, 4),
            optimal_threshold=round(threshold, 2),
            predicted_purchase=will_buy,
            recommended_action=action,
            summary_text=exp.summary_text,
            shap_top_drivers=shap_drivers,
            lime_top_rules=lime_rules,
        )
    except Exception as exc:
        logger.exception("Explanation failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Score multiple e-commerce sessions in a single vectorized call."""
    explainer = _get_explainer()
    threshold = float(explainer.metadata.get("optimal_threshold", 0.35))
    model_name = str(explainer.metadata.get("best_model_name", "Champion"))

    batch_df = pd.concat([item.to_model_dataframe() for item in payload.sessions], ignore_index=True)
    probs = explainer.pipeline.predict_proba(batch_df)[:, 1]

    preds: list[PredictionResponse] = []
    for prob in probs:
        p = float(prob)
        will_buy = p >= threshold
        preds.append(
            PredictionResponse(
                model_name=model_name,
                purchase_probability=round(p, 4),
                optimal_threshold=round(threshold, 2),
                predicted_purchase=will_buy,
                recommended_action=(
                    "Trigger Real-Time Retention Offer / Live Chat"
                    if will_buy
                    else "Standard Experience (Save Promo Budget)"
                ),
            )
        )

    return BatchPredictionResponse(
        total_sessions=len(preds),
        high_intent_count=sum(1 for item in preds if item.predicted_purchase),
        predictions=preds,
    )