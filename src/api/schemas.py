"""Pydantic request and response schemas for the Purchase Intent XAI API."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field


MonthLiteral = Literal[
    "Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]
VisitorLiteral = Literal["Returning_Visitor", "New_Visitor", "Other"]


class SessionFeaturesRequest(BaseModel):
    """Input payload representing a single e-commerce browsing session."""

    Administrative: int = Field(default=2, ge=0, description="Admin/account pages visited")
    Administrative_Duration: float = Field(default=35.0, ge=0.0, description="Seconds on admin pages")
    Informational: int = Field(default=0, ge=0, description="Info/policy pages visited")
    Informational_Duration: float = Field(default=0.0, ge=0.0, description="Seconds on info pages")
    ProductRelated: int = Field(default=24, ge=0, description="Product pages visited")
    ProductRelated_Duration: float = Field(default=780.0, ge=0.0, description="Seconds on product pages")
    BounceRates: float = Field(default=0.01, ge=0.0, le=1.0, description="Average bounce rate")
    ExitRates: float = Field(default=0.02, ge=0.0, le=1.0, description="Average exit rate")
    PageValues: float = Field(default=38.5, ge=0.0, description="Average page value before conversion")
    SpecialDay: float = Field(default=0.0, ge=0.0, le=1.0, description="Closeness to special shopping day")
    Month: MonthLiteral = Field(default="Nov", description="Session month")
    OperatingSystems: int | str = Field(default=2, description="OS categorical ID")
    Browser: int | str = Field(default=2, description="Browser categorical ID")
    Region: int | str = Field(default=1, description="Geographic region ID")
    TrafficType: int | str = Field(default=2, description="Traffic source ID")
    VisitorType: VisitorLiteral = Field(default="Returning_Visitor", description="Visitor segment")
    Weekend: bool = Field(default=False, description="Whether session occurred on weekend")

    def to_model_dataframe(self) -> pd.DataFrame:
        """Convert request into a normalized 1-row DataFrame matching training schema."""
        payload = self.model_dump()
        for id_col in ("OperatingSystems", "Browser", "Region", "TrafficType"):
            payload[id_col] = str(payload[id_col])
        payload["Weekend"] = str(bool(payload["Weekend"]))
        return pd.DataFrame([payload])


class FeatureDriver(BaseModel):
    """Single feature contribution from SHAP or LIME."""

    feature: str
    impact: float
    direction: str


class PredictionResponse(BaseModel):
    """Real-time purchase intent probability and thresholded business action."""

    model_name: str
    purchase_probability: float
    optimal_threshold: float
    predicted_purchase: bool
    recommended_action: str


class ExplanationResponse(PredictionResponse):
    """Prediction enriched with local SHAP & LIME explanations."""

    summary_text: str
    shap_top_drivers: list[FeatureDriver]
    lime_top_rules: list[FeatureDriver]


class BatchPredictionRequest(BaseModel):
    """Batch scoring payload for multiple sessions."""

    sessions: list[SessionFeaturesRequest] = Field(min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    """Batch scoring summary and per-session predictions."""

    total_sessions: int
    high_intent_count: int
    predictions: list[PredictionResponse]