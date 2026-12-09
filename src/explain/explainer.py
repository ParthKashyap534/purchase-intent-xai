"""Global and local Explainable AI (SHAP + LIME) engine for purchase intent."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config.settings import AppSettings, get_settings
from src.data.loader import load_sessions_data
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SessionExplanation:
    """Structured local explanation for a single e-commerce session."""

    purchase_probability: float
    decision: str
    threshold: float
    base_value: float
    shap_contributions: pd.DataFrame
    lime_contributions: pd.DataFrame
    summary_text: str


class PurchaseIntentExplainer:
    """Unified SHAP (global + local) and LIME (local surrogate) explainer."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        background_df: pd.DataFrame | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.pipeline: Pipeline = joblib.load(self.settings.paths.pipeline_file)
        self.metadata: dict[str, Any] = self._load_metadata()

        self.prep: Pipeline = self.pipeline.named_steps["prep"]
        self.clf: Any = self.pipeline.named_steps["clf"]
        self.feature_names: list[str] = self._extract_clean_feature_names()

        if background_df is None:
            full_df = load_sessions_data(settings=self.settings)
            background_df = full_df.drop(columns=[self.settings.data.target_column]).sample(
                n=min(400, len(full_df)),
                random_state=self.settings.project.random_seed,
            )

        self.X_background_raw = background_df.reset_index(drop=True)
        self.X_background_t = np.asarray(self.prep.transform(self.X_background_raw), dtype=float)
        self.shap_explainer = self._build_shap_explainer()
        self.lime_explainer = LimeTabularExplainer(
            training_data=self.X_background_t,
            feature_names=self.feature_names,
            class_names=["No Purchase", "Purchased"],
            mode="classification",
            random_state=self.settings.project.random_seed,
        )

    def _load_metadata(self) -> dict[str, Any]:
        meta_path = Path(self.settings.paths.artifacts_dir) / "deployment_metadata.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        return {"optimal_threshold": self.settings.business.default_threshold, "best_model_name": "Champion"}

    def _extract_clean_feature_names(self) -> list[str]:
        raw_names = list(self.prep.named_steps["column_transformer"].get_feature_names_out())
        return [
            name.replace("skewed_num__", "")
            .replace("rate_num__", "")
            .replace("cat__", "")
            for name in raw_names
        ]

    def _build_shap_explainer(self) -> Any:
        if isinstance(self.clf, LogisticRegression):
            return shap.LinearExplainer(self.clf, self.X_background_t)
        return shap.TreeExplainer(self.clf)

    def _normalize_shap_values(self, raw_shap: Any) -> np.ndarray:
        """Return a 2D array (n_samples, n_features) for the positive Converted=1 class."""
        if isinstance(raw_shap, list):
            return np.asarray(raw_shap[1], dtype=float)
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            return arr[:, :, 1]
        return arr

    def _normalize_base_value(self) -> float:
        ev = self.shap_explainer.expected_value
        arr = np.asarray(ev, dtype=float).ravel()
        return float(arr[1]) if arr.size > 1 else float(arr[0])

    def compute_global_shap(
        self, X_sample: pd.DataFrame | None = None
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Compute global mean(|SHAP|) importance and raw SHAP matrix across sessions."""
        sample_df = X_sample if X_sample is not None else self.X_background_raw
        X_t = np.asarray(self.prep.transform(sample_df), dtype=float)
        raw_sv = self.shap_explainer.shap_values(X_t)
        sv_pos = self._normalize_shap_values(raw_sv)

        global_df = (
            pd.DataFrame(
                {
                    "feature": self.feature_names,
                    "mean_abs_shap": np.mean(np.abs(sv_pos), axis=0),
                    "mean_signed_shap": np.mean(sv_pos, axis=0),
                }
            )
            .sort_values(by="mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        return global_df, sv_pos, X_t

    def explain_session(
        self,
        session_row: pd.DataFrame,
        top_k: int = 8,
    ) -> SessionExplanation:
        """Generate both SHAP and LIME local explanations for a single session."""
        single_df = session_row.iloc[[0]].copy()
        prob = float(self.pipeline.predict_proba(single_df)[0, 1])
        threshold = float(self.metadata.get("optimal_threshold", self.settings.business.default_threshold))
        decision = "High Purchase Intent (Trigger Offer)" if prob >= threshold else "Low Intent (No Intervention)"

        x_t = np.asarray(self.prep.transform(single_df), dtype=float)
        sv_single = self._normalize_shap_values(self.shap_explainer.shap_values(x_t))[0]
        base_val = self._normalize_base_value()

        shap_df = pd.DataFrame(
            {
                "feature": self.feature_names,
                "transformed_value": x_t[0],
                "shap_impact": sv_single,
                "abs_impact": np.abs(sv_single),
                "direction": np.where(sv_single >= 0, "Increases Intent (+)", "Decreases Intent (-)"),
            }
        ).sort_values(by="abs_impact", ascending=False).head(top_k).reset_index(drop=True)

        lime_exp = self.lime_explainer.explain_instance(
            data_row=x_t[0],
            predict_fn=self.clf.predict_proba,
            num_features=top_k,
        )
        lime_rows = [
            {
                "rule": rule,
                "lime_weight": float(weight),
                "direction": "Increases Intent (+)" if weight >= 0 else "Decreases Intent (-)",
            }
            for rule, weight in lime_exp.as_list()
        ]
        lime_df = pd.DataFrame(lime_rows)

        top_pos = shap_df[shap_df["shap_impact"] > 0].head(2)["feature"].tolist()
        top_neg = shap_df[shap_df["shap_impact"] < 0].head(2)["feature"].tolist()
        pos_str = ", ".join(top_pos) if top_pos else "none"
        neg_str = ", ".join(top_neg) if top_neg else "none"
        summary_text = (
            f"Predicted conversion probability is {prob:.1%} (threshold: {threshold:.0%}). "
            f"Top upward drivers: {pos_str}. Top downward drags: {neg_str}."
        )

        logger.info("Generated SHAP + LIME explanation | Prob: %.4f | %s", prob, decision)
        return SessionExplanation(
            purchase_probability=prob,
            decision=decision,
            threshold=threshold,
            base_value=base_val,
            shap_contributions=shap_df,
            lime_contributions=lime_df,
            summary_text=summary_text,
        )