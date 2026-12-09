"""OOP multi-model trainer, imbalance strategy benchmark, and MLflow logger."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config.settings import AppSettings, get_settings
from src.data.loader import load_sessions_data
from src.models.threshold import ThresholdEvaluation, optimize_business_threshold
from src.preprocessing.pipeline import build_feature_and_preprocessing_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TrainingSummary:
    """Artifacts and evaluation outputs returned after full training run."""

    comparison_df: pd.DataFrame
    imbalance_benchmark_df: pd.DataFrame
    ablation_df: pd.DataFrame
    best_model_name: str
    best_pipeline: Pipeline
    threshold_eval: ThresholdEvaluation
    curves_data: dict[str, dict[str, list[float]]]
    X_test: pd.DataFrame
    y_test: pd.Series


class PurchaseIntentTrainer:
    """Unified OOP trainer benchmarking 6 algorithms with leak-free CV and MLflow."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def build_model_registry(self, pos_weight: float) -> dict[str, BaseEstimator]:
        """Return the six PRD-mandated classifiers configured with fixed random seeds."""
        seed = self.settings.project.random_seed
        return {
            "Logistic Regression": LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=seed,
            ),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=25,
                class_weight="balanced",
                random_state=seed,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=220,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=pos_weight,
                eval_metric="aucpr",
                random_state=seed,
                n_jobs=-1,
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=220,
                max_depth=6,
                learning_rate=0.06,
                num_leaves=31,
                class_weight="balanced",
                random_state=seed,
                verbose=-1,
                n_jobs=-1,
            ),
            "CatBoost": CatBoostClassifier(
                iterations=300,
                depth=6,
                learning_rate=0.06,
                auto_class_weights="Balanced",
                random_seed=seed,
                verbose=0,
            ),
        }

    def benchmark_imbalance_strategies(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> pd.DataFrame:
        """Compare 3 imbalance strategies inside CV folds."""
        seed = self.settings.project.random_seed
        cv = StratifiedKFold(
            n_splits=self.settings.data.cv_folds,
            shuffle=True,
            random_state=seed,
        )

        strategies: dict[str, Any] = {
            "Threshold Tuning Only (Unweighted)": ImbPipeline(
                steps=[
                    *build_feature_and_preprocessing_pipeline(self.settings).steps,
                    (
                        "clf",
                        LGBMClassifier(
                            n_estimators=150,
                            learning_rate=0.06,
                            random_state=seed,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
            "Class Weight Balanced": ImbPipeline(
                steps=[
                    *build_feature_and_preprocessing_pipeline(self.settings).steps,
                    (
                        "clf",
                        LGBMClassifier(
                            n_estimators=150,
                            learning_rate=0.06,
                            class_weight="balanced",
                            random_state=seed,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
            "In-Fold SMOTE Oversampling": ImbPipeline(
                steps=[
                    *build_feature_and_preprocessing_pipeline(self.settings).steps,
                    ("smote", SMOTE(random_state=seed)),
                    (
                        "clf",
                        LGBMClassifier(
                            n_estimators=150,
                            learning_rate=0.06,
                            random_state=seed,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
        }

        records: list[dict[str, Any]] = []
        for name, pipe in strategies.items():
            scores = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv,
                scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"},
                n_jobs=-1,
            )
            records.append(
                {
                    "strategy": name,
                    "cv_pr_auc_mean": float(np.mean(scores["test_pr_auc"])),
                    "cv_pr_auc_std": float(np.std(scores["test_pr_auc"])),
                    "cv_roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
                    "cv_f1_mean": float(np.mean(scores["test_f1"])),
                }
            )

        return (
            pd.DataFrame(records)
            .sort_values(by="cv_pr_auc_mean", ascending=False)
            .reset_index(drop=True)
        )

    def run_page_values_ablation(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        estimator: BaseEstimator,
    ) -> pd.DataFrame:
        """Compare model performance with vs. without PageValues for deployment-leakage analysis."""
        rows: list[dict[str, Any]] = []
        for label, include_pv in [
            ("Full Session (With PageValues)", True),
            ("Early Session (Without PageValues)", False),
        ]:
            pipe = Pipeline(
                steps=[
                    (
                        "prep",
                        build_feature_and_preprocessing_pipeline(
                            self.settings, include_page_values=include_pv
                        ),
                    ),
                    ("clf", clone(estimator)),
                ]
            )
            pipe.fit(X_train, y_train)
            proba = pipe.predict_proba(X_test)[:, 1]
            rows.append(
                {
                    "scenario": label,
                    "include_page_values": include_pv,
                    "test_pr_auc": float(average_precision_score(y_test, proba)),
                    "test_roc_auc": float(roc_auc_score(y_test, proba)),
                }
            )
        return pd.DataFrame(rows)

    def train_and_evaluate(self, df: pd.DataFrame | None = None) -> TrainingSummary:
        """Execute stratified CV, 6-model comparison, threshold tuning, MLflow logging, and artifact export."""
        session_df = df if df is not None else load_sessions_data(settings=self.settings)
        target_col = self.settings.data.target_column
        seed = self.settings.project.random_seed

        X = session_df.drop(columns=[target_col])
        y = session_df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.settings.data.test_size,
            random_state=seed,
            stratify=y,
        )

        pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        models = self.build_model_registry(pos_weight=pos_weight)
        cv = StratifiedKFold(n_splits=self.settings.data.cv_folds, shuffle=True, random_state=seed)

        mlflow.set_tracking_uri(self.settings.paths.mlflow_tracking_uri)
        mlflow.set_experiment(self.settings.paths.mlflow_experiment_name)

        imbalance_df = self.benchmark_imbalance_strategies(X_train, y_train)
        logger.info("Completed 3-strategy imbalance benchmark.")

        results: list[dict[str, Any]] = []
        fitted_pipelines: dict[str, Pipeline] = {}
        test_probas: dict[str, np.ndarray] = {}
        curves_data: dict[str, dict[str, list[float]]] = {}

        for model_name, estimator in models.items():
            logger.info("Training & cross-validating: %s", model_name)
            pipeline = Pipeline(
                steps=[
                    ("prep", build_feature_and_preprocessing_pipeline(self.settings)),
                    ("clf", estimator),
                ]
            )

            cv_scores = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring={
                    "pr_auc": "average_precision",
                    "roc_auc": "roc_auc",
                    "recall": "recall",
                    "precision": "precision",
                    "f1": "f1",
                    "accuracy": "accuracy",
                },
                n_jobs=-1,
            )

            pipeline.fit(X_train, y_train)
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            thresh_eval = optimize_business_threshold(
                y_true=y_test.to_numpy(),
                y_proba=y_proba,
                conversion_value=self.settings.business.conversion_value,
                intervention_cost=self.settings.business.intervention_cost,
            )

            prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
            fpr_curve, tpr_curve, _ = roc_curve(y_test, y_proba)
            curves_data[model_name] = {
                "pr_precision": prec_curve[:: max(1, len(prec_curve) // 120)].tolist(),
                "pr_recall": rec_curve[:: max(1, len(rec_curve) // 120)].tolist(),
                "roc_fpr": fpr_curve[:: max(1, len(fpr_curve) // 120)].tolist(),
                "roc_tpr": tpr_curve[:: max(1, len(tpr_curve) // 120)].tolist(),
            }

            row = {
                "model": model_name,
                "cv_pr_auc": float(np.mean(cv_scores["test_pr_auc"])),
                "cv_pr_auc_std": float(np.std(cv_scores["test_pr_auc"])),
                "cv_roc_auc": float(np.mean(cv_scores["test_roc_auc"])),
                "test_pr_auc": thresh_eval.metrics_at_optimal["pr_auc"],
                "test_roc_auc": thresh_eval.metrics_at_optimal["roc_auc"],
                "optimal_threshold": thresh_eval.optimal_threshold,
                "test_recall": thresh_eval.metrics_at_optimal["recall"],
                "test_precision": thresh_eval.metrics_at_optimal["precision"],
                "test_f1": thresh_eval.metrics_at_optimal["f1"],
                "test_accuracy": thresh_eval.metrics_at_optimal["accuracy"],
                "expected_net_profit": thresh_eval.net_profit,
                "profit_gain_vs_05": thresh_eval.net_profit - thresh_eval.baseline_profit_at_05,
            }
            results.append(row)
            fitted_pipelines[model_name] = pipeline
            test_probas[model_name] = y_proba

            with mlflow.start_run(run_name=model_name):
                mlflow.log_param("model_name", model_name)
                mlflow.log_param("random_seed", seed)
                mlflow.log_param("cv_folds", self.settings.data.cv_folds)
                mlflow.log_param("optimal_threshold", thresh_eval.optimal_threshold)
                mlflow.log_metrics(
                    {
                        "cv_pr_auc": row["cv_pr_auc"],
                        "test_pr_auc": row["test_pr_auc"],
                        "test_roc_auc": row["test_roc_auc"],
                        "test_recall": row["test_recall"],
                        "test_precision": row["test_precision"],
                        "test_f1": row["test_f1"],
                        "test_accuracy": row["test_accuracy"],
                        "expected_net_profit": row["expected_net_profit"],
                    }
                )
                signature = infer_signature(X_train.head(5), pipeline.predict_proba(X_train.head(5)))
                mlflow.sklearn.log_model(
                    sk_model=pipeline,
                    artifact_path="model",
                    signature=signature,
                    serialization_format="cloudpickle",
                    skops_trusted_types=[
                        "numpy.dtype",
                        "src.features.engineering.BehaviouralFeatureEngineer",
                    ],
                )

        comparison_df = (
            pd.DataFrame(results).sort_values(by="test_pr_auc", ascending=False).reset_index(drop=True)
        )
        best_model_name = str(comparison_df.loc[0, "model"])
        best_pipeline = fitted_pipelines[best_model_name]

        best_threshold_eval = optimize_business_threshold(
            y_true=y_test.to_numpy(),
            y_proba=test_probas[best_model_name],
            conversion_value=self.settings.business.conversion_value,
            intervention_cost=self.settings.business.intervention_cost,
        )

        ablation_df = self.run_page_values_ablation(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            estimator=models[best_model_name],
        )

        self._persist_artifacts(
            best_model_name=best_model_name,
            best_pipeline=best_pipeline,
            threshold_eval=best_threshold_eval,
            comparison_df=comparison_df,
            imbalance_df=imbalance_df,
            ablation_df=ablation_df,
            curves_data=curves_data,
        )

        logger.info(
            "Champion Model: %s | Test PR-AUC: %.4f | Recall: %.4f | Optimal Threshold: %.2f",
            best_model_name,
            best_threshold_eval.metrics_at_optimal["pr_auc"],
            best_threshold_eval.metrics_at_optimal["recall"],
            best_threshold_eval.optimal_threshold,
        )

        return TrainingSummary(
            comparison_df=comparison_df,
            imbalance_benchmark_df=imbalance_df,
            ablation_df=ablation_df,
            best_model_name=best_model_name,
            best_pipeline=best_pipeline,
            threshold_eval=best_threshold_eval,
            curves_data=curves_data,
            X_test=X_test,
            y_test=y_test,
        )

    def _persist_artifacts(
        self,
        best_model_name: str,
        best_pipeline: Pipeline,
        threshold_eval: ThresholdEvaluation,
        comparison_df: pd.DataFrame,
        imbalance_df: pd.DataFrame,
        ablation_df: pd.DataFrame,
        curves_data: dict[str, dict[str, list[float]]],
    ) -> None:
        """Save versioned joblib artifacts and JSON/CSV reports for serving and dashboard."""
        artifacts_dir = self.settings.paths.artifacts_dir
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(best_pipeline.named_steps["prep"], self.settings.paths.preprocessor_file)
        joblib.dump(best_pipeline.named_steps["clf"], self.settings.paths.model_file)
        joblib.dump(best_pipeline, self.settings.paths.pipeline_file)

        comparison_df.to_csv(artifacts_dir / "model_comparison.csv", index=False)
        imbalance_df.to_csv(artifacts_dir / "imbalance_benchmark.csv", index=False)
        ablation_df.to_csv(artifacts_dir / "page_values_ablation.csv", index=False)
        threshold_eval.curve_df.to_csv(artifacts_dir / "threshold_curve.csv", index=False)

        metadata = {
            "project_version": self.settings.project.version,
            "best_model_name": best_model_name,
            "optimal_threshold": threshold_eval.optimal_threshold,
            "net_profit": threshold_eval.net_profit,
            "baseline_profit_at_05": threshold_eval.baseline_profit_at_05,
            "metrics_at_optimal": threshold_eval.metrics_at_optimal,
            "confusion_matrix": threshold_eval.confusion_matrix_values,
            "conversion_value": self.settings.business.conversion_value,
            "intervention_cost": self.settings.business.intervention_cost,
            "curves_data": curves_data,
        }
        with (artifacts_dir / "deployment_metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)

        logger.info("Saved champion model, preprocessor, full pipeline, and metadata to %s", artifacts_dir)


if __name__ == "__main__":
    PurchaseIntentTrainer().train_and_evaluate()