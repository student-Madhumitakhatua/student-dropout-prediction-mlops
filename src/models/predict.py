"""Reusable inference module for single and batch student outcome predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.ingestion import FEATURE_COLUMNS
from src.utils.config import get_path, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def classify_dropout_risk(dropout_probability: float) -> str:
    """Bucket dropout probability into actionable intervention tiers."""
    if dropout_probability >= 0.60:
        return "High"
    if dropout_probability >= 0.30:
        return "Medium"
    return "Low"


class StudentDropoutPredictor:
    """Loads persisted production artifacts and serves validated predictions."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.config = load_config()
        self.model_dir = Path(model_dir) if model_dir else get_path(self.config, "best_model_dir")
        self.preprocessor: Any = None
        self.feature_selector: Any = None
        self.model: Any = None
        self.label_encoder: Any = None
        self.metadata: dict[str, Any] = {}
        self.classes: list[str] = []
        self._loaded = False

    def load(self) -> "StudentDropoutPredictor":
        """Load preprocessor, optional feature selector, model, label encoder, and metadata."""
        preprocessor_path = self.model_dir / "preprocessor.joblib"
        model_path = self.model_dir / "model.joblib"
        encoder_path = self.model_dir / "label_encoder.joblib"
        selector_path = self.model_dir / "feature_selector.joblib"
        metadata_path = self.model_dir / "metadata.json"

        for required in (preprocessor_path, model_path, encoder_path):
            if not required.exists():
                raise FileNotFoundError(
                    f"Required model artifact missing: {required}. Train the model first."
                )

        self.preprocessor = joblib.load(preprocessor_path)
        self.model = joblib.load(model_path)
        self.label_encoder = joblib.load(encoder_path)
        self.feature_selector = joblib.load(selector_path) if selector_path.exists() else None
        self.classes = [str(c) for c in self.label_encoder.classes_]

        if metadata_path.exists():
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        else:
            self.metadata = {
                "model_name": type(self.model).__name__,
                "classes": self.classes,
            }

        self._loaded = True
        logger.info(
            "Loaded production model '%s' (version=%s) from %s",
            self.metadata.get("display_name", self.metadata.get("model_name")),
            self.metadata.get("model_version", "unknown"),
            self.model_dir,
        )
        return self

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def _prepare_dataframe(self, records: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
        if isinstance(records, pd.DataFrame):
            df = records.copy()
        else:
            df = pd.DataFrame(records)
        df.columns = [str(c).strip() for c in df.columns]

        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Input is missing required feature columns: {missing}")

        return df[FEATURE_COLUMNS].copy()

    def predict_batch(self, records: list[dict[str, Any]] | pd.DataFrame) -> list[dict[str, Any]]:
        """Predict class labels and probabilities for one or more student records."""
        if not self._loaded:
            self.load()

        df = self._prepare_dataframe(records)
        X_proc = self.preprocessor.transform(df)
        if self.feature_selector is not None:
            X_proc = self.feature_selector.transform(X_proc)

        pred_indices = self.model.predict(X_proc)
        pred_labels = self.label_encoder.inverse_transform(pred_indices)

        if hasattr(self.model, "predict_proba"):
            proba_matrix = self.model.predict_proba(X_proc)
        else:
            proba_matrix = np.eye(len(self.classes))[pred_indices]

        results: list[dict[str, Any]] = []
        for idx, label in enumerate(pred_labels):
            probs = {
                cls: round(float(proba_matrix[idx, j]), 4)
                for j, cls in enumerate(self.classes)
            }
            dropout_prob = probs.get("Dropout", 0.0)
            results.append(
                {
                    "predicted_class": str(label),
                    "probabilities": probs,
                    "confidence": round(float(max(probs.values())), 4),
                    "dropout_risk_level": classify_dropout_risk(dropout_prob),
                    "model_name": str(self.metadata.get("display_name", self.metadata.get("model_name"))),
                    "model_version": str(self.metadata.get("model_version", "unknown")),
                }
            )
        return results

    def predict_one(self, record: dict[str, Any]) -> dict[str, Any]:
        """Predict outcome for a single student record."""
        return self.predict_batch([record])[0]

    def get_model_info(self) -> dict[str, Any]:
        """Return safe serializable metadata about the currently loaded model."""
        if not self._loaded:
            self.load()
        return {
            "model_name": self.metadata.get("model_name"),
            "display_name": self.metadata.get("display_name"),
            "model_version": self.metadata.get("model_version"),
            "mlflow_registered_name": self.metadata.get("mlflow_registered_name"),
            "mlflow_run_id": self.metadata.get("mlflow_run_id"),
            "trained_at_utc": self.metadata.get("trained_at_utc"),
            "classes": self.classes,
            "primary_metric": self.metadata.get("primary_metric"),
            "cv_folds": self.metadata.get("cv_folds"),
            "cv_f1_macro_mean": self.metadata.get("cv_f1_macro_mean"),
            "cv_f1_macro_std": self.metadata.get("cv_f1_macro_std"),
            "best_params": self.metadata.get("best_params"),
            "feature_selection": self.metadata.get("feature_selection"),
            "validation_metrics": self.metadata.get("validation_metrics"),
            "test_metrics": self.metadata.get("test_metrics"),
            "selection_rationale": self.metadata.get("selection_rationale"),
            "top_features": self.metadata.get("top_features", [])[:15],
        }
