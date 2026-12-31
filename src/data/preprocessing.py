"""Preprocessing pipeline with stratified splitting and zero data leakage."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from src.features.feature_engineering import ENGINEERED_FEATURES, StudentFeatureEngineer
from src.utils.config import get_path, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Nominal integer-coded categorical variables in UCI #697
CATEGORICAL_NOMINAL_COLS = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

# Binary indicator variables (already 0/1)
BINARY_COLS = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

# Continuous / ordinal / count base features
BASE_NUMERIC_COLS = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]


def build_preprocessor(
    add_engineered: bool = True,
    scale_numeric: bool = True,
) -> Pipeline:
    """Build a reusable scikit-learn preprocessing Pipeline.

    Flow:
    1. StudentFeatureEngineer (row-level, stateless domain features)
    2. ColumnTransformer:
       - Numeric (+ engineered): Median Imputer -> StandardScaler (optional)
       - Nominal Categorical: Mode Imputer -> OneHotEncoder(handle_unknown='ignore')
       - Binary: Mode Imputer
    """
    numeric_cols = BASE_NUMERIC_COLS + (ENGINEERED_FEATURES if add_engineered else [])

    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=num_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    min_frequency=10,
                ),
            ),
        ]
    )

    binary_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, CATEGORICAL_NOMINAL_COLS),
            ("bin", binary_pipeline, BINARY_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", StudentFeatureEngineer(enabled=add_engineered)),
            ("column_transformer", column_transformer),
        ]
    )


def get_feature_names(preprocessor: Pipeline) -> list[str]:
    """Extract clean output feature names from a fitted preprocessor pipeline."""
    ct: ColumnTransformer = preprocessor.named_steps["column_transformer"]
    return [str(name) for name in ct.get_feature_names_out()]


def stratified_split(
    df: pd.DataFrame,
    target_col: str = "Target",
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform stratified train / validation / test split (e.g. 70% / 15% / 15%)."""
    if val_size + test_size >= 0.5:
        raise ValueError("Sum of val_size and test_size must be < 0.5.")

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_col],
    )

    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        random_state=random_state,
        stratify=train_val_df[target_col],
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def run_preprocessing(
    config_path: str | None = None,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Load cleaned dataset, split, fit preprocessor on train only, and save outputs."""
    config = load_config(config_path)
    target_col = config["dataset"]["target_col"]
    pp_cfg = config["preprocessing"]

    cleaned_csv = get_path(config, "cleaned_csv")
    if not cleaned_csv.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {cleaned_csv}. Run ingestion first."
        )

    df = pd.read_csv(cleaned_csv)
    df.columns = [str(c).strip() for c in df.columns]

    train_df, val_df, test_df = stratified_split(
        df,
        target_col=target_col,
        val_size=float(pp_cfg["val_size"]),
        test_size=float(pp_cfg["test_size"]),
        random_state=int(pp_cfg["random_state"]),
    )

    logger.info(
        "Stratified split sizes: train=%d | val=%d | test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    # Save raw-schema splits (zero leakage reference for monitoring & reproducibility)
    train_csv = get_path(config, "train_csv")
    val_csv = get_path(config, "val_csv")
    test_csv = get_path(config, "test_csv")
    reference_csv = get_path(config, "reference_csv")
    for p in (train_csv, val_csv, test_csv, reference_csv):
        p.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    # Reference dataset for Evidently drift detection (train split in original feature schema)
    train_df.to_csv(reference_csv, index=False)

    # Fit preprocessor and label encoder strictly on training split
    X_train = train_df.drop(columns=[target_col])
    y_train_raw = train_df[target_col].astype(str)

    preprocessor = build_preprocessor(
        add_engineered=bool(pp_cfg.get("add_engineered_features", True)),
        scale_numeric=bool(pp_cfg.get("scale_numeric", True)),
    )
    X_train_processed = preprocessor.fit_transform(X_train)

    label_encoder = LabelEncoder()
    label_encoder.fit(y_train_raw)

    feature_names = get_feature_names(preprocessor)
    classes = [str(c) for c in label_encoder.classes_]

    summary = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "raw_feature_count": int(X_train.shape[1]),
        "transformed_feature_count": int(X_train_processed.shape[1]),
        "engineered_features_enabled": bool(pp_cfg.get("add_engineered_features", True)),
        "classes": classes,
        "train_class_distribution": {
            str(k): int(v) for k, v in train_df[target_col].value_counts().to_dict().items()
        },
        "val_class_distribution": {
            str(k): int(v) for k, v in val_df[target_col].value_counts().to_dict().items()
        },
        "test_class_distribution": {
            str(k): int(v) for k, v in test_df[target_col].value_counts().to_dict().items()
        },
    }

    if save_artifacts:
        best_dir = get_path(config, "best_model_dir")
        best_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = get_path(config, "staging_dir")
        staging_dir.mkdir(parents=True, exist_ok=True)

        # Save to staging so training pipeline controls atomic promotion to best_model
        joblib.dump(preprocessor, staging_dir / "preprocessor.joblib")
        joblib.dump(label_encoder, staging_dir / "label_encoder.joblib")
        (staging_dir / "feature_names.json").write_text(
            json.dumps(feature_names, indent=2), encoding="utf-8"
        )

        eval_dir = get_path(config, "eval_dir")
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "preprocessing_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    logger.info(
        "Preprocessing complete: %d raw features -> %d transformed features | classes=%s",
        X_train.shape[1],
        X_train_processed.shape[1],
        classes,
    )
    return summary


def load_splits(
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load saved stratified train, validation, and test DataFrames."""
    cfg = config or load_config()
    train_df = pd.read_csv(get_path(cfg, "train_csv"))
    val_df = pd.read_csv(get_path(cfg, "val_csv"))
    test_df = pd.read_csv(get_path(cfg, "test_csv"))
    return train_df, val_df, test_df


if __name__ == "__main__":
    run_preprocessing()
