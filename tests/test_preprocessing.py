"""Unit tests for data cleaning, feature engineering, and preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.ingestion import normalize_column_names
from src.data.preprocessing import build_preprocessor, stratified_split
from src.features.feature_engineering import ENGINEERED_FEATURES, add_engineered_features
from src.utils.config import get_path, load_config


def test_normalize_column_names_strips_trailing_tab() -> None:
    df = pd.DataFrame({"Daytime/evening attendance\t": [1], "Target": ["Graduate"]})
    cleaned = normalize_column_names(df)
    assert "Daytime/evening attendance" in cleaned.columns
    assert "Daytime/evening attendance\t" not in cleaned.columns


def test_add_engineered_features_creates_expected_columns(sample_student_payload: dict) -> None:
    df = pd.DataFrame([sample_student_payload])
    eng = add_engineered_features(df)
    for col in ENGINEERED_FEATURES:
        assert col in eng.columns, f"Missing engineered column: {col}"
    assert eng["overall_approval_rate"].iloc[0] == 1.0
    assert eng["financial_risk_score"].iloc[0] == 0.0


def test_add_engineered_features_handles_zero_enrolled_safely(sample_student_payload: dict) -> None:
    payload = dict(sample_student_payload)
    payload["Curricular units 1st sem (enrolled)"] = 0
    payload["Curricular units 1st sem (approved)"] = 0
    payload["Curricular units 1st sem (evaluations)"] = 0
    payload["Curricular units 1st sem (grade)"] = 0.0
    payload["Curricular units 2nd sem (enrolled)"] = 0
    payload["Curricular units 2nd sem (approved)"] = 0
    payload["Curricular units 2nd sem (evaluations)"] = 0
    payload["Curricular units 2nd sem (grade)"] = 0.0

    eng = add_engineered_features(pd.DataFrame([payload]))
    assert not eng[ENGINEERED_FEATURES].isna().any().any()
    assert not np.isinf(eng[ENGINEERED_FEATURES].to_numpy()).any()


def test_stratified_split_preserves_counts_and_proportions() -> None:
    cfg = load_config()
    df = pd.read_csv(get_path(cfg, "cleaned_csv"))
    train_df, val_df, test_df = stratified_split(df, val_size=0.15, test_size=0.15, random_state=42)

    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    orig_ratio = (df["Target"] == "Dropout").mean()
    for split in (train_df, val_df, test_df):
        assert abs((split["Target"] == "Dropout").mean() - orig_ratio) < 0.01


def test_preprocessor_handles_unseen_categories_and_no_nans(sample_student_payload: dict) -> None:
    cfg = load_config()
    train_df = pd.read_csv(get_path(cfg, "train_csv"))
    X_train = train_df.drop(columns=["Target"])

    prep = build_preprocessor(add_engineered=True, scale_numeric=True)
    X_tr = prep.fit_transform(X_train)
    assert np.isfinite(X_tr).all()

    unseen = dict(sample_student_payload)
    unseen["Course"] = 999999  # Unseen category code at inference
    unseen["Nacionality"] = 999
    X_unseen = prep.transform(pd.DataFrame([unseen]))
    assert X_unseen.shape[1] == X_tr.shape[1]
    assert np.isfinite(X_unseen).all()
