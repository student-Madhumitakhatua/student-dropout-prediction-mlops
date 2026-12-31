"""Unit tests for StudentDropoutPredictor inference."""

from __future__ import annotations

import pytest

from src.models.predict import StudentDropoutPredictor, classify_dropout_risk


def test_classify_dropout_risk_buckets() -> None:
    assert classify_dropout_risk(0.75) == "High"
    assert classify_dropout_risk(0.60) == "High"
    assert classify_dropout_risk(0.45) == "Medium"
    assert classify_dropout_risk(0.30) == "Medium"
    assert classify_dropout_risk(0.10) == "Low"


def test_predict_one_returns_valid_probabilities(sample_student_payload: dict) -> None:
    predictor = StudentDropoutPredictor().load()
    result = predictor.predict_one(sample_student_payload)

    assert result["predicted_class"] in {"Dropout", "Enrolled", "Graduate"}
    assert set(result["probabilities"].keys()) == {"Dropout", "Enrolled", "Graduate"}
    assert abs(sum(result["probabilities"].values()) - 1.0) < 0.02
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["dropout_risk_level"] in {"Low", "Medium", "High"}


def test_predict_batch_and_risk_differentiation(
    sample_student_payload: dict,
    at_risk_student_payload: dict,
) -> None:
    predictor = StudentDropoutPredictor().load()
    results = predictor.predict_batch([sample_student_payload, at_risk_student_payload])

    assert len(results) == 2
    assert results[1]["probabilities"]["Dropout"] > results[0]["probabilities"]["Dropout"]


def test_predict_missing_column_raises_value_error(sample_student_payload: dict) -> None:
    predictor = StudentDropoutPredictor().load()
    incomplete = dict(sample_student_payload)
    incomplete.pop("Course")
    with pytest.raises(ValueError, match="missing required feature columns"):
        predictor.predict_one(incomplete)
