"""Shared pytest fixtures for Student Dropout Prediction MLOps tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture()
def sample_student_payload() -> dict:
    """Valid student payload matching all 36 UCI #697 feature names."""
    return {
        "Marital status": 1,
        "Application mode": 17,
        "Application order": 1,
        "Course": 9254,
        "Daytime/evening attendance": 1,
        "Previous qualification": 1,
        "Previous qualification (grade)": 135.0,
        "Nacionality": 1,
        "Mother's qualification": 19,
        "Father's qualification": 19,
        "Mother's occupation": 5,
        "Father's occupation": 9,
        "Admission grade": 132.5,
        "Displaced": 1,
        "Educational special needs": 0,
        "Debtor": 0,
        "Tuition fees up to date": 1,
        "Gender": 0,
        "Scholarship holder": 1,
        "Age at enrollment": 19,
        "International": 0,
        "Curricular units 1st sem (credited)": 0,
        "Curricular units 1st sem (enrolled)": 6,
        "Curricular units 1st sem (evaluations)": 6,
        "Curricular units 1st sem (approved)": 6,
        "Curricular units 1st sem (grade)": 14.0,
        "Curricular units 1st sem (without evaluations)": 0,
        "Curricular units 2nd sem (credited)": 0,
        "Curricular units 2nd sem (enrolled)": 6,
        "Curricular units 2nd sem (evaluations)": 6,
        "Curricular units 2nd sem (approved)": 6,
        "Curricular units 2nd sem (grade)": 13.8,
        "Curricular units 2nd sem (without evaluations)": 0,
        "Unemployment rate": 10.8,
        "Inflation rate": 1.4,
        "GDP": 1.74,
    }


@pytest.fixture()
def at_risk_student_payload(sample_student_payload: dict) -> dict:
    """High-risk student profile (unpaid tuition, debtor, zero approved units)."""
    payload = dict(sample_student_payload)
    payload.update(
        {
            "Debtor": 1,
            "Tuition fees up to date": 0,
            "Scholarship holder": 0,
            "Age at enrollment": 28,
            "Curricular units 1st sem (approved)": 0,
            "Curricular units 1st sem (grade)": 0.0,
            "Curricular units 2nd sem (approved)": 0,
            "Curricular units 2nd sem (grade)": 0.0,
        }
    )
    return payload
