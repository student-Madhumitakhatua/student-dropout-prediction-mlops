"""Pydantic v2 request and response schemas for the Student Dropout Prediction API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StudentFeatures(BaseModel):
    """Validated input schema matching all 36 features of UCI Dataset #697."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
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
        },
    )

    marital_status: int = Field(..., alias="Marital status", ge=1, le=6)
    application_mode: int = Field(..., alias="Application mode", ge=1, le=60)
    application_order: int = Field(..., alias="Application order", ge=0, le=9)
    course: int = Field(..., alias="Course", ge=1, le=10000)
    daytime_evening_attendance: int = Field(..., alias="Daytime/evening attendance", ge=0, le=1)
    previous_qualification: int = Field(..., alias="Previous qualification", ge=1, le=50)
    previous_qualification_grade: float = Field(..., alias="Previous qualification (grade)", ge=0.0, le=200.0)
    nacionality: int = Field(..., alias="Nacionality", ge=1, le=120)
    mothers_qualification: int = Field(..., alias="Mother's qualification", ge=1, le=50)
    fathers_qualification: int = Field(..., alias="Father's qualification", ge=1, le=50)
    mothers_occupation: int = Field(..., alias="Mother's occupation", ge=0, le=200)
    fathers_occupation: int = Field(..., alias="Father's occupation", ge=0, le=200)
    admission_grade: float = Field(..., alias="Admission grade", ge=0.0, le=200.0)
    displaced: int = Field(..., alias="Displaced", ge=0, le=1)
    educational_special_needs: int = Field(..., alias="Educational special needs", ge=0, le=1)
    debtor: int = Field(..., alias="Debtor", ge=0, le=1)
    tuition_fees_up_to_date: int = Field(..., alias="Tuition fees up to date", ge=0, le=1)
    gender: int = Field(..., alias="Gender", ge=0, le=1)
    scholarship_holder: int = Field(..., alias="Scholarship holder", ge=0, le=1)
    age_at_enrollment: int = Field(..., alias="Age at enrollment", ge=15, le=90)
    international: int = Field(..., alias="International", ge=0, le=1)
    sem1_credited: int = Field(..., alias="Curricular units 1st sem (credited)", ge=0, le=40)
    sem1_enrolled: int = Field(..., alias="Curricular units 1st sem (enrolled)", ge=0, le=40)
    sem1_evaluations: int = Field(..., alias="Curricular units 1st sem (evaluations)", ge=0, le=60)
    sem1_approved: int = Field(..., alias="Curricular units 1st sem (approved)", ge=0, le=40)
    sem1_grade: float = Field(..., alias="Curricular units 1st sem (grade)", ge=0.0, le=20.0)
    sem1_without_eval: int = Field(..., alias="Curricular units 1st sem (without evaluations)", ge=0, le=30)
    sem2_credited: int = Field(..., alias="Curricular units 2nd sem (credited)", ge=0, le=40)
    sem2_enrolled: int = Field(..., alias="Curricular units 2nd sem (enrolled)", ge=0, le=40)
    sem2_evaluations: int = Field(..., alias="Curricular units 2nd sem (evaluations)", ge=0, le=60)
    sem2_approved: int = Field(..., alias="Curricular units 2nd sem (approved)", ge=0, le=40)
    sem2_grade: float = Field(..., alias="Curricular units 2nd sem (grade)", ge=0.0, le=20.0)
    sem2_without_eval: int = Field(..., alias="Curricular units 2nd sem (without evaluations)", ge=0, le=30)
    unemployment_rate: float = Field(..., alias="Unemployment rate", ge=0.0, le=50.0)
    inflation_rate: float = Field(..., alias="Inflation rate", ge=-10.0, le=50.0)
    gdp: float = Field(..., alias="GDP", ge=-25.0, le=25.0)

    def to_feature_dict(self) -> dict[str, Any]:
        """Serialize with exact official UCI column names as keys."""
        return self.model_dump(by_alias=True)


class PredictionResponse(BaseModel):
    prediction_id: str
    predicted_class: Literal["Dropout", "Enrolled", "Graduate"]
    probabilities: dict[str, float]
    confidence: float = Field(..., ge=0.0, le=1.0)
    dropout_risk_level: Literal["Low", "Medium", "High"]
    model_name: str
    model_version: str


class BatchPredictionRequest(BaseModel):
    students: list[StudentFeatures] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


class FeedbackRequest(BaseModel):
    prediction_id: str = Field(..., min_length=8)
    actual_label: Literal["Dropout", "Enrolled", "Graduate"]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
    uptime_seconds: float
    version: str
