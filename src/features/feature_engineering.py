"""Domain-specific, leakage-free feature engineering transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_FEATURES = [
    "sem1_approval_rate",
    "sem2_approval_rate",
    "total_approved",
    "total_enrolled",
    "total_evaluations",
    "overall_approval_rate",
    "grade_mean",
    "grade_trend",
    "approval_trend",
    "sem1_eval_efficiency",
    "sem2_eval_efficiency",
    "total_without_eval",
    "financial_risk_score",
    "unfunded_debtor_flag",
    "admission_vs_prev_grade_diff",
]


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denom = denominator.replace(0, np.nan)
    return (numerator / denom).fillna(0.0)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-level academic, engagement, and financial risk features.

    Because every calculation uses only information from the same student record,
    there is zero cross-row or target leakage.
    """
    out = df.copy()
    # Normalize any accidental trailing whitespace in column names
    out.columns = [str(c).strip() for c in out.columns]

    s1_enr = out["Curricular units 1st sem (enrolled)"].astype(float)
    s1_app = out["Curricular units 1st sem (approved)"].astype(float)
    s1_ev = out["Curricular units 1st sem (evaluations)"].astype(float)
    s1_gr = out["Curricular units 1st sem (grade)"].astype(float)
    s1_wo = out["Curricular units 1st sem (without evaluations)"].astype(float)

    s2_enr = out["Curricular units 2nd sem (enrolled)"].astype(float)
    s2_app = out["Curricular units 2nd sem (approved)"].astype(float)
    s2_ev = out["Curricular units 2nd sem (evaluations)"].astype(float)
    s2_gr = out["Curricular units 2nd sem (grade)"].astype(float)
    s2_wo = out["Curricular units 2nd sem (without evaluations)"].astype(float)

    sem1_rate = _safe_divide(s1_app, s1_enr)
    sem2_rate = _safe_divide(s2_app, s2_enr)
    total_approved = s1_app + s2_app
    total_enrolled = s1_enr + s2_enr
    total_eval = s1_ev + s2_ev

    # Average grade across active semesters (avoid dragging mean down if a semester has 0 enrolled)
    active_count = ((s1_enr > 0).astype(float) + (s2_enr > 0).astype(float)).replace(0, np.nan)
    grade_sum = (s1_gr * (s1_enr > 0).astype(float)) + (s2_gr * (s2_enr > 0).astype(float))
    grade_mean = (grade_sum / active_count).fillna(0.0)

    out["sem1_approval_rate"] = sem1_rate
    out["sem2_approval_rate"] = sem2_rate
    out["total_approved"] = total_approved
    out["total_enrolled"] = total_enrolled
    out["total_evaluations"] = total_eval
    out["overall_approval_rate"] = _safe_divide(total_approved, total_enrolled)
    out["grade_mean"] = grade_mean
    out["grade_trend"] = s2_gr - s1_gr
    out["approval_trend"] = sem2_rate - sem1_rate
    out["sem1_eval_efficiency"] = _safe_divide(s1_app, s1_ev)
    out["sem2_eval_efficiency"] = _safe_divide(s2_app, s2_ev)
    out["total_without_eval"] = s1_wo + s2_wo
    out["financial_risk_score"] = (
        out["Debtor"].astype(float) + (1.0 - out["Tuition fees up to date"].astype(float))
    )
    out["unfunded_debtor_flag"] = (
        (out["Debtor"].astype(int) == 1) & (out["Scholarship holder"].astype(int) == 0)
    ).astype(float)
    out["admission_vs_prev_grade_diff"] = (
        out["Admission grade"].astype(float) - out["Previous qualification (grade)"].astype(float)
    )
    return out


class StudentFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer wrapper for student feature engineering."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "StudentFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("StudentFeatureEngineer expects a pandas DataFrame.")
        if not self.enabled:
            df = X.copy()
            df.columns = [str(c).strip() for c in df.columns]
            return df
        return add_engineered_features(X)
