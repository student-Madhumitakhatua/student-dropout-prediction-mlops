"""Streamlit Dashboard for Student Dropout Prediction and Academic Success Monitoring."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

# Ensure project root is importable when running `streamlit run dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.predict import StudentDropoutPredictor
from src.monitoring.drift_detection import (
    load_prediction_logs,
    log_prediction_event,
    run_drift_monitoring,
)
from src.utils.config import get_path, load_config

st.set_page_config(
    page_title="Student Dropout & Academic Success Monitoring",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CONFIG = load_config()
_SECRET_API_URL = None
try:
    _SECRET_API_URL = st.secrets.get("API_URL")
except Exception:
    _SECRET_API_URL = None
API_URL = (
    os.getenv("API_URL")
    or _SECRET_API_URL
    or CONFIG["dashboard"].get("api_url", "http://localhost:8000")
).rstrip("/")
EVAL_DIR = get_path(CONFIG, "eval_dir")
EDA_DIR = get_path(CONFIG, "eda_dir")
MON_DIR = get_path(CONFIG, "monitoring_dir")

COURSE_LABELS = {
    33: "Biofuel Production Tech (33)",
    171: "Animation & Multimedia (171)",
    8014: "Social Service Evening (8014)",
    9003: "Agronomy (9003)",
    9070: "Communication Design (9070)",
    9085: "Veterinary Nursing (9085)",
    9119: "Informatics Engineering (9119)",
    9130: "Equinculture (9130)",
    9147: "Management (9147)",
    9238: "Social Service (9238)",
    9254: "Tourism (9254)",
    9500: "Nursing (9500)",
    9556: "Oral Hygiene (9556)",
    9670: "Advertising & Marketing (9670)",
    9773: "Journalism & Comm (9773)",
    9853: "Basic Education (9853)",
    9991: "Management Evening (9991)",
}


def load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_resource
def get_local_predictor() -> StudentDropoutPredictor | None:
    pred = StudentDropoutPredictor()
    try:
        pred.load()
        return pred
    except FileNotFoundError:
        return None


def check_api_health(api_url: str) -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{api_url}/health", timeout=2.5)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def render_overview(best_meta: dict[str, Any] | None, eda_summary: dict[str, Any] | None) -> None:
    st.title("🎓 Student Dropout Prediction & Academic Success Monitoring")
    st.caption(
        "End-to-end MLOps Capstone System powered by the genuine UCI Machine Learning Repository "
        "Dataset #697 (4,424 student records, 36 features)."
    )

    api_health = check_api_health(API_URL)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Active Model",
        best_meta.get("display_name", "Not trained") if best_meta else "Not trained",
        f"v{best_meta.get('model_version', '-')}" if best_meta else None,
    )
    test_acc = best_meta.get("test_metrics", {}).get("accuracy") if best_meta else None
    col2.metric("Hold-out Test Accuracy", f"{test_acc * 100:.2f}%" if test_acc is not None else "N/A")
    test_f1 = best_meta.get("test_metrics", {}).get("f1_macro") if best_meta else None
    col3.metric("Hold-out Test F1 (Macro)", f"{test_f1:.4f}" if test_f1 is not None else "N/A")
    col4.metric(
        "FastAPI Status",
        "Online" if api_health else "Offline (Local Mode)",
        f"Uptime {api_health['uptime_seconds']}s" if api_health else None,
    )

    st.markdown("---")
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Problem Statement")
        st.write(
            "Higher-education institutions lose students every year due to academic struggles, "
            "financial pressures, and lack of timely support. By predicting whether a student is "
            "likely to **Dropout**, remain **Enrolled**, or **Graduate** early using enrollment, "
            "demographic, financial, and first-year curricular records, academic advisors can "
            "prioritize proactive interventions before attrition occurs."
        )
        st.subheader("End-to-End Architecture")
        st.markdown(
            """
            1. **Data Pipeline (`src/data/`, `src/features/`)** — Automated UCI ingestion, schema validation, cleaning, row-level engineered features, and leakage-free stratified splits.
            2. **Training & MLflow (`src/models/`)** — 5-algorithm comparison (Logistic Regression, Decision Tree, Random Forest, XGBoost, SVM), 5-fold CV, hyperparameter tuning, feature selection, and MLflow registry.
            3. **Automation (`src/pipeline/`, `dvc.yaml`)** — Reproducible DVC DAG + APScheduler weekly retraining with strict promotion gating.
            4. **Serving (`api/main.py`)** — Containerized FastAPI service (`/health`, `/predict`, `/predict/batch`, `/model-info`, `/feedback`) with Pydantic validation.
            5. **Monitoring (`src/monitoring/`)** — Evidently AI drift detection over real logged API predictions + Streamlit monitoring dashboard.
            """
        )

    with right:
        st.subheader("Key Dataset Findings (UCI #697)")
        if eda_summary:
            cc = eda_summary.get("class_percentages", {})
            st.markdown(
                f"""
                - **Total Records**: `{eda_summary['rows']:,}` students (`{eda_summary['columns']}` columns, 0 missing values, 0 duplicates)
                - **Outcome Split**: Graduate `{cc.get('Graduate', 0)}%` | Dropout `{cc.get('Dropout', 0)}%` | Enrolled `{cc.get('Enrolled', 0)}%`
                - **Tuition Risk Signal**: Dropout rate is **`{eda_summary['dropout_rate_when_tuition_unpaid_pct']}%`** when tuition fees are *not* up to date vs **`{eda_summary['dropout_rate_when_tuition_paid_pct']}%`** when up to date.
                - **2nd Sem Approved Units (Mean)**: Dropout `{eda_summary['mean_2nd_sem_approved_by_target']['Dropout']}` | Enrolled `{eda_summary['mean_2nd_sem_approved_by_target']['Enrolled']}` | Graduate `{eda_summary['mean_2nd_sem_approved_by_target']['Graduate']}`
                """
            )
            fig_path = EDA_DIR / "01_target_distribution.png"
            if fig_path.exists():
                st.image(str(fig_path), caption="Class Distribution (Actual UCI Dataset)", use_container_width=True)
        else:
            st.info("Run `python -m src.data.eda` to populate dataset findings and charts.")

    if eda_summary:
        with st.expander("Explore Full EDA Visual Gallery"):
            gallery_cols = st.columns(2)
            for idx, fname in enumerate(eda_summary.get("figures_generated", [])):
                fpath = EDA_DIR / fname
                if fpath.exists():
                    with gallery_cols[idx % 2]:
                        st.image(str(fpath), caption=fname.replace("_", " ").replace(".png", ""), use_container_width=True)


def render_prediction_page() -> None:
    st.title("🔮 Live Student Outcome Prediction")
    api_health = check_api_health(API_URL)
    if api_health:
        st.success(f"Connected to FastAPI service at `{API_URL}` (requests are logged for drift monitoring).")
    else:
        st.warning(
            f"FastAPI service not reachable at `{API_URL}`. Using local model inference directly "
            "(predictions are still logged to `logs/predictions_log.jsonl` for monitoring)."
        )

    with st.form("prediction_form"):
        st.subheader("Core Academic & Financial Inputs")
        c1, c2, c3 = st.columns(3)
        with c1:
            course = st.selectbox(
                "Course",
                options=list(COURSE_LABELS.keys()),
                format_func=lambda x: COURSE_LABELS[x],
                index=list(COURSE_LABELS.keys()).index(9254),
            )
            age = st.number_input("Age at Enrollment", min_value=15, max_value=90, value=19)
            admission_grade = st.number_input("Admission Grade (0–200)", min_value=0.0, max_value=200.0, value=132.5, step=0.5)
            prev_grade = st.number_input("Previous Qualification Grade (0–200)", min_value=0.0, max_value=200.0, value=135.0, step=0.5)

        with c2:
            tuition = st.selectbox("Tuition Fees Up to Date", options=[1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            debtor = st.selectbox("Debtor", options=[0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            scholarship = st.selectbox("Scholarship Holder", options=[1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            gender = st.selectbox("Gender", options=[0, 1], format_func=lambda x: "Female (0)" if x == 0 else "Male (1)")

        with c3:
            s1_enrolled = st.number_input("1st Sem Units Enrolled", min_value=0, max_value=40, value=6)
            s1_approved = st.number_input("1st Sem Units Approved", min_value=0, max_value=40, value=6)
            s1_grade = st.number_input("1st Sem Grade (0–20)", min_value=0.0, max_value=20.0, value=14.0, step=0.1)
            s2_enrolled = st.number_input("2nd Sem Units Enrolled", min_value=0, max_value=40, value=6)
            s2_approved = st.number_input("2nd Sem Units Approved", min_value=0, max_value=40, value=6)
            s2_grade = st.number_input("2nd Sem Grade (0–20)", min_value=0.0, max_value=20.0, value=13.8, step=0.1)

        with st.expander("Additional Demographic, Curricular & Macroeconomic Features"):
            a1, a2, a3 = st.columns(3)
            with a1:
                marital = st.number_input("Marital status (1–6)", 1, 6, 1)
                app_mode = st.number_input("Application mode", 1, 60, 17)
                app_order = st.number_input("Application order (0–9)", 0, 9, 1)
                attendance = st.selectbox("Daytime/evening attendance", [1, 0], format_func=lambda x: "Daytime (1)" if x == 1 else "Evening (0)")
                prev_qual = st.number_input("Previous qualification code", 1, 50, 1)
                nacionality = st.number_input("Nacionality code", 1, 120, 1)
                displaced = st.selectbox("Displaced", [1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            with a2:
                m_qual = st.number_input("Mother's qualification", 1, 50, 19)
                f_qual = st.number_input("Father's qualification", 1, 50, 19)
                m_occ = st.number_input("Mother's occupation", 0, 200, 5)
                f_occ = st.number_input("Father's occupation", 0, 200, 9)
                special_needs = st.selectbox("Educational special needs", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
                international = st.selectbox("International", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            with a3:
                s1_cred = st.number_input("1st Sem Credited", 0, 40, 0)
                s1_eval = st.number_input("1st Sem Evaluations", 0, 60, 6)
                s1_wo = st.number_input("1st Sem Without Evaluations", 0, 30, 0)
                s2_cred = st.number_input("2nd Sem Credited", 0, 40, 0)
                s2_eval = st.number_input("2nd Sem Evaluations", 0, 60, 6)
                s2_wo = st.number_input("2nd Sem Without Evaluations", 0, 30, 0)
                unemp = st.number_input("Unemployment rate (%)", 0.0, 50.0, 10.8, step=0.1)
                infl = st.number_input("Inflation rate (%)", -10.0, 50.0, 1.4, step=0.1)
                gdp = st.number_input("GDP growth", -25.0, 25.0, 1.74, step=0.1)

        submitted = st.form_submit_button("Predict Student Outcome", type="primary", use_container_width=True)

    if submitted:
        payload = {
            "Marital status": int(marital),
            "Application mode": int(app_mode),
            "Application order": int(app_order),
            "Course": int(course),
            "Daytime/evening attendance": int(attendance),
            "Previous qualification": int(prev_qual),
            "Previous qualification (grade)": float(prev_grade),
            "Nacionality": int(nacionality),
            "Mother's qualification": int(m_qual),
            "Father's qualification": int(f_qual),
            "Mother's occupation": int(m_occ),
            "Father's occupation": int(f_occ),
            "Admission grade": float(admission_grade),
            "Displaced": int(displaced),
            "Educational special needs": int(special_needs),
            "Debtor": int(debtor),
            "Tuition fees up to date": int(tuition),
            "Gender": int(gender),
            "Scholarship holder": int(scholarship),
            "Age at enrollment": int(age),
            "International": int(international),
            "Curricular units 1st sem (credited)": int(s1_cred),
            "Curricular units 1st sem (enrolled)": int(s1_enrolled),
            "Curricular units 1st sem (evaluations)": int(s1_eval),
            "Curricular units 1st sem (approved)": int(s1_approved),
            "Curricular units 1st sem (grade)": float(s1_grade),
            "Curricular units 1st sem (without evaluations)": int(s1_wo),
            "Curricular units 2nd sem (credited)": int(s2_cred),
            "Curricular units 2nd sem (enrolled)": int(s2_enrolled),
            "Curricular units 2nd sem (evaluations)": int(s2_eval),
            "Curricular units 2nd sem (approved)": int(s2_approved),
            "Curricular units 2nd sem (grade)": float(s2_grade),
            "Curricular units 2nd sem (without evaluations)": int(s2_wo),
            "Unemployment rate": float(unemp),
            "Inflation rate": float(infl),
            "GDP": float(gdp),
        }

        result = None
        if api_health:
            try:
                r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
                if r.status_code == 200:
                    result = r.json()
                else:
                    st.error(f"API Error {r.status_code}: {r.text}")
            except requests.RequestException as exc:
                st.error(f"Failed to contact API: {exc}")
        else:
            local_pred = get_local_predictor()
            if local_pred is None:
                st.error("No trained model found locally. Run the training pipeline first.")
            else:
                res = local_pred.predict_one(payload)
                pid = log_prediction_event(payload, res)
                result = {"prediction_id": pid, **res}

        if result:
            st.markdown("---")
            pred_cls = result["predicted_class"]
            risk = result["dropout_risk_level"]
            color_map = {"Dropout": "error", "Enrolled": "warning", "Graduate": "success"}
            getattr(st, color_map.get(pred_cls, "info"))(
                f"### Predicted Outcome: **{pred_cls}**  |  Confidence: **{result['confidence']*100:.1f}%**  |  Dropout Risk Tier: **{risk}**"
            )
            r1, r2 = st.columns([1, 1])
            with r1:
                prob_df = pd.DataFrame(
                    list(result["probabilities"].items()), columns=["Class", "Probability"]
                ).set_index("Class")
                st.bar_chart(prob_df)
            with r2:
                st.json(
                    {
                        "prediction_id": result["prediction_id"],
                        "model_name": result["model_name"],
                        "model_version": result["model_version"],
                        "probabilities": result["probabilities"],
                    }
                )


def render_model_performance(best_meta: dict[str, Any] | None) -> None:
    st.title("📊 Model Performance & Algorithm Comparison")
    comp_path = EVAL_DIR / "model_comparison.csv"
    if comp_path.exists():
        st.subheader("Cross-Validation & Validation Set Comparison")
        comp_df = pd.read_csv(comp_path)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        comp_img = EVAL_DIR / "model_comparison.png"
        if comp_img.exists():
            st.image(str(comp_img), use_container_width=True)
    else:
        st.info("No model comparison file found yet. Run `python -m src.models.train`.")

    if best_meta:
        st.markdown("---")
        st.subheader(f"Selected Model Rationale — {best_meta.get('display_name')}")
        st.info(best_meta.get("selection_rationale", ""))

        tm = best_meta.get("test_metrics", {})
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Test Accuracy", f"{tm.get('accuracy', 0)*100:.2f}%")
        m2.metric("Test F1 (Macro)", f"{tm.get('f1_macro', 0):.4f}")
        m3.metric("Test F1 (Weighted)", f"{tm.get('f1_weighted', 0):.4f}")
        m4.metric("Test Precision (Macro)", f"{tm.get('precision_macro', 0):.4f}")
        m5.metric("Test ROC-AUC (OvR)", f"{(tm.get('roc_auc_ovr_macro') or 0):.4f}")

        if tm.get("per_class"):
            st.subheader("Per-Class Test Classification Report")
            pc_df = pd.DataFrame.from_dict(tm["per_class"], orient="index").reset_index()
            pc_df = pc_df.rename(columns={"index": "Class"})
            st.dataframe(pc_df, use_container_width=True, hide_index=True)

        p1, p2 = st.columns(2)
        with p1:
            cm_img = EVAL_DIR / "best_model_confusion_matrix.png"
            if cm_img.exists():
                st.image(str(cm_img), caption="Hold-out Test Confusion Matrix", use_container_width=True)
        with p2:
            roc_img = EVAL_DIR / "best_model_roc_curves.png"
            if roc_img.exists():
                st.image(str(roc_img), caption="Hold-out Test ROC Curves (One-vs-Rest)", use_container_width=True)


def render_feature_importance() -> None:
    st.title("🧠 Feature Importance & Drivers of Attrition")
    imp_csv = EVAL_DIR / "feature_importance.csv"
    imp_png = EVAL_DIR / "feature_importance.png"

    if imp_png.exists():
        st.image(str(imp_png), use_container_width=True)
    if imp_csv.exists():
        st.subheader("Top Features Table")
        st.dataframe(pd.read_csv(imp_csv), use_container_width=True, hide_index=True)
    else:
        st.info("Feature importance report not found yet. Run training first.")

    corr_png = EDA_DIR / "07_correlation_heatmap.png"
    if corr_png.exists():
        st.subheader("Correlation Matrix (Raw + Engineered Features)")
        st.image(str(corr_png), use_container_width=True)


def render_prediction_distribution() -> None:
    st.title("📈 Logged Prediction Distribution")
    logs_df = load_prediction_logs()
    if logs_df.empty:
        st.info(
            "No real prediction requests have been logged yet (`logs/predictions_log.jsonl` is empty). "
            "Send requests via the **Live Prediction** tab or `POST /predict` to populate this view. "
            "Synthetic traffic is intentionally never fabricated here."
        )
        return

    st.success(f"Loaded **{len(logs_df):,}** real logged prediction request(s).")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Predicted Class Counts")
        counts = logs_df["predicted_class"].value_counts()
        st.bar_chart(counts)
    with c2:
        st.subheader("Dropout Risk Tier Distribution")
        risk_counts = logs_df["dropout_risk_level"].value_counts()
        st.bar_chart(risk_counts)

    st.subheader("Confidence Score Distribution")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.hist(logs_df["confidence"].dropna(), bins=15, color="#2b6cb0", edgecolor="white")
    ax.set_xlabel("Prediction Confidence")
    ax.set_ylabel("Count")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Recent Logged Predictions")
    display_cols = [
        c for c in ["timestamp_utc", "prediction_id", "predicted_class", "confidence", "dropout_risk_level", "model_version"]
        if c in logs_df.columns
    ]
    st.dataframe(logs_df[display_cols].tail(50).iloc[::-1], use_container_width=True, hide_index=True)


def render_monitoring_page() -> None:
    st.title("🛰️ Data Drift & Monitoring (Evidently AI)")
    st.caption(
        "Compares reference training distribution (`data/processed/reference_data.csv`) "
        "against real incoming API prediction logs (`logs/predictions_log.jsonl`)."
    )

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Run Drift Check on Live API Logs", type="primary", use_container_width=True):
            with st.spinner("Running Evidently AI drift analysis on logged API predictions..."):
                run_drift_monitoring()
            st.rerun()
    with b2:
        if st.button("Run Offline Validation Drift Check (Test Split)", use_container_width=True):
            test_csv = get_path(CONFIG, "test_csv")
            if test_csv.exists():
                with st.spinner("Running offline validation check against hold-out test.csv..."):
                    run_drift_monitoring(current_csv=test_csv)
                st.rerun()
            else:
                st.error("Hold-out test.csv not found.")

    summary_path = MON_DIR / "evidently_drift_summary.json"
    html_path = MON_DIR / "evidently_drift_report.html"
    summary = load_json_safe(summary_path)

    if summary is None:
        st.info("No monitoring report generated yet. Click one of the buttons above to run Evidently AI.")
        return

    if summary.get("is_live_production_data"):
        st.success(f"Source: **Live API Prediction Logs** (`{summary.get('data_source')}`)")
    else:
        st.warning(
            f"Source: **Offline Validation Check** (`{summary.get('data_source')}`) — "
            "NOT live production traffic."
        )

    if summary.get("status") == "insufficient_data":
        st.info(summary.get("message", "Insufficient logged data for drift analysis."))
        return

    dr = summary.get("drift_results", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reference Samples", f"{summary.get('reference_samples', 0):,}")
    c2.metric("Current Samples", f"{summary.get('current_samples', 0):,}")
    c3.metric("Drifted Features", f"{dr.get('n_drifted_features', 0)} / {dr.get('n_features_analyzed', 0)}")
    c4.metric(
        "Dataset Drift",
        "DETECTED" if dr.get("dataset_drift_detected") else "No Drift",
        f"{dr.get('drift_share', 0)*100:.1f}% share",
    )

    perf = summary.get("live_performance", {})
    if perf.get("status") == "available":
        st.subheader("Live Performance (From Feedback Labels)")
        p1, p2, p3 = st.columns(3)
        p1.metric("Labeled Samples", perf["labeled_samples"])
        p2.metric("Live Accuracy", f"{perf['live_accuracy']*100:.2f}%")
        p3.metric("Live F1 (Macro)", f"{perf['live_f1_macro']:.4f}")
    else:
        st.caption(f"Live Performance Tracking: {perf.get('message', 'Awaiting actual outcome feedback labels.')}")

    shifts = summary.get("feature_distribution_shifts", [])
    if shifts:
        st.subheader("Reference vs Current Feature Shift Summary")
        st.dataframe(pd.DataFrame(shifts), use_container_width=True, hide_index=True)

    if html_path.exists():
        st.subheader("Interactive Evidently AI HTML Report")
        html_content = html_path.read_text(encoding="utf-8")
        components.html(html_content, height=780, scrolling=True)


def render_model_info(best_meta: dict[str, Any] | None) -> None:
    st.title("ℹ️ Model Information & Registry Metadata")
    if not best_meta:
        st.info("No model metadata found. Train the model first.")
        return

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Model Identity")
        st.write(f"**Algorithm**: {best_meta.get('display_name')} (`{best_meta.get('model_name')}`)")
        st.write(f"**Registered Name**: `{best_meta.get('mlflow_registered_name')}`")
        st.write(f"**Version**: `{best_meta.get('model_version')}`")
        st.write(f"**MLflow Run ID**: `{best_meta.get('mlflow_run_id')}`")
        st.write(f"**Trained At (UTC)**: `{best_meta.get('trained_at_utc')}`")
        st.write(f"**Classes**: `{best_meta.get('classes')}`")
        st.write(f"**5-Fold CV F1-Macro**: `{best_meta.get('cv_f1_macro_mean')} ± {best_meta.get('cv_f1_macro_std')}`")
    with c2:
        st.subheader("Best Hyperparameters")
        st.json(best_meta.get("best_params", {}))
        st.subheader("Feature Selection")
        st.json(best_meta.get("feature_selection", {}))


def main() -> None:
    best_meta = load_json_safe(get_path(CONFIG, "model_metadata_path"))
    eda_summary = load_json_safe(EDA_DIR / "eda_summary.json")

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "Project Overview",
            "Live Prediction",
            "Model Performance",
            "Feature Importance",
            "Prediction Distribution",
            "Data Drift Monitoring",
            "Model Information",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(f"API endpoint: `{API_URL}`")
    st.sidebar.caption("Dataset: UCI #697 (Real Data)")

    if page == "Project Overview":
        render_overview(best_meta, eda_summary)
    elif page == "Live Prediction":
        render_prediction_page()
    elif page == "Model Performance":
        render_model_performance(best_meta)
    elif page == "Feature Importance":
        render_feature_importance()
    elif page == "Prediction Distribution":
        render_prediction_distribution()
    elif page == "Data Drift Monitoring":
        render_monitoring_page()
    elif page == "Model Information":
        render_model_info(best_meta)


if __name__ == "__main__":
    main()
