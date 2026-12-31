# 🎓 Student Dropout Prediction & Academic Success Monitoring System

An end-to-end Machine Learning and MLOps capstone system that predicts whether a higher-education student is likely to **Dropout**, remain **Enrolled**, or **Graduate**, built on the genuine [UCI Machine Learning Repository Dataset #697](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) (*Predict Students' Dropout and Academic Success*).

---

## 📌 Problem Statement

Student attrition imposes severe academic, financial, and institutional costs on universities and students alike. Early identification of students at elevated dropout risk enables academic advisors to intervene proactively—offering tutoring, financial aid counseling, or course-load adjustments—*before* a student withdraws.

This project solves that problem as a complete, production-structured MLOps system combining:
1. Automated data ingestion, validation, cleaning, and domain feature engineering
2. Multi-algorithm model comparison, cross-validation, hyperparameter tuning, and feature selection
3. Experiment tracking and model registration with **MLflow**
4. Reproducible pipelines (**DVC**) and scheduled retraining with promotion gating (**APScheduler**)
5. Real-time REST inference with **FastAPI**, **Pydantic**, and **Docker**
6. Data drift & prediction monitoring with **Evidently AI** and an interactive **Streamlit** dashboard
7. Automated unit and API integration tests with **Pytest**

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["UCI Repository (#697)<br/>4,424 Students × 36 Features"] --> B["Data Ingestion & Validation<br/>src/data/ingestion.py"]
    B --> C["Feature Engineering &<br/>Stratified Split (70/15/15)<br/>src/features/ & src/data/"]
    C --> D["EDA & Visualization<br/>reports/eda/"]
    C --> E["Model Training & Tuning<br/>5 Algorithms + 5-Fold CV<br/>src/models/train.py"]
    E --> F["MLflow Tracking &<br/>Model Registry<br/>mlruns/"]
    E --> G["Gated Promotion<br/>APScheduler + Pipeline<br/>src/pipeline/"]
    G --> H["Production Bundle<br/>models/best_model/"]
    H --> I["FastAPI Service (Docker)<br/>/health /predict /model-info<br/>/predict/batch /feedback"]
    I --> J["Real Request &<br/>Feedback Logs<br/>logs/*.jsonl"]
    J --> K["Evidently AI<br/>Drift & Performance<br/>src/monitoring/"]
    K --> L["Streamlit Dashboard<br/>dashboard/app.py"]
    I --> L
```

---

## 📂 Project Structure

```text
Student_Dropout_Prediction_MLOps/
├── api/
│   ├── main.py                    # FastAPI app (/health, /predict, /predict/batch, /model-info, /feedback)
│   └── schemas.py                 # Pydantic v2 validation schemas (all 36 UCI features)
├── config/
│   └── config.yaml                # Centralized configuration (paths, MLflow, pipeline, monitoring)
├── dashboard/
│   └── app.py                     # Multi-page Streamlit dashboard
├── data/
│   ├── raw/                       # Original UCI dataset CSV & archive
│   ├── processed/                 # Cleaned data & stratified train/val/test/reference splits
│   └── external/                  # Reserved for external reference tables
├── logs/                          # Application, pipeline, API & JSONL prediction/feedback logs
├── mlruns/                        # MLflow SQLite tracking DB & logged model artifacts
├── models/
│   ├── best_model/                # Active promoted production bundle + metadata.json
│   └── staging/                   # Candidate model artifacts awaiting promotion gate
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03_Model_Training.ipynb
│   └── 04_Model_Evaluation.ipynb
├── reports/
│   ├── eda/                       # 8 EDA figures + eda_summary.json
│   ├── evaluation/                # Model comparison, confusion matrices, ROC curves, feature importance
│   └── monitoring/                # Evidently AI HTML drift report & JSON summary
├── src/
│   ├── data/
│   │   ├── ingestion.py           # Download, extract, validate & clean UCI #697
│   │   ├── preprocessing.py       # Leakage-free ColumnTransformer & stratified split
│   │   └── eda.py                 # Automated EDA plots & summary statistics
│   ├── features/
│   │   └── feature_engineering.py # Stateless row-level StudentFeatureEngineer transformer
│   ├── models/
│   │   ├── train.py               # 5-model CV/tuning, feature selection & MLflow registration
│   │   ├── evaluate.py            # Metrics & diagnostic plots
│   │   └── predict.py             # Reusable StudentDropoutPredictor inference class
│   ├── pipeline/
│   │   └── training_pipeline.py   # End-to-end orchestration, promotion gate & APScheduler
│   ├── monitoring/
│   │   └── drift_detection.py     # Prediction logging & Evidently AI 0.7+ drift/performance reports
│   └── utils/
│       ├── config.py              # Config loader & path helpers
│       └── logger.py              # Rotating file + console structured logger
├── tests/
│   ├── conftest.py
│   ├── test_preprocessing.py
│   ├── test_prediction.py
│   └── test_api.py
├── Dockerfile
├── docker-compose.yml
├── dvc.yaml
├── requirements.txt
└── README.md
```

---

## 🛠️ Technology Stack

| Layer | Technologies |
| --- | --- |
| **Data & ML** | Python 3.11+ (tested on 3.13.5), Pandas, NumPy, Scikit-learn, XGBoost, Joblib |
| **Visualization & EDA** | Matplotlib, Seaborn |
| **Experiment Tracking & Versioning** | MLflow (SQLite backend + Model Registry), DVC (`dvc.yaml`) |
| **Pipeline & Scheduling** | Modular Python pipelines, APScheduler (cron & interval modes) |
| **Model Serving** | FastAPI, Uvicorn, Pydantic v2 |
| **Containerization** | Docker, Docker Compose |
| **Monitoring & UI** | Evidently AI (`0.7+`), Streamlit |
| **Testing** | Pytest, FastAPI `TestClient` (HTTPX) |

---

## 📊 Dataset Summary & Key EDA Findings

- **Source**: [UCI Machine Learning Repository #697 — Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
- **Size**: `4,424` student records × `37` columns (`36` features + `Target`)
- **Data Quality**: `0` missing values, `0` duplicate rows (normalized trailing tab in `'Daytime/evening attendance\t'`)
- **Class Distribution** (imbalanced 3-class target):
  - **Graduate**: `2,209` (`49.93%`)
  - **Dropout**: `1,421` (`32.12%`)
  - **Enrolled**: `794` (`17.95%`)
- **Stratified Splits**: `3,096` train (70%) / `664` validation (15%) / `664` hold-out test (15%)
- **Key Insights**:
  - Students whose tuition fees are **not up to date** have an **`86.55%` dropout rate** vs **`24.74%`** when up to date.
  - Mean 2nd-semester approved curricular units: Dropout `1.94`, Enrolled `4.06`, Graduate `6.18`.
  - Mean age at enrollment: Dropout `26.07`, Enrolled `22.37`, Graduate `21.78`.
  - Our engineered feature **`overall_approval_rate`** achieved the single highest linear correlation with the ordinal outcome (`r = +0.6863`), outperforming every raw feature.

---

## 🤖 Model Comparison & Selection Rationale

All 5 algorithms were trained on the exact same leakage-free training split (`3,096` rows, `144` transformed features including 15 domain-engineered features and `OneHotEncoder(min_frequency=10)`), tuned with `RandomizedSearchCV` over Stratified 5-Fold CV optimizing **`f1_macro`**, and logged to MLflow:

| Model | CV F1-Macro (Mean ± Std) | Val Accuracy | Val Precision (Macro) | Val Recall (Macro) | Val F1-Macro | Val F1-Weighted | Val ROC-AUC (OvR Macro) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Selected)* | `0.7209 ± 0.0252` | `0.7590` | **`0.7165`** | **`0.7246`** | **`0.7169`** | **`0.7665`** | `0.8971` |
| Decision Tree | `0.6828 ± 0.0224` | **`0.7681`** | `0.7148` | `0.6964` | `0.7034` | `0.7618` | `0.8528` |
| Logistic Regression | `0.7197 ± 0.0187` | `0.7349` | `0.6992` | `0.7121` | `0.6984` | `0.7469` | `0.8890` |
| Support Vector Machine | **`0.7270 ± 0.0207`** | `0.7425` | `0.6931` | `0.6993` | `0.6933` | `0.7507` | `0.8814` |
| XGBoost | `0.7212 ± 0.0175` | `0.7651` | `0.7034` | `0.6864` | `0.6919` | `0.7565` | **`0.8973`** |

### Why Random Forest Was Selected
1. **Primary metric alignment**: Because the dataset is imbalanced (`Enrolled` is only `17.95%`), optimizing raw accuracy rewards ignoring the minority class. **Random Forest** with `class_weight="balanced"` achieved the **highest validation `F1-Macro` (`0.7169`)**, **highest `F1-Weighted` (`0.7665`)**, and **highest macro recall (`0.7246`)**.
2. **Runner-up margin**: Outperformed Decision Tree by `+0.0135` validation `F1-Macro` (`0.7169` vs `0.7034`) and `+0.0443` ROC-AUC (`0.8971` vs `0.8528`), while matching XGBoost's ROC-AUC (`0.8971` vs `0.8973`).
3. **Feature selection ablation**: Tree-based `SelectFromModel` reduced `144 → 54` features but lowered validation `F1-Macro` (`0.7221 → 0.7169`), so all `144` preprocessed features were retained.
4. **Best Hyperparameters**: `n_estimators=300`, `max_depth=12`, `min_samples_split=5`, `min_samples_leaf=1`, `max_features="sqrt"`, `class_weight="balanced"`.

### Untouched Hold-Out Test Performance (`664` students)
- **Accuracy**: `74.10%`
- **F1-Score (Macro)**: `0.7013` | **F1-Score (Weighted)**: `0.7528`
- **Precision (Macro)**: `0.7073` | **Recall (Macro)**: `0.7123`
- **ROC-AUC (OvR Macro)**: `0.8940` | **ROC-AUC (OvR Weighted)**: `0.9110`

| Class | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | :---: |
| **Dropout** | `0.8232` | `0.6995` | `0.7563` | 213 |
| **Enrolled** | `0.4286` | `0.6303` | `0.5102` | 119 |
| **Graduate** | `0.8701` | `0.8072` | `0.8375` | 332 |

### Top 5 Feature Importances (All Domain-Engineered!)
1. `overall_approval_rate` (`7.53%`)
2. `sem2_eval_efficiency` (`6.74%`)
3. `sem2_approval_rate` (`6.67%`)
4. `total_approved` (`5.09%`)
5. `sem1_eval_efficiency` (`4.87%`)

---

## 🚀 Getting Started (Local Setup)

### 1. Install Dependencies
```bash
cd Student_Dropout_Prediction_MLOps
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Full Data & Training Pipeline
Run step by step:
```bash
python -m src.data.ingestion
python -m src.data.preprocessing
python -m src.data.eda
python -m src.models.train
```
Or run the **automated gated pipeline** in one command:
```bash
python -m src.pipeline.training_pipeline --with-eda
```
Or reproduce via **DVC**:
```bash
dvc repro
```

### 3. Start Scheduled Retraining (APScheduler)
```bash
# Weekly cron schedule (configured in config/config.yaml: Sunday 02:00 UTC)
python -m src.pipeline.training_pipeline --schedule --mode cron

# Or interval schedule (e.g., every 24 hours)
python -m src.pipeline.training_pipeline --schedule --mode interval --interval-hours 24
```
Candidate models are always written to `models/staging/` first. The existing production model in `models/best_model/` is backed up and only replaced if the new candidate clears both minimum quality gates (`accuracy >= 0.70`, `f1_macro >= 0.65`) and improves over the current production model's validation `f1_macro`.

### 4. View MLflow Experiments & Model Registry
```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```
Open: `http://localhost:5000` (registered model: `StudentDropoutClassifier`).

---

## ⚡ Running the FastAPI Service

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **Health Check**: `GET http://localhost:8000/health`
- **Model Info**: `GET http://localhost:8000/model-info`

### Example Prediction Request (`POST /predict`)
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Marital status": 1,
    "Application mode": 17,
    "Application order": 1,
    "Course": 9254,
    "Daytime/evening attendance": 1,
    "Previous qualification": 1,
    "Previous qualification (grade)": 135.0,
    "Nacionality": 1,
    "Mother'\''s qualification": 19,
    "Father'\''s qualification": 19,
    "Mother'\''s occupation": 5,
    "Father'\''s occupation": 9,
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
    "GDP": 1.74
  }'
```

Additional endpoints:
- `POST /predict/batch` — Batch predictions (1–500 student records)
- `POST /feedback` — Log actual student outcome labels (`{"prediction_id": "...", "actual_label": "Graduate"}`) for live performance tracking

---

## 🐳 Docker Deployment

Run **both** the FastAPI service (`:8000`) and Streamlit dashboard (`:8501`) with shared log/monitoring volumes:
```bash
docker compose up --build -d
```
Check status & logs:
```bash
docker compose ps
docker compose logs -f api
```
Stop containers:
```bash
docker compose down
```
Build & run only the API container independently:
```bash
docker build -t student-dropout-api .
docker run -p 8000:8000 student-dropout-api
```

---

## 🛰️ Monitoring with Evidently AI

Every request to `/predict` or `/predict/batch` is appended to `logs/predictions_log.jsonl`. Ground-truth outcomes submitted via `/feedback` are appended to `logs/feedback_log.jsonl`.

```bash
# Monitor live logged API requests (requires >= 10 real logged predictions)
python -m src.monitoring.drift_detection

# Offline validation check against the hold-out test split (explicitly marked as non-production)
python -m src.monitoring.drift_detection --current-csv data/processed/test.csv
```

> **Transparency Note**: This system **never fabricates synthetic production traffic**. Until at least 10 real prediction requests are logged via the API or dashboard, monitoring explicitly reports `status: "insufficient_data"`. Live accuracy/F1 metrics only appear once real outcome labels are recorded via `POST /feedback`.

Outputs saved to `reports/monitoring/`:
- `evidently_drift_report.html` (interactive Evidently AI report)
- `evidently_drift_summary.json` (structured summary consumed by Streamlit)

Offline validation sanity check result (`reference_data.csv` vs `test.csv`): **`0 / 36` drifted features (`0.0%` share)** — confirming stratified split stability.

---

## 📊 Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```
Open: `http://localhost:8501`

Dashboard pages:
1. **Project Overview** — KPIs, API health check, problem statement, architecture, and full EDA gallery
2. **Live Prediction** — Interactive form calling FastAPI `/predict` (with local fallback when API is offline)
3. **Model Performance** — Algorithm comparison table/chart, selection rationale, test metrics, confusion matrix, ROC curves
4. **Feature Importance** — Top-20 drivers chart, table, and correlation heatmap
5. **Prediction Distribution** — Real logged request distribution, risk tier breakdown, confidence histogram
6. **Data Drift Monitoring** — Trigger live or offline Evidently AI checks and view interactive HTML report
7. **Model Information** — Version, MLflow Run ID, best hyperparameters, and feature selection report

---

## 🧪 Running Tests

```bash
pytest -v
```
Tests cover:
- Column header normalization, engineered features, zero-enrollment edge cases, stratified split integrity, and unseen category handling (`tests/test_preprocessing.py`)
- Model loading, probability validity, batch inference, risk bucketing, and missing-column errors (`tests/test_prediction.py`)
- FastAPI `/health`, `/model-info`, `/predict`, `/predict/batch`, `/feedback`, and Pydantic `422` validation (`tests/test_api.py`, using isolated temp log files)

---

## 🌐 Live Deployment

- **Live FastAPI API**: https://student-dropout-prediction-api-aiaw.onrender.com
- **Swagger UI (Interactive Docs)**: https://student-dropout-prediction-api-aiaw.onrender.com/docs
- **Health Check**: https://student-dropout-prediction-api-aiaw.onrender.com/health
- **Model Info**: https://student-dropout-prediction-api-aiaw.onrender.com/model-info
- **Streamlit Dashboard**: Deploy `dashboard/app.py` on [Streamlit Community Cloud](https://share.streamlit.io/deploy) with secret `API_URL = "https://student-dropout-prediction-api-aiaw.onrender.com"`.

---

## ☁️ Public Cloud Deployment Notes

- **FastAPI API**: Deployed on **Render** using `render.yaml` and the lean `Dockerfile.api` (`requirements-api.txt`, port `$PORT`, health check `/health`).
- **Streamlit Dashboard**: Deploy `dashboard/app.py` to **Streamlit Community Cloud** (or as a second service on Render/Railway), setting the environment variable or Streamlit Secret `API_URL=https://student-dropout-prediction-api-aiaw.onrender.com`.

---

## 📜 License & Attribution

- **Source Code**: Licensed under the [MIT License](LICENSE).
- **Dataset**: Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Preprocessing, header whitespace normalization, and domain-specific feature engineering were applied for modeling.

Dataset citation: Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89.
