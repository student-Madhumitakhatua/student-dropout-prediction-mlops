"""FastAPI serving layer for Student Dropout Prediction and Academic Success Monitoring."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    FeedbackRequest,
    HealthResponse,
    PredictionResponse,
    StudentFeatures,
)
from src.models.predict import StudentDropoutPredictor
from src.monitoring.drift_detection import log_feedback_event, log_prediction_event
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="logs/api.log")

config = load_config()
START_TIME = time.time()
predictor = StudentDropoutPredictor()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the production model bundle once when the API starts."""
    try:
        predictor.load()
        logger.info("FastAPI startup complete: production model loaded and ready.")
    except FileNotFoundError as exc:
        logger.warning("Starting API without a loaded model: %s", exc)
    yield
    logger.info("FastAPI shutdown complete.")


app = FastAPI(
    title=config["api"]["title"],
    description=(
        "Production REST API predicting whether a student is likely to **Dropout**, "
        "remain **Enrolled**, or **Graduate** using the UCI Machine Learning Repository "
        "dataset #697. Every prediction request is logged for Evidently AI drift monitoring."
    ),
    version=config["project"]["version"],
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config["api"].get("cors_origins", ["*"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_model_loaded() -> None:
    if not predictor.is_loaded:
        try:
            predictor.load()
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Trained model artifacts are not available. Run training pipeline first.",
            ) from exc


@app.get("/", tags=["General"])
def root() -> dict[str, Any]:
    """Basic service metadata and useful links."""
    return {
        "service": config["project"]["name"],
        "version": config["project"]["version"],
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model-info",
        "predict": "/predict",
    }


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
def health_check() -> HealthResponse:
    """Liveness and model-readiness probe."""
    model_name = None
    model_version = None
    if predictor.is_loaded:
        model_name = str(predictor.metadata.get("display_name", predictor.metadata.get("model_name")))
        model_version = str(predictor.metadata.get("model_version", "unknown"))

    return HealthResponse(
        status="healthy" if predictor.is_loaded else "degraded",
        model_loaded=predictor.is_loaded,
        model_name=model_name,
        model_version=model_version,
        uptime_seconds=round(time.time() - START_TIME, 2),
        version=config["project"]["version"],
    )


@app.get("/model-info", tags=["Model"])
def model_info() -> dict[str, Any]:
    """Return active production model metadata, metrics, hyperparameters, and rationale."""
    _ensure_model_loaded()
    return predictor.get_model_info()


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(student: StudentFeatures) -> PredictionResponse:
    """Predict a single student's academic outcome and log the request for monitoring."""
    _ensure_model_loaded()
    features = student.to_feature_dict()
    try:
        result = predictor.predict_one(features)
        prediction_id = log_prediction_event(features=features, prediction_result=result)
        return PredictionResponse(prediction_id=prediction_id, **result)
    except ValueError as exc:
        logger.warning("Validation error during prediction: %s", exc)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during prediction: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error while generating prediction.",
        ) from exc


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict outcomes for a batch of students (1–500 records)."""
    _ensure_model_loaded()
    feature_dicts = [s.to_feature_dict() for s in payload.students]
    try:
        results = predictor.predict_batch(feature_dicts)
        responses: list[PredictionResponse] = []
        for feat, res in zip(feature_dicts, results):
            pid = log_prediction_event(features=feat, prediction_result=res)
            responses.append(PredictionResponse(prediction_id=pid, **res))
        return BatchPredictionResponse(count=len(responses), predictions=responses)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during batch prediction: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error while generating batch predictions.",
        ) from exc


@app.post("/feedback", tags=["Monitoring"])
def submit_feedback(payload: FeedbackRequest) -> dict[str, Any]:
    """Record the actual student outcome for a past prediction_id (production performance tracking)."""
    try:
        record = log_feedback_event(
            prediction_id=payload.prediction_id,
            actual_label=payload.actual_label,
        )
        return {"status": "recorded", **record}
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to record feedback: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save ground-truth feedback.",
        ) from exc
