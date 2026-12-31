"""Production prediction logging and Evidently AI drift/performance monitoring."""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.ingestion import FEATURE_COLUMNS
from src.utils.config import get_path, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="logs/monitoring.log")

KEY_MONITORED_FEATURES = [
    "Admission grade",
    "Previous qualification (grade)",
    "Age at enrollment",
    "Tuition fees up to date",
    "Debtor",
    "Scholarship holder",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]


def log_prediction_event(
    features: dict[str, Any],
    prediction_result: dict[str, Any],
    prediction_id: str | None = None,
    log_path: Path | None = None,
) -> str:
    """Append a single real API prediction event to logs/predictions_log.jsonl."""
    config = load_config()
    target_path = log_path or get_path(config, "predictions_log")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    pid = prediction_id or str(uuid.uuid4())
    event = {
        "prediction_id": pid,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "features": features,
        "predicted_class": prediction_result["predicted_class"],
        "probabilities": prediction_result["probabilities"],
        "confidence": prediction_result["confidence"],
        "dropout_risk_level": prediction_result["dropout_risk_level"],
        "model_version": prediction_result.get("model_version", "unknown"),
    }
    with target_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
    return pid


def log_feedback_event(
    prediction_id: str,
    actual_label: str,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Record a ground-truth outcome once a student's actual outcome is known."""
    config = load_config()
    allowed = set(config["dataset"]["classes"])
    if actual_label not in allowed:
        raise ValueError(f"actual_label must be one of {sorted(allowed)}, got '{actual_label}'.")

    target_path = log_path or get_path(config, "feedback_log")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "prediction_id": prediction_id,
        "actual_label": actual_label,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with target_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def load_prediction_logs(log_path: Path | None = None) -> pd.DataFrame:
    """Load real logged prediction requests into a flat DataFrame."""
    config = load_config()
    path = log_path or get_path(config, "predictions_log")
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue
            row = dict(evt.get("features", {}))
            row["prediction_id"] = evt.get("prediction_id")
            row["timestamp_utc"] = evt.get("timestamp_utc")
            row["predicted_class"] = evt.get("predicted_class")
            row["confidence"] = evt.get("confidence")
            row["dropout_risk_level"] = evt.get("dropout_risk_level")
            row["model_version"] = evt.get("model_version")
            probs = evt.get("probabilities", {})
            for cls, val in probs.items():
                row[f"prob_{cls}"] = val
            rows.append(row)
    return pd.DataFrame(rows)


def load_feedback_logs(log_path: Path | None = None) -> pd.DataFrame:
    """Load recorded ground-truth feedback outcomes."""
    config = load_config()
    path = log_path or get_path(config, "feedback_log")
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return pd.DataFrame(records)


def _run_evidently_drift_report(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    html_path: Path,
) -> dict[str, Any]:
    """Run Evidently DataDrift report supporting both 0.7+ and 0.4–0.6 APIs."""
    html_path.parent.mkdir(parents=True, exist_ok=True)

    # Try Evidently 0.7+ API first
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        snapshot = report.run(reference_data=ref_df, current_data=curr_df)
        snapshot.save_html(str(html_path))
        result_dict = snapshot.dict()

        drifted_cols: list[str] = []
        n_drifted = 0
        drift_share = 0.0
        for metric in result_dict.get("metrics", []):
            val = metric.get("value", {})
            if isinstance(val, dict) and "share" in val and "count" in val:
                n_drifted = int(val["count"])
                drift_share = float(val["share"])
            mid = str(metric.get("metric_id", ""))
            if mid.startswith("ValueDrift(") and isinstance(val, (int, float)):
                # p-value < 0.05 indicates statistically significant drift for standard tests
                col_part = mid.split("column=", 1)[-1].rstrip(")") if "column=" in mid else mid
                if float(val) < 0.05:
                    drifted_cols.append(col_part)

        return {
            "evidently_api": "v0.7+",
            "n_features_analyzed": int(ref_df.shape[1]),
            "n_drifted_features": n_drifted,
            "drift_share": round(drift_share, 4),
            "drifted_features": drifted_cols,
            "dataset_drift_detected": bool(drift_share >= 0.3),
            "html_report_path": str(html_path),
        }
    except ImportError:
        pass

    # Fallback: Evidently 0.4–0.6 API
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df, current_data=curr_df)
    report.save_html(str(html_path))
    result_dict = report.as_dict()

    drift_res = result_dict["metrics"][0]["result"]
    drift_by_col = result_dict["metrics"][1]["result"].get("drift_by_columns", {})
    drifted_cols = [
        col for col, info in drift_by_col.items() if info.get("drift_detected", False)
    ]
    return {
        "evidently_api": "v0.4-0.6",
        "n_features_analyzed": int(drift_res.get("number_of_columns", ref_df.shape[1])),
        "n_drifted_features": int(drift_res.get("number_of_drifted_columns", len(drifted_cols))),
        "drift_share": round(float(drift_res.get("share_of_drifted_columns", 0.0)), 4),
        "drifted_features": drifted_cols,
        "dataset_drift_detected": bool(drift_res.get("dataset_drift", False)),
        "html_report_path": str(html_path),
    }


def _compute_numeric_distribution_stats(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    features: list[str],
) -> list[dict[str, Any]]:
    """Compute reference vs current summary stats for transparent dashboard display."""
    stats: list[dict[str, Any]] = []
    for col in features:
        if col not in ref_df.columns or col not in curr_df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(ref_df[col]):
            continue
        ref_mean = float(ref_df[col].mean())
        ref_std = float(ref_df[col].std())
        curr_mean = float(curr_df[col].mean())
        curr_std = float(curr_df[col].std())
        z_shift = abs(curr_mean - ref_mean) / ref_std if ref_std > 1e-9 else 0.0
        stats.append(
            {
                "feature": col,
                "ref_mean": round(ref_mean, 3),
                "ref_std": round(ref_std, 3),
                "curr_mean": round(curr_mean, 3),
                "curr_std": round(curr_std, 3),
                "mean_shift_z": round(float(z_shift), 3),
            }
        )
    return sorted(stats, key=lambda x: x["mean_shift_z"], reverse=True)


def run_drift_monitoring(
    current_csv: str | Path | None = None,
    config_path: str | None = None,
) -> dict[str, Any]:
    """Generate Evidently drift report using real prediction logs (or explicit comparison CSV).

    IMPORTANT: Never fabricates production traffic. If no real prediction logs exist
    and no explicit `current_csv` is supplied, reports `status='insufficient_data'`.
    """
    config = load_config(config_path)
    mon_cfg = config["monitoring"]
    ref_path = get_path(config, "reference_csv")
    if not ref_path.exists():
        raise FileNotFoundError(
            f"Reference dataset missing at {ref_path}. Run preprocessing first."
        )

    ref_full = pd.read_csv(ref_path)
    ref_full.columns = [str(c).strip() for c in ref_full.columns]

    report_json_path = Path(config["monitoring"]["report_json"])
    if not report_json_path.is_absolute():
        from src.utils.config import get_project_root
        report_json_path = get_project_root() / report_json_path
    report_html_path = Path(config["monitoring"]["report_html"])
    if not report_html_path.is_absolute():
        from src.utils.config import get_project_root
        report_html_path = get_project_root() / report_html_path

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_html_path.parent.mkdir(parents=True, exist_ok=True)

    if current_csv is not None:
        curr_path = Path(current_csv)
        curr_full = pd.read_csv(curr_path)
        curr_full.columns = [str(c).strip() for c in curr_full.columns]
        data_source = f"explicit_validation_csv:{curr_path.name}"
        is_live_production = False
    else:
        curr_full = load_prediction_logs()
        recent_window = int(mon_cfg.get("recent_window", 500))
        if len(curr_full) > recent_window:
            curr_full = curr_full.tail(recent_window).reset_index(drop=True)
        data_source = "live_api_predictions_log"
        is_live_production = True

    min_samples = int(mon_cfg.get("min_samples_for_drift", 10))
    if len(curr_full) < min_samples:
        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "insufficient_data",
            "is_live_production_data": is_live_production,
            "data_source": data_source,
            "current_samples": int(len(curr_full)),
            "min_samples_required": min_samples,
            "message": (
                f"Only {len(curr_full)} logged request(s) found; at least {min_samples} "
                "real requests are required before running statistical drift tests."
            ),
        }
        report_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info(summary["message"])
        return summary

    # Compare overlapping model input features
    common_cols = [c for c in FEATURE_COLUMNS if c in ref_full.columns and c in curr_full.columns]
    ref_features = ref_full[common_cols].copy()
    curr_features = curr_full[common_cols].copy()

    drift_info = _run_evidently_drift_report(ref_features, curr_features, report_html_path)
    dist_stats = _compute_numeric_distribution_stats(ref_features, curr_features, KEY_MONITORED_FEATURES)

    pred_dist: dict[str, int] = {}
    if "predicted_class" in curr_full.columns:
        pred_dist = {str(k): int(v) for k, v in curr_full["predicted_class"].value_counts().to_dict().items()}

    # Evaluate live performance only when actual feedback labels exist
    performance_summary: dict[str, Any] = {
        "status": "no_actual_labels_yet",
        "message": "Actual student outcome labels have not been logged via feedback yet.",
    }
    if is_live_production and "prediction_id" in curr_full.columns:
        feedback_df = load_feedback_logs()
        if not feedback_df.empty:
            merged = curr_full.merge(feedback_df, on="prediction_id", how="inner")
            if len(merged) >= 5:
                from sklearn.metrics import accuracy_score, f1_score

                performance_summary = {
                    "status": "available",
                    "labeled_samples": int(len(merged)),
                    "live_accuracy": round(
                        float(accuracy_score(merged["actual_label"], merged["predicted_class"])), 4
                    ),
                    "live_f1_macro": round(
                        float(f1_score(merged["actual_label"], merged["predicted_class"], average="macro", zero_division=0)),
                        4,
                    ),
                }
            else:
                performance_summary["labeled_samples"] = int(len(merged))
                performance_summary["message"] = (
                    f"Only {len(merged)} matched feedback label(s); at least 5 needed for live metrics."
                )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "is_live_production_data": is_live_production,
        "data_source": data_source,
        "reference_samples": int(len(ref_features)),
        "current_samples": int(len(curr_features)),
        "drift_results": drift_info,
        "prediction_distribution": pred_dist,
        "feature_distribution_shifts": dist_stats,
        "live_performance": performance_summary,
    }
    report_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Monitoring report generated (%s): drifted=%d/%d (%.1f%%)",
        data_source,
        drift_info["n_drifted_features"],
        drift_info["n_features_analyzed"],
        drift_info["drift_share"] * 100,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidently AI drift monitoring report.")
    parser.add_argument(
        "--current-csv",
        type=str,
        default=None,
        help="Optional explicit CSV (e.g. data/processed/test.csv) for offline drift validation.",
    )
    args = parser.parse_args()
    run_drift_monitoring(current_csv=args.current_csv)


if __name__ == "__main__":
    main()
