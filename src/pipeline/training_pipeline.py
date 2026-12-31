"""Automated end-to-end training & gated promotion pipeline with APScheduler."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from src.data.eda import run_eda
from src.data.ingestion import run_ingestion
from src.data.preprocessing import run_preprocessing
from src.models.train import run_training
from src.utils.config import get_path, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="logs/pipeline.log")

ARTIFACT_FILES = [
    "preprocessor.joblib",
    "model.joblib",
    "label_encoder.joblib",
    "feature_selector.joblib",
    "metadata.json",
]


def _load_metadata(model_dir: Path) -> dict[str, Any] | None:
    meta_path = model_dir / "metadata.json"
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read metadata at %s: %s", meta_path, exc)
        return None


def _evaluate_promotion_gate(
    candidate_meta: dict[str, Any],
    prod_meta: dict[str, Any] | None,
    config: dict[str, Any],
    force_promote: bool = False,
) -> tuple[bool, str]:
    """Check whether a newly trained candidate model is safe to promote to production."""
    pipe_cfg = config["pipeline"]
    tr_cfg = config["training"]

    min_acc = float(pipe_cfg.get("min_accuracy_gate", 0.70))
    min_f1 = float(pipe_cfg.get("min_f1_macro_gate", 0.65))
    min_delta = float(tr_cfg.get("min_promotion_delta", 0.001))

    cand_val = candidate_meta.get("validation_metrics", {})
    cand_f1 = float(cand_val.get("f1_macro", 0.0))
    cand_acc = float(cand_val.get("accuracy", 0.0))

    if cand_acc < min_acc:
        return False, f"Candidate accuracy {cand_acc:.4f} < minimum gate {min_acc:.4f}."
    if cand_f1 < min_f1:
        return False, f"Candidate F1-macro {cand_f1:.4f} < minimum gate {min_f1:.4f}."

    if force_promote or prod_meta is None:
        reason = "No existing production model; initial promotion passed quality gates."
        if force_promote and prod_meta is not None:
            reason = "Forced promotion requested; candidate passed quality gates."
        return True, reason

    prod_val = prod_meta.get("validation_metrics", {})
    prod_f1 = float(prod_val.get("f1_macro", 0.0))

    if cand_f1 >= prod_f1 + min_delta:
        return (
            True,
            f"Candidate F1-macro {cand_f1:.4f} improved over production {prod_f1:.4f} "
            f"(delta={cand_f1 - prod_f1:+.4f} >= {min_delta:.4f}).",
        )
    return (
        False,
        f"Keeping existing production model: candidate F1-macro {cand_f1:.4f} did not beat "
        f"production {prod_f1:.4f} by required delta {min_delta:.4f}.",
    )


def _promote_staging_to_production(staging_dir: Path, prod_dir: Path) -> None:
    """Safely back up current production model and promote validated staging artifacts."""
    prod_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = prod_dir.parent / "previous_best_backup"

    # Backup existing production artifacts before replacing
    if (prod_dir / "model.joblib").exists():
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        shutil.copytree(prod_dir, backup_dir)
        logger.info("Backed up existing production model to %s", backup_dir)

    try:
        for fname in ARTIFACT_FILES:
            src = staging_dir / fname
            dst = prod_dir / fname
            if src.exists():
                tmp_dst = prod_dir / f".{fname}.tmp"
                shutil.copy2(src, tmp_dst)
                tmp_dst.replace(dst)
            elif fname == "feature_selector.joblib" and dst.exists():
                dst.unlink()
        logger.info("Successfully promoted staging artifacts -> %s", prod_dir)
    except Exception as exc:
        logger.error("Promotion failed (%s); attempting rollback from backup.", exc)
        if backup_dir.exists():
            for fname in ARTIFACT_FILES:
                bsrc = backup_dir / fname
                if bsrc.exists():
                    shutil.copy2(bsrc, prod_dir / fname)
        raise


def _record_pipeline_run(record: dict[str, Any], config: dict[str, Any]) -> None:
    eval_dir = get_path(config, "eval_dir")
    eval_dir.mkdir(parents=True, exist_ok=True)
    log_path = eval_dir / "pipeline_runs.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def run_full_pipeline(
    config_path: str | None = None,
    run_eda_stage: bool = False,
    force_download: bool = False,
    force_promote: bool = False,
) -> dict[str, Any]:
    """Execute ingestion -> preprocessing -> training -> gated promotion safely."""
    started_at = datetime.now(timezone.utc).isoformat()
    config = load_config(config_path)
    staging_dir = get_path(config, "staging_dir")
    prod_dir = get_path(config, "best_model_dir")

    result: dict[str, Any] = {
        "started_at_utc": started_at,
        "status": "failed",
        "promoted": False,
        "promotion_reason": "",
        "error": None,
    }

    try:
        logger.info("=== Pipeline Run Started ===")
        ingestion_report = run_ingestion(config_path=config_path, force_download=force_download)
        result["ingestion_rows"] = ingestion_report["cleaning"]["final_rows"]

        prep_summary = run_preprocessing(config_path=config_path, save_artifacts=True)
        result["train_rows"] = prep_summary["train_rows"]
        result["val_rows"] = prep_summary["val_rows"]
        result["test_rows"] = prep_summary["test_rows"]

        if run_eda_stage:
            eda_summary = run_eda(config_path=config_path)
            result["eda_figures"] = len(eda_summary["figures_generated"])

        candidate_meta = run_training(
            config_path=config_path,
            register_model=True,
            promote_to_staging_only=True,
        )
        prod_meta = _load_metadata(prod_dir)

        should_promote, reason = _evaluate_promotion_gate(
            candidate_meta=candidate_meta,
            prod_meta=prod_meta,
            config=config,
            force_promote=force_promote,
        )
        result["candidate_model"] = candidate_meta.get("display_name")
        result["candidate_version"] = candidate_meta.get("model_version")
        result["candidate_val_f1_macro"] = candidate_meta.get("validation_metrics", {}).get("f1_macro")
        result["candidate_test_f1_macro"] = candidate_meta.get("test_metrics", {}).get("f1_macro")
        result["promotion_reason"] = reason

        if should_promote:
            _promote_staging_to_production(staging_dir, prod_dir)
            result["promoted"] = True
            logger.info("PROMOTED: %s", reason)
        else:
            logger.warning("NOT PROMOTED: %s", reason)

        result["status"] = "success"
    except Exception as exc:
        logger.exception("Pipeline run failed: %s", exc)
        result["error"] = str(exc)
    finally:
        result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        _record_pipeline_run(result, config)
        logger.info("=== Pipeline Run Finished (status=%s, promoted=%s) ===", result["status"], result["promoted"])

    return result


def start_scheduler(mode: str = "cron", interval_hours: int | None = None) -> None:
    """Start APScheduler for automated periodic retraining."""
    config = load_config()
    pipe_cfg = config["pipeline"]

    scheduler = BlockingScheduler(timezone="UTC")
    if mode == "interval":
        hours = interval_hours or int(pipe_cfg.get("retrain_interval_hours", 24))
        trigger = IntervalTrigger(hours=hours)
        schedule_desc = f"every {hours} hour(s)"
    else:
        day = str(pipe_cfg.get("retrain_cron_day", "sun"))
        hour = int(pipe_cfg.get("retrain_cron_hour", 2))
        minute = int(pipe_cfg.get("retrain_cron_minute", 0))
        trigger = CronTrigger(day_of_week=day, hour=hour, minute=minute)
        schedule_desc = f"weekly on {day.upper()} at {hour:02d}:{minute:02d} UTC"

    scheduler.add_job(
        run_full_pipeline,
        trigger=trigger,
        id="scheduled_retraining",
        name="Student Dropout Model Retraining Pipeline",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    logger.info("APScheduler started: retraining scheduled %s. Press Ctrl+C to exit.", schedule_desc)
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("APScheduler stopped cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Student Dropout MLOps Training Pipeline")
    parser.add_argument(
        "--schedule",
        action="store_true",
        help="Start APScheduler for automated periodic retraining.",
    )
    parser.add_argument(
        "--mode",
        choices=["cron", "interval"],
        default="cron",
        help="Scheduling trigger type (when --schedule is used).",
    )
    parser.add_argument(
        "--interval-hours",
        type=int,
        default=None,
        help="Override interval hours for interval scheduler mode.",
    )
    parser.add_argument("--with-eda", action="store_true", help="Also regenerate EDA plots.")
    parser.add_argument("--force-download", action="store_true", help="Re-download raw UCI dataset.")
    parser.add_argument("--force-promote", action="store_true", help="Promote candidate if gates pass.")
    args = parser.parse_args()

    if args.schedule:
        start_scheduler(mode=args.mode, interval_hours=args.interval_hours)
    else:
        run_full_pipeline(
            run_eda_stage=args.with_eda,
            force_download=args.force_download,
            force_promote=args.force_promote,
        )


if __name__ == "__main__":
    main()
