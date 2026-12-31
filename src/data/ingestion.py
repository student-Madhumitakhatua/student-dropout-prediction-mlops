"""Data ingestion module for the UCI Student Dropout and Academic Success dataset (#697)."""

from __future__ import annotations

import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import get_path, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Official UCI #697 feature names (with whitespace stripped)
EXPECTED_COLUMNS = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
    "Target",
]

FEATURE_COLUMNS = [col for col in EXPECTED_COLUMNS if col != "Target"]


def download_dataset(url: str, destination: Path, force: bool = False) -> Path:
    """Download the UCI zip archive if not already present locally."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        logger.info("Dataset archive already exists at %s; skipping download.", destination)
        return destination

    logger.info("Downloading dataset from %s -> %s", url, destination)
    urllib.request.urlretrieve(url, destination)
    logger.info("Download completed successfully (%.2f KB).", destination.stat().st_size / 1024)
    return destination


def extract_raw_csv(zip_path: Path, output_csv: Path) -> Path:
    """Extract the CSV file from the UCI zip archive into a canonical raw CSV path."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Zip archive not found: {zip_path}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise ValueError(f"No CSV file found inside archive {zip_path}")
        csv_member = csv_members[0]
        logger.info("Extracting '%s' from %s -> %s", csv_member, zip_path, output_csv)
        with zf.open(csv_member) as src, output_csv.open("wb") as dst:
            dst.write(src.read())
    return output_csv


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace (e.g. trailing tab on 'Daytime/evening attendance\\t')."""
    renamed = {col: str(col).strip() for col in df.columns}
    if any(k != v for k, v in renamed.items()):
        logger.info("Normalized whitespace in column headers.")
    return df.rename(columns=renamed)


def validate_dataset(df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Validate structure, target values, and basic data integrity rules."""
    ds_cfg = config["dataset"]
    target_col = ds_cfg["target_col"]
    allowed_classes = set(ds_cfg["classes"])
    min_rows = int(ds_cfg.get("expected_min_rows", 1000))
    min_cols = int(ds_cfg.get("expected_min_cols", 36))

    errors: list[str] = []

    if df.shape[0] < min_rows:
        errors.append(f"Row count {df.shape[0]} is below expected minimum {min_rows}.")
    if df.shape[1] < min_cols:
        errors.append(f"Column count {df.shape[1]} is below expected minimum {min_cols}.")

    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing expected columns: {missing_cols}")

    if target_col in df.columns:
        unique_targets = set(df[target_col].dropna().astype(str).unique())
        unexpected = unique_targets - allowed_classes
        if unexpected:
            errors.append(f"Unexpected target labels found: {unexpected}")

    if errors:
        raise ValueError("Dataset validation failed: " + " | ".join(errors))

    validation_summary = {
        "valid": True,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicates_total": int(df.duplicated().sum()),
        "target_distribution": {
            str(k): int(v) for k, v in df[target_col].value_counts().to_dict().items()
        },
    }
    logger.info(
        "Dataset validation passed: %d rows x %d cols | nulls=%d | duplicates=%d",
        validation_summary["rows"],
        validation_summary["columns"],
        validation_summary["missing_values_total"],
        validation_summary["duplicates_total"],
    )
    return validation_summary


def clean_raw_dataset(df: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply basic cleaning: strip headers, handle missing values and exact duplicates."""
    target_col = config["dataset"]["target_col"]
    drop_dups = bool(config["preprocessing"].get("drop_duplicates", True))

    cleaned = normalize_column_names(df.copy())
    initial_rows = len(cleaned)

    # Drop rows with missing target
    missing_target = int(cleaned[target_col].isna().sum())
    if missing_target > 0:
        cleaned = cleaned.dropna(subset=[target_col])
        logger.warning("Dropped %d rows with missing target values.", missing_target)

    # Handle missing feature values safely if present in future data batches
    imputed_cols: dict[str, int] = {}
    for col in cleaned.columns:
        if col == target_col:
            continue
        null_count = int(cleaned[col].isna().sum())
        if null_count > 0:
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                fill_value = cleaned[col].median()
            else:
                fill_value = cleaned[col].mode().iloc[0]
            cleaned[col] = cleaned[col].fillna(fill_value)
            imputed_cols[col] = null_count
            logger.info("Imputed %d missing values in '%s'.", null_count, col)

    # Clean target whitespace
    cleaned[target_col] = cleaned[target_col].astype(str).str.strip()

    # Remove exact duplicate rows
    dups_removed = 0
    if drop_dups:
        before_dups = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        dups_removed = before_dups - len(cleaned)
        if dups_removed > 0:
            logger.info("Removed %d duplicate rows.", dups_removed)

    cleaning_summary = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(cleaned)),
        "missing_target_dropped": missing_target,
        "imputed_feature_counts": imputed_cols,
        "duplicates_removed": int(dups_removed),
    }
    return cleaned, cleaning_summary


def run_ingestion(
    config_path: str | None = None,
    force_download: bool = False,
) -> dict[str, Any]:
    """Execute full ingestion pipeline: download -> extract -> validate -> clean -> save."""
    config = load_config(config_path)
    ds_cfg = config["dataset"]

    raw_zip = get_path(config, "raw_zip")
    raw_csv = get_path(config, "raw_csv")
    cleaned_csv = get_path(config, "cleaned_csv")
    eval_dir = get_path(config, "eval_dir")
    eval_dir.mkdir(parents=True, exist_ok=True)
    cleaned_csv.parent.mkdir(parents=True, exist_ok=True)

    # Reuse existing extracted CSV inside data/raw/ if raw_csv doesn't exist yet
    if not raw_csv.exists():
        if not raw_zip.exists() or force_download:
            download_dataset(ds_cfg["url"], raw_zip, force=force_download)
        extract_raw_csv(raw_zip, raw_csv)
    elif force_download:
        download_dataset(ds_cfg["url"], raw_zip, force=True)
        extract_raw_csv(raw_zip, raw_csv)

    logger.info("Loading raw dataset from %s", raw_csv)
    df_raw = pd.read_csv(raw_csv, sep=ds_cfg["separator"])
    df_norm = normalize_column_names(df_raw)
    validation = validate_dataset(df_norm, config)
    df_cleaned, cleaning = clean_raw_dataset(df_raw, config)

    # Save canonical cleaned dataset with standard comma separator for downstream tools
    df_cleaned.to_csv(cleaned_csv, index=False)
    logger.info("Saved cleaned dataset to %s (%d rows x %d cols).", cleaned_csv, *df_cleaned.shape)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": ds_cfg["name"],
        "uci_id": ds_cfg["uci_id"],
        "source_page": ds_cfg["source_page"],
        "raw_csv_path": str(raw_csv),
        "cleaned_csv_path": str(cleaned_csv),
        "validation": validation,
        "cleaning": cleaning,
    }
    report_path = eval_dir / "ingestion_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved ingestion report to %s", report_path)
    return report


if __name__ == "__main__":
    run_ingestion()
