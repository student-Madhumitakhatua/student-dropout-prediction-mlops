"""Model training, hyperparameter tuning, feature selection, and MLflow tracking."""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data.preprocessing import (
    build_preprocessor,
    get_feature_names,
    load_splits,
)
from src.models.evaluate import (
    compute_classification_metrics,
    extract_feature_importances,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_multiclass_roc,
    save_json,
)
from src.utils.config import get_path, get_project_root, load_config
from src.utils.logger import get_logger

warnings.filterwarnings("ignore", category=UserWarning)
logger = get_logger(__name__)


def _configure_mlflow(config: dict[str, Any]) -> str:
    """Configure local SQLite MLflow tracking URI and return experiment name."""
    ml_cfg = config["mlflow"]
    raw_uri = str(ml_cfg["tracking_uri"])
    if raw_uri.startswith("sqlite:///"):
        db_rel = raw_uri.replace("sqlite:///", "", 1)
        db_path = (get_project_root() / db_rel).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        tracking_uri = f"sqlite:///{db_path.as_posix()}"
    else:
        tracking_uri = raw_uri

    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = str(ml_cfg["experiment_name"])
    mlflow.set_experiment(experiment_name)
    logger.info("MLflow configured: tracking_uri=%s | experiment=%s", tracking_uri, experiment_name)
    return experiment_name


def _get_model_specs(random_state: int) -> dict[str, dict[str, Any]]:
    """Define the 5 required candidate classifiers and their hyperparameter search spaces."""
    return {
        "logistic_regression": {
            "display_name": "Logistic Regression",
            "estimator": LogisticRegression(
                max_iter=2000,
                random_state=random_state,
            ),
            "param_distributions": {
                "clf__C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
                "clf__class_weight": [None, "balanced"],
            },
            "n_iter": 10,
        },
        "decision_tree": {
            "display_name": "Decision Tree",
            "estimator": DecisionTreeClassifier(random_state=random_state),
            "param_distributions": {
                "clf__max_depth": [5, 7, 10, 14, 18, None],
                "clf__min_samples_split": [2, 5, 10, 20],
                "clf__min_samples_leaf": [1, 2, 4, 8],
                "clf__criterion": ["gini", "entropy"],
                "clf__class_weight": [None, "balanced"],
            },
            "n_iter": 16,
        },
        "random_forest": {
            "display_name": "Random Forest",
            "estimator": RandomForestClassifier(random_state=random_state, n_jobs=-1),
            "param_distributions": {
                "clf__n_estimators": [200, 300, 450],
                "clf__max_depth": [12, 18, 25, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", "log2"],
                "clf__class_weight": [None, "balanced", "balanced_subsample"],
            },
            "n_iter": 16,
        },
        "xgboost": {
            "display_name": "XGBoost",
            "estimator": XGBClassifier(
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=random_state,
                n_jobs=-1,
                tree_method="hist",
            ),
            "param_distributions": {
                "clf__n_estimators": [150, 250, 350],
                "clf__max_depth": [3, 4, 5, 6],
                "clf__learning_rate": [0.03, 0.05, 0.08, 0.12],
                "clf__subsample": [0.75, 0.85, 1.0],
                "clf__colsample_bytree": [0.65, 0.8, 1.0],
                "clf__min_child_weight": [1, 3, 5],
                "clf__reg_alpha": [0.0, 0.1, 0.5],
                "clf__reg_lambda": [1.0, 2.0, 5.0],
            },
            "n_iter": 18,
        },
        "svm": {
            "display_name": "Support Vector Machine",
            "estimator": SVC(
                probability=True,
                random_state=random_state,
            ),
            "param_distributions": {
                "clf__C": [0.5, 1.0, 2.0, 4.0],
                "clf__gamma": ["scale", 0.01, 0.03, 0.05],
                "clf__kernel": ["rbf", "linear"],
                "clf__class_weight": [None, "balanced"],
            },
            "n_iter": 10,
        },
    }


def _select_features_experiment(
    X_train_proc: np.ndarray,
    y_train: np.ndarray,
    X_val_proc: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    random_state: int,
) -> tuple[SelectFromModel | None, list[str], dict[str, Any]]:
    """Compare full feature set vs tree-based SelectFromModel on validation F1-macro."""
    base_eval = RandomForestClassifier(
        n_estimators=250, random_state=random_state, n_jobs=-1, class_weight="balanced"
    )
    base_eval.fit(X_train_proc, y_train)
    from sklearn.metrics import f1_score

    f1_full = float(f1_score(y_val, base_eval.predict(X_val_proc), average="macro"))

    selector = SelectFromModel(
        estimator=RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=-1, class_weight="balanced"
        ),
        threshold="0.5*mean",
    )
    selector.fit(X_train_proc, y_train)
    mask = selector.get_support()
    X_tr_sel = selector.transform(X_train_proc)
    X_va_sel = selector.transform(X_val_proc)

    sel_eval = RandomForestClassifier(
        n_estimators=250, random_state=random_state, n_jobs=-1, class_weight="balanced"
    )
    sel_eval.fit(X_tr_sel, y_train)
    f1_sel = float(f1_score(y_val, sel_eval.predict(X_va_sel), average="macro"))

    # Use feature selection if it improves or matches within 0.003 while reducing dimensionality
    use_selected = (f1_sel >= f1_full - 0.003) and (0 < int(mask.sum()) < len(feature_names))
    selected_names = [f for f, keep in zip(feature_names, mask) if keep] if use_selected else feature_names

    fs_report = {
        "original_feature_count": int(len(feature_names)),
        "candidate_selected_count": int(mask.sum()),
        "val_f1_macro_all_features": round(f1_full, 4),
        "val_f1_macro_selected_features": round(f1_sel, 4),
        "used_feature_selection": bool(use_selected),
        "final_feature_count": int(len(selected_names)),
        "selection_method": "SelectFromModel(RandomForest, threshold='0.5*mean')" if use_selected else "All preprocessed features retained",
    }
    logger.info(
        "Feature selection check: all=%d (F1=%.4f) vs selected=%d (F1=%.4f) -> use_selected=%s",
        len(feature_names),
        f1_full,
        int(mask.sum()),
        f1_sel,
        use_selected,
    )
    return (selector if use_selected else None), selected_names, fs_report


def _build_selection_rationale(
    winner_row: dict[str, Any],
    comparison_df: pd.DataFrame,
    fs_report: dict[str, Any],
) -> str:
    """Create a grounded, data-backed explanation of why the winning model was chosen."""
    runner_up = comparison_df.iloc[1].to_dict() if len(comparison_df) > 1 else None
    lines = [
        f"Selected Model: {winner_row['display_name']} ({winner_row['model_name']})",
        f"Selection Criterion: Highest validation macro F1-score (chosen because the target has class imbalance: Graduate 49.9%, Dropout 32.1%, Enrolled 17.9%).",
        (
            f"Validation Performance: F1-Macro = {winner_row['val_f1_macro']:.4f}, "
            f"Accuracy = {winner_row['val_accuracy']:.4f}, "
            f"F1-Weighted = {winner_row['val_f1_weighted']:.4f}, "
            f"ROC-AUC (OvR Macro) = {winner_row['val_roc_auc_ovr_macro']:.4f}, "
            f"5-Fold CV F1-Macro = {winner_row['cv_f1_macro_mean']:.4f} +/- {winner_row['cv_f1_macro_std']:.4f}."
        ),
    ]
    if runner_up is not None:
        delta = winner_row["val_f1_macro"] - runner_up["val_f1_macro"]
        lines.append(
            f"Comparison vs Runner-Up ({runner_up['display_name']}): +{delta:.4f} validation F1-Macro "
            f"({runner_up['val_f1_macro']:.4f} vs {winner_row['val_f1_macro']:.4f})."
        )
    lines.append(
        f"Feature Selection: {fs_report['selection_method']} "
        f"({fs_report['final_feature_count']} / {fs_report['original_feature_count']} features)."
    )
    return " ".join(lines)


def run_training(
    config_path: str | None = None,
    register_model: bool = True,
    promote_to_staging_only: bool = False,
) -> dict[str, Any]:
    """Train, tune, compare 5 algorithms with MLflow tracking, and save best artifacts."""
    config = load_config(config_path)
    target_col = config["dataset"]["target_col"]
    tr_cfg = config["training"]
    pp_cfg = config["preprocessing"]
    ml_cfg = config["mlflow"]

    random_state = int(tr_cfg["random_state"])
    cv_folds = int(tr_cfg["cv_folds"])
    primary_metric = str(tr_cfg["primary_metric"])

    eval_dir = get_path(config, "eval_dir")
    staging_dir = get_path(config, "staging_dir")
    eval_dir.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    _configure_mlflow(config)

    train_df, val_df, test_df = load_splits(config)
    X_train = train_df.drop(columns=[target_col])
    y_train_raw = train_df[target_col].astype(str)
    X_val = val_df.drop(columns=[target_col])
    y_val_raw = val_df[target_col].astype(str)
    X_test = test_df.drop(columns=[target_col])
    y_test_raw = test_df[target_col].astype(str)

    # Fit preprocessor and label encoder strictly on train split
    preprocessor = build_preprocessor(
        add_engineered=bool(pp_cfg.get("add_engineered_features", True)),
        scale_numeric=bool(pp_cfg.get("scale_numeric", True)),
    )
    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)
    all_feature_names = get_feature_names(preprocessor)

    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_val = label_encoder.transform(y_val_raw)
    y_test = label_encoder.transform(y_test_raw)
    class_names = [str(c) for c in label_encoder.classes_]

    # Feature selection check
    selector, selected_feature_names, fs_report = _select_features_experiment(
        X_train_proc, y_train, X_val_proc, y_val, all_feature_names, random_state
    )
    if selector is not None:
        X_train_model = selector.transform(X_train_proc)
        X_val_model = selector.transform(X_val_proc)
        X_test_model = selector.transform(X_test_proc)
    else:
        X_train_model, X_val_model, X_test_model = X_train_proc, X_val_proc, X_test_proc

    save_json(fs_report, eval_dir / "feature_selection_report.json")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    specs = _get_model_specs(random_state)
    requested_models = list(tr_cfg.get("models", list(specs.keys())))

    comparison_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, dict[str, Any]] = {}
    run_timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    for model_key in requested_models:
        if model_key not in specs:
            logger.warning("Unknown model key '%s'; skipping.", model_key)
            continue
        spec = specs[model_key]
        display_name = spec["display_name"]
        logger.info("Training & tuning %s (%d-fold CV, n_iter=%d)...", display_name, cv_folds, spec["n_iter"])

        pipe = Pipeline(steps=[("clf", spec["estimator"])])
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=spec["param_distributions"],
            n_iter=int(spec["n_iter"]),
            scoring=primary_metric,
            cv=cv,
            random_state=random_state,
            n_jobs=-1,
            refit=True,
        )

        with mlflow.start_run(run_name=f"{model_key}_{run_timestamp}") as run:
            search.fit(X_train_model, y_train)
            best_est = search.best_estimator_.named_steps["clf"]
            best_params = {
                k.replace("clf__", ""): v for k, v in search.best_params_.items()
            }

            cv_mean = float(search.best_score_)
            cv_std = float(search.cv_results_["std_test_score"][search.best_index_])

            val_pred = best_est.predict(X_val_model)
            val_proba = best_est.predict_proba(X_val_model) if hasattr(best_est, "predict_proba") else None
            val_metrics = compute_classification_metrics(y_val, val_pred, val_proba, class_names)

            # Log to MLflow
            mlflow.log_param("model_name", model_key)
            mlflow.log_param("display_name", display_name)
            mlflow.log_param("feature_count", len(selected_feature_names))
            mlflow.log_param("feature_selection_used", bool(selector is not None))
            mlflow.log_param("cv_folds", cv_folds)
            mlflow.log_params(best_params)

            mlflow.log_metric("cv_f1_macro_mean", cv_mean)
            mlflow.log_metric("cv_f1_macro_std", cv_std)
            for mk in (
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "precision_weighted",
                "recall_weighted",
                "f1_weighted",
                "roc_auc_ovr_macro",
                "roc_auc_ovr_weighted",
            ):
                if val_metrics.get(mk) is not None:
                    mlflow.log_metric(f"val_{mk}", float(val_metrics[mk]))

            # Save per-model confusion matrix artifact
            cm_path = eval_dir / f"cm_{model_key}.png"
            plot_confusion_matrix(
                y_val, val_pred, class_names, f"{display_name} — Validation Confusion Matrix", cm_path
            )
            mlflow.log_artifact(str(cm_path), artifact_path="plots")

            # MLflow 3.x uses skops by default; explicitly allow Tree node storage
            # and fall back to cloudpickle only for third-party estimators (e.g. XGBoost).
            try:
                mlflow.sklearn.log_model(
                    best_est,
                    name="model",
                    skops_trusted_types=["sklearn.tree._tree.Tree"],
                )
            except Exception:
                mlflow.sklearn.log_model(
                    best_est,
                    name="model",
                    serialization_format="cloudpickle",
                )

            row = {
                "model_name": model_key,
                "display_name": display_name,
                "mlflow_run_id": run.info.run_id,
                "cv_f1_macro_mean": round(cv_mean, 4),
                "cv_f1_macro_std": round(cv_std, 4),
                "val_accuracy": round(val_metrics["accuracy"], 4),
                "val_precision_macro": round(val_metrics["precision_macro"], 4),
                "val_recall_macro": round(val_metrics["recall_macro"], 4),
                "val_f1_macro": round(val_metrics["f1_macro"], 4),
                "val_f1_weighted": round(val_metrics["f1_weighted"], 4),
                "val_roc_auc_ovr_macro": round(val_metrics["roc_auc_ovr_macro"] or 0.0, 4),
                "val_roc_auc_ovr_weighted": round(val_metrics["roc_auc_ovr_weighted"] or 0.0, 4),
                "best_params": best_params,
            }
            comparison_rows.append(row)
            fitted_models[model_key] = {
                "estimator": best_est,
                "row": row,
                "val_metrics": val_metrics,
                "run_id": run.info.run_id,
            }
            logger.info(
                "Finished %s | CV F1=%.4f | Val Acc=%.4f | Val F1-Macro=%.4f | Val AUC=%.4f",
                display_name,
                cv_mean,
                val_metrics["accuracy"],
                val_metrics["f1_macro"],
                val_metrics["roc_auc_ovr_macro"] or 0.0,
            )

    comparison_df = (
        pd.DataFrame(comparison_rows)
        .sort_values(by=["val_f1_macro", "val_roc_auc_ovr_macro", "val_accuracy"], ascending=False)
        .reset_index(drop=True)
    )
    comparison_csv_df = comparison_df.drop(columns=["best_params"])
    comparison_csv_df.to_csv(eval_dir / "model_comparison.csv", index=False)
    save_json({"models": comparison_rows}, eval_dir / "model_comparison.json")

    comparison_plot = plot_model_comparison(comparison_df, eval_dir / "model_comparison.png")

    # Select winning model strictly on validation performance
    winner_row = comparison_df.iloc[0].to_dict()
    winner_key = str(winner_row["model_name"])
    winner_est = fitted_models[winner_key]["estimator"]
    winner_val_metrics = fitted_models[winner_key]["val_metrics"]
    winner_run_id = fitted_models[winner_key]["run_id"]

    # Final untouched hold-out test evaluation (performed once on winner!)
    test_pred = winner_est.predict(X_test_model)
    test_proba = winner_est.predict_proba(X_test_model) if hasattr(winner_est, "predict_proba") else None
    test_metrics = compute_classification_metrics(y_test, test_pred, test_proba, class_names)

    # Diagnostic plots for best model
    best_cm_path = plot_confusion_matrix(
        y_test,
        test_pred,
        class_names,
        f"Best Model ({winner_row['display_name']}) — Hold-out Test Confusion Matrix",
        eval_dir / "best_model_confusion_matrix.png",
    )
    best_roc_path = None
    if test_proba is not None:
        best_roc_path = plot_multiclass_roc(
            y_test,
            test_proba,
            class_names,
            f"Best Model ({winner_row['display_name']}) — Test ROC Curves (OvR)",
            eval_dir / "best_model_roc_curves.png",
        )

    imp_df = extract_feature_importances(winner_est, selected_feature_names, top_n=20)
    imp_df.to_csv(eval_dir / "feature_importance.csv", index=False)
    best_imp_path = plot_feature_importance(
        imp_df,
        f"Top 20 Most Important Features — {winner_row['display_name']}",
        eval_dir / "feature_importance.png",
    )

    rationale = _build_selection_rationale(winner_row, comparison_df, fs_report)

    # Register winning model in MLflow Model Registry
    registered_version = None
    if register_model:
        try:
            model_uri = f"runs:/{winner_run_id}/model"
            mv = mlflow.register_model(model_uri=model_uri, name=str(ml_cfg["registered_model_name"]))
            registered_version = str(mv.version)
            logger.info(
                "Registered model '%s' version %s from run %s",
                ml_cfg["registered_model_name"],
                registered_version,
                winner_run_id,
            )
        except Exception as exc:
            logger.warning("MLflow model registration skipped due to error: %s", exc)

    # Log hold-out test evaluation & summary artifacts to a dedicated summary MLflow run
    with mlflow.start_run(run_name=f"best_model_evaluation_{run_timestamp}"):
        mlflow.log_param("winner_model", winner_key)
        mlflow.log_param("winner_display_name", winner_row["display_name"])
        mlflow.log_param("registered_version", registered_version or "none")
        for mk in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "roc_auc_ovr_macro"):
            if test_metrics.get(mk) is not None:
                mlflow.log_metric(f"test_{mk}", float(test_metrics[mk]))
        mlflow.log_artifact(str(comparison_plot), artifact_path="summary_plots")
        mlflow.log_artifact(str(best_cm_path), artifact_path="summary_plots")
        if best_roc_path is not None:
            mlflow.log_artifact(str(best_roc_path), artifact_path="summary_plots")
        if best_imp_path is not None:
            mlflow.log_artifact(str(best_imp_path), artifact_path="summary_plots")

    metadata: dict[str, Any] = {
        "model_name": winner_key,
        "display_name": str(winner_row["display_name"]),
        "model_version": registered_version or f"v_{run_timestamp}",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "mlflow_run_id": winner_run_id,
        "mlflow_registered_name": str(ml_cfg["registered_model_name"]),
        "classes": class_names,
        "primary_metric": primary_metric,
        "cv_folds": cv_folds,
        "cv_f1_macro_mean": winner_row["cv_f1_macro_mean"],
        "cv_f1_macro_std": winner_row["cv_f1_macro_std"],
        "best_params": winner_row["best_params"],
        "feature_selection": fs_report,
        "selected_feature_names": selected_feature_names,
        "validation_metrics": winner_val_metrics,
        "test_metrics": test_metrics,
        "selection_rationale": rationale,
        "top_features": imp_df.to_dict(orient="records"),
    }

    # Always save candidate bundle to staging first
    joblib.dump(preprocessor, staging_dir / "preprocessor.joblib")
    joblib.dump(winner_est, staging_dir / "model.joblib")
    joblib.dump(label_encoder, staging_dir / "label_encoder.joblib")
    if selector is not None:
        joblib.dump(selector, staging_dir / "feature_selector.joblib")
    elif (staging_dir / "feature_selector.joblib").exists():
        (staging_dir / "feature_selector.joblib").unlink()
    save_json(metadata, staging_dir / "metadata.json")

    if not promote_to_staging_only:
        best_dir = get_path(config, "best_model_dir")
        best_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("preprocessor.joblib", "model.joblib", "label_encoder.joblib", "metadata.json"):
            src = staging_dir / fname
            dst = best_dir / fname
            dst.write_bytes(src.read_bytes())
        sel_src = staging_dir / "feature_selector.joblib"
        sel_dst = best_dir / "feature_selector.joblib"
        if sel_src.exists():
            sel_dst.write_bytes(sel_src.read_bytes())
        elif sel_dst.exists():
            sel_dst.unlink()
        logger.info("Promoted winning model (%s) to %s", winner_row["display_name"], best_dir)

    save_json(metadata, eval_dir / "best_model_evaluation.json")
    logger.info(
        "Training complete! Winner=%s | Val F1-Macro=%.4f | Test Acc=%.4f | Test F1-Macro=%.4f | Test AUC=%.4f",
        winner_row["display_name"],
        winner_row["val_f1_macro"],
        test_metrics["accuracy"],
        test_metrics["f1_macro"],
        test_metrics["roc_auc_ovr_macro"] or 0.0,
    )
    return metadata


if __name__ == "__main__":
    run_training()
