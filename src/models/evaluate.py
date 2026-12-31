"""Model evaluation metrics and diagnostic visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.utils.logger import get_logger

logger = get_logger(__name__)
sns.set_theme(style="whitegrid")


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute comprehensive multiclass classification metrics."""
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    if y_proba is not None and len(class_names) >= 2:
        try:
            metrics["roc_auc_ovr_macro"] = float(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
            )
            metrics["roc_auc_ovr_weighted"] = float(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
            )
        except ValueError as exc:
            logger.warning("Could not compute ROC-AUC: %s", exc)
            metrics["roc_auc_ovr_macro"] = None
            metrics["roc_auc_ovr_weighted"] = None
    else:
        metrics["roc_auc_ovr_macro"] = None
        metrics["roc_auc_ovr_weighted"] = None

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics["per_class"] = {
        cls: {
            "precision": round(float(report_dict[cls]["precision"]), 4),
            "recall": round(float(report_dict[cls]["recall"]), 4),
            "f1_score": round(float(report_dict[cls]["f1-score"]), 4),
            "support": int(report_dict[cls]["support"]),
        }
        for cls in class_names
    }
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    title: str,
    save_path: Path,
) -> Path:
    """Save a crisp annotated confusion matrix (counts + row-normalized %)."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0,
        vmax=1,
        cbar_kws={"label": "Row Recall"},
        ax=ax,
    )
    ax.set_title(title, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("Actual Label", fontweight="bold")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_multiclass_roc(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
    title: str,
    save_path: Path,
) -> Path:
    """Save One-vs-Rest multiclass ROC curve plot."""
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    colors = ["#d9534f", "#f0ad4e", "#2e8b57", "#337ab7"]

    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    for i, cls in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i % len(colors)], lw=2.2, label=f"{cls} (AUC = {roc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Chance (AUC = 0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.03])
    ax.set_xlabel("False Positive Rate", fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontweight="bold")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def plot_model_comparison(comparison_df: pd.DataFrame, save_path: Path) -> Path:
    """Plot side-by-side comparison of candidate models on validation metrics."""
    plot_cols = ["val_accuracy", "val_f1_macro", "val_f1_weighted", "val_roc_auc_ovr_macro"]
    available_cols = [c for c in plot_cols if c in comparison_df.columns]
    melted = comparison_df.melt(
        id_vars="model_name",
        value_vars=available_cols,
        var_name="Metric",
        value_name="Score",
    )
    label_map = {
        "val_accuracy": "Accuracy",
        "val_f1_macro": "F1 (Macro)",
        "val_f1_weighted": "F1 (Weighted)",
        "val_roc_auc_ovr_macro": "ROC-AUC (OvR Macro)",
    }
    melted["Metric"] = melted["Metric"].map(label_map).fillna(melted["Metric"])

    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=melted, x="model_name", y="Score", hue="Metric", palette="Set2", ax=ax)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Validation Performance Comparison Across Algorithms", fontweight="bold", pad=28)
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=12)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def extract_feature_importances(
    model: Any,
    feature_names: list[str],
    top_n: int = 20,
) -> pd.DataFrame:
    """Extract normalized feature importances from tree-based or linear classifiers."""
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        importances = np.mean(np.abs(coef), axis=0)
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    n = min(len(importances), len(feature_names))
    df_imp = pd.DataFrame(
        {"feature": feature_names[:n], "importance": importances[:n]}
    )
    total = df_imp["importance"].sum()
    if total > 0:
        df_imp["importance"] = df_imp["importance"] / total
    return df_imp.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def plot_feature_importance(
    importance_df: pd.DataFrame,
    title: str,
    save_path: Path,
) -> Path | None:
    """Save horizontal bar chart of top features."""
    if importance_df.empty:
        return None
    df_plot = importance_df.sort_values("importance", ascending=True).copy()
    df_plot["feature_clean"] = (
        df_plot["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "cat:", regex=False)
        .str.replace("bin__", "", regex=False)
    )
    fig, ax = plt.subplots(figsize=(10, max(5, 0.34 * len(df_plot))))
    ax.barh(df_plot["feature_clean"], df_plot["importance"], color="#2b6cb0", alpha=0.9)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Relative Importance")
    ax.set_ylabel("")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def save_json(data: dict[str, Any], path: Path) -> Path:
    """Persist dictionary as pretty-printed JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path
