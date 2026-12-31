"""Automated Exploratory Data Analysis (EDA) report and visualization generator."""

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

from src.features.feature_engineering import add_engineered_features
from src.utils.config import get_path, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]
PALETTE = {
    "Dropout": "#d9534f",
    "Enrolled": "#f0ad4e",
    "Graduate": "#2e8b57",
}

sns.set_theme(style="whitegrid", context="notebook")


def _save_fig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved EDA figure: %s", path.name)


def run_eda(config_path: str | None = None) -> dict[str, Any]:
    """Generate comprehensive EDA plots and statistical summary in reports/eda/."""
    config = load_config(config_path)
    cleaned_csv = get_path(config, "cleaned_csv")
    eda_dir = get_path(config, "eda_dir")
    eda_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cleaned_csv)
    df.columns = [str(c).strip() for c in df.columns]
    df_eng = add_engineered_features(df)

    # 1. Target distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    counts = df["Target"].value_counts().reindex(CLASS_ORDER)
    colors = [PALETTE[c] for c in counts.index]
    bars = axes[0].bar(counts.index, counts.values, color=colors, edgecolor="black", alpha=0.9)
    axes[0].set_title("Student Outcome Class Distribution (Counts)", fontweight="bold")
    axes[0].set_ylabel("Number of Students")
    for bar, val in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 35, f"{val:,}", ha="center", fontweight="bold")

    axes[1].pie(
        counts.values,
        labels=[f"{k}\n({v/len(df)*100:.1f}%)" for k, v in counts.items()],
        colors=colors,
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    axes[1].set_title("Outcome Share (%)", fontweight="bold")
    _save_fig(eda_dir / "01_target_distribution.png")

    # 2. Academic performance by target
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    academic_cols = [
        ("Curricular units 1st sem (approved)", "1st Sem Approved Units"),
        ("Curricular units 2nd sem (approved)", "2nd Sem Approved Units"),
        ("Curricular units 1st sem (grade)", "1st Sem Average Grade (0-20)"),
        ("Curricular units 2nd sem (grade)", "2nd Sem Average Grade (0-20)"),
    ]
    for ax, (col, title) in zip(axes.flatten(), academic_cols):
        sns.boxplot(
            data=df,
            x="Target",
            y=col,
            order=CLASS_ORDER,
            palette=PALETTE,
            hue="Target",
            legend=False,
            ax=ax,
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
    _save_fig(eda_dir / "02_academic_performance_by_target.png")

    # 3. Financial factors vs Target
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fin_cols = [
        ("Tuition fees up to date", {0: "Not Up to Date", 1: "Up to Date"}),
        ("Debtor", {0: "Not Debtor", 1: "Debtor"}),
        ("Scholarship holder", {0: "No Scholarship", 1: "Scholarship"}),
    ]
    for ax, (col, label_map) in zip(axes, fin_cols):
        ct = pd.crosstab(df[col].map(label_map), df["Target"], normalize="index")[CLASS_ORDER] * 100
        ct.plot(
            kind="bar",
            stacked=True,
            color=[PALETTE[c] for c in CLASS_ORDER],
            edgecolor="white",
            ax=ax,
        )
        ax.set_title(f"{col} vs Outcome (%)", fontweight="bold")
        ax.set_ylabel("Percentage (%)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="Outcome", loc="upper right", fontsize=8)
    _save_fig(eda_dir / "03_financial_factors_by_target.png")

    # 4. Demographics vs Target
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sns.histplot(
        data=df,
        x="Age at enrollment",
        hue="Target",
        hue_order=CLASS_ORDER,
        palette=PALETTE,
        kde=True,
        stat="density",
        common_norm=False,
        bins=30,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Age at Enrollment Distribution", fontweight="bold")

    demo_cats = [
        ("Gender", {0: "Female", 1: "Male"}, axes[0, 1]),
        ("Daytime/evening attendance", {0: "Evening", 1: "Daytime"}, axes[1, 0]),
        ("Displaced", {0: "Not Displaced", 1: "Displaced"}, axes[1, 1]),
    ]
    for col, label_map, ax in demo_cats:
        ct = pd.crosstab(df[col].map(label_map), df["Target"], normalize="index")[CLASS_ORDER] * 100
        ct.plot(
            kind="bar",
            stacked=True,
            color=[PALETTE[c] for c in CLASS_ORDER],
            edgecolor="white",
            ax=ax,
        )
        ax.set_title(f"{col} vs Outcome (%)", fontweight="bold")
        ax.set_ylabel("Percentage (%)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
    _save_fig(eda_dir / "04_demographics_by_target.png")

    # 5. Outcome rates by Course code
    course_ct = pd.crosstab(df["Course"], df["Target"], normalize="index")[CLASS_ORDER] * 100
    course_ct = course_ct.sort_values("Dropout", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 7))
    course_ct.plot(
        kind="barh",
        stacked=True,
        color=[PALETTE[c] for c in CLASS_ORDER],
        edgecolor="white",
        ax=ax,
    )
    ax.set_title("Outcome Distribution by Course Code (Sorted by Dropout Rate)", fontweight="bold")
    ax.set_xlabel("Percentage (%)")
    ax.set_ylabel("Course Code")
    ax.legend(title="Outcome", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_fig(eda_dir / "05_course_dropout_rates.png")

    # 6. Macroeconomic indicators
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, col in zip(axes, ["Unemployment rate", "Inflation rate", "GDP"]):
        sns.boxplot(
            data=df,
            x="Target",
            y=col,
            order=CLASS_ORDER,
            palette=PALETTE,
            hue="Target",
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{col} by Outcome", fontweight="bold")
        ax.set_xlabel("")
    _save_fig(eda_dir / "06_macroeconomic_indicators.png")

    # 7. Correlation heatmap (key raw + engineered + ordinal outcome)
    corr_cols = [
        "Admission grade",
        "Previous qualification (grade)",
        "Age at enrollment",
        "Tuition fees up to date",
        "Debtor",
        "Scholarship holder",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "overall_approval_rate",
        "grade_mean",
        "grade_trend",
        "financial_risk_score",
        "Unemployment rate",
        "GDP",
    ]
    corr_df = df_eng[corr_cols].copy()
    corr_df["Outcome_Ordinal"] = df_eng["Target"].map({"Dropout": 0, "Enrolled": 1, "Graduate": 2})
    corr_matrix = corr_df.corr()

    fig, ax = plt.subplots(figsize=(13, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.4,
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (with Ordinal Outcome)", fontweight="bold")
    _save_fig(eda_dir / "07_correlation_heatmap.png")

    # 8. Engineered features distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    eng_plots = [
        ("overall_approval_rate", "Overall Approval Rate"),
        ("grade_mean", "Mean Semester Grade"),
        ("financial_risk_score", "Financial Risk Score (0-2)"),
    ]
    for ax, (col, title) in zip(axes, eng_plots):
        sns.kdeplot(
            data=df_eng,
            x=col,
            hue="Target",
            hue_order=CLASS_ORDER,
            palette=PALETTE,
            common_norm=False,
            fill=True,
            alpha=0.25,
            ax=ax,
        ) if col != "financial_risk_score" else sns.countplot(
            data=df_eng,
            x=col,
            hue="Target",
            hue_order=CLASS_ORDER,
            palette=PALETTE,
            ax=ax,
        )
        ax.set_title(title, fontweight="bold")
    _save_fig(eda_dir / "08_engineered_features_distribution.png")

    # Numeric summary JSON
    target_corrs = (
        corr_matrix["Outcome_Ordinal"]
        .drop("Outcome_Ordinal")
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "class_percentages": {k: round(float(v / len(df) * 100), 2) for k, v in counts.items()},
        "dropout_rate_when_tuition_unpaid_pct": round(
            float((df.loc[df["Tuition fees up to date"] == 0, "Target"] == "Dropout").mean() * 100), 2
        ),
        "dropout_rate_when_tuition_paid_pct": round(
            float((df.loc[df["Tuition fees up to date"] == 1, "Target"] == "Dropout").mean() * 100), 2
        ),
        "mean_age_by_target": {
            k: round(float(df.loc[df["Target"] == k, "Age at enrollment"].mean()), 2)
            for k in CLASS_ORDER
        },
        "mean_2nd_sem_approved_by_target": {
            k: round(float(df.loc[df["Target"] == k, "Curricular units 2nd sem (approved)"].mean()), 2)
            for k in CLASS_ORDER
        },
        "top_correlations_with_ordinal_outcome": {
            str(k): round(float(v), 4) for k, v in target_corrs.head(10).items()
        },
        "figures_generated": sorted(p.name for p in eda_dir.glob("*.png")),
    }
    (eda_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("EDA complete. Saved %d plots and eda_summary.json to %s", len(summary["figures_generated"]), eda_dir)
    return summary


if __name__ == "__main__":
    run_eda()
