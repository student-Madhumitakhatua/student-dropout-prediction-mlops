"""Generate clean, valid Jupyter notebooks matching the modular src/ pipeline."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NOTEBOOKS_DIR = Path(__file__).resolve().parents[2] / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def save_nb(filename: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    path = NOTEBOOKS_DIR / filename
    with path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Created {path}")


def main() -> None:
    # 01_EDA.ipynb
    save_nb(
        "01_EDA.ipynb",
        [
            md("# 01 — Exploratory Data Analysis (UCI Dataset #697)\n\n"
               "Real dataset: **Predict Students' Dropout and Academic Success** (4,424 students, 36 features, 3-class target)."),
            code("import sys, json\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport matplotlib.image as mpimg\n\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(ROOT))\n\ndf = pd.read_csv(ROOT / 'data/processed/student_dropout_cleaned.csv')\nprint('Shape:', df.shape)\ndf.head()"),
            md("## Class Distribution & Data Quality Check"),
            code("print('Total missing values:', df.isna().sum().sum())\nprint('Total duplicates:', df.duplicated().sum())\ndisplay(df['Target'].value_counts().to_frame('count').assign(pct=lambda d: (d['count']/len(df)*100).round(2)))"),
            md("## Run Automated EDA Generator & Inspect Summary"),
            code("from src.data.eda import run_eda\nsummary = run_eda()\nprint(json.dumps(summary, indent=2))"),
            md("## Display Key Generated EDA Plots"),
            code("eda_dir = ROOT / 'reports/eda'\nfor fname in ['01_target_distribution.png', '02_academic_performance_by_target.png', '03_financial_factors_by_target.png', '07_correlation_heatmap.png']:\n    img = mpimg.imread(eda_dir / fname)\n    plt.figure(figsize=(11, 5.5))\n    plt.imshow(img); plt.axis('off'); plt.title(fname)\n    plt.show()"),
        ],
    )

    # 02_Preprocessing.ipynb
    save_nb(
        "02_Preprocessing.ipynb",
        [
            md("# 02 — Feature Engineering & Leakage-Free Preprocessing\n\n"
               "Applies stateless row-level feature engineering (`StudentFeatureEngineer`), stratified 70/15/15 splitting, and fits `ColumnTransformer` strictly on the training split."),
            code("import sys, json\nfrom pathlib import Path\nimport pandas as pd\n\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(ROOT))\n\nfrom src.data.preprocessing import run_preprocessing, build_preprocessor, get_feature_names, load_splits\nfrom src.features.feature_engineering import ENGINEERED_FEATURES, add_engineered_features"),
            md("## Execute Stratified Split & Preprocessing Pipeline"),
            code("prep_summary = run_preprocessing()\nprint(json.dumps(prep_summary, indent=2))"),
            md("## Inspect Engineered Features"),
            code("train_df, val_df, test_df = load_splits()\neng_sample = add_engineered_features(train_df.drop(columns=['Target']).head(5))\ndisplay(eng_sample[ENGINEERED_FEATURES])"),
            md("## Verify Zero Leakage & Transformed Feature Matrix"),
            code("prep = build_preprocessor(add_engineered=True, scale_numeric=True)\nX_train_t = prep.fit_transform(train_df.drop(columns=['Target']))\nX_val_t = prep.transform(val_df.drop(columns=['Target']))\nprint('Train matrix:', X_train_t.shape, '| Val matrix:', X_val_t.shape)\nprint('First 15 transformed feature names:', get_feature_names(prep)[:15])"),
        ],
    )

    # 03_Model_Training.ipynb
    save_nb(
        "03_Model_Training.ipynb",
        [
            md("# 03 — Model Training, Hyperparameter Tuning & MLflow Tracking\n\n"
               "Compares Logistic Regression, Decision Tree, Random Forest, XGBoost, and SVM using Stratified 5-Fold CV, `RandomizedSearchCV`, feature selection comparison, and MLflow Model Registry."),
            code("import sys, json\nfrom pathlib import Path\nimport pandas as pd\n\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(ROOT))\n\nfrom src.models.train import run_training"),
            md("## Load Latest Training Comparison (or Run Full Training)"),
            code("comp_path = ROOT / 'reports/evaluation/model_comparison.csv'\nif not comp_path.exists():\n    run_training()\ncomp_df = pd.read_csv(comp_path)\ndisplay(comp_df)"),
            md("## Feature Selection Experiment Summary"),
            code("fs_path = ROOT / 'reports/evaluation/feature_selection_report.json'\nprint(fs_path.read_text(encoding='utf-8'))"),
        ],
    )

    # 04_Model_Evaluation.ipynb
    save_nb(
        "04_Model_Evaluation.ipynb",
        [
            md("# 04 — Final Model Evaluation & Error Analysis\n\n"
               "Evaluates the winning model on the untouched hold-out test split (15% stratified), inspects confusion matrix, ROC curves, feature importance, and selection rationale."),
            code("import json\nfrom pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport matplotlib.image as mpimg\n\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\neval_dir = ROOT / 'reports/evaluation'\nmeta = json.loads((eval_dir / 'best_model_evaluation.json').read_text(encoding='utf-8'))\nprint(meta['selection_rationale'])"),
            md("## Hold-Out Test Metrics"),
            code("tm = meta['test_metrics']\nfor k in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'f1_weighted', 'roc_auc_ovr_macro']:\n    print(f'{k:22s}: {tm[k]:.4f}')\ndisplay(pd.DataFrame.from_dict(tm['per_class'], orient='index'))"),
            md("## Diagnostic Visualizations"),
            code("for fname in ['model_comparison.png', 'best_model_confusion_matrix.png', 'best_model_roc_curves.png', 'feature_importance.png']:\n    fpath = eval_dir / fname\n    if fpath.exists():\n        plt.figure(figsize=(10, 5.5))\n        plt.imshow(mpimg.imread(fpath)); plt.axis('off'); plt.title(fname)\n        plt.show()"),
        ],
    )


if __name__ == "__main__":
    main()
