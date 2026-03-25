"""
Phase 3B: Model Evaluation
Financial News Sentiment Classification

Evaluates all trained models on the held-out test set and generates
comprehensive report-ready figures and metrics.

Generates:
  1. Per-model confusion matrices (single figure)
  2. Per-model classification reports (precision/recall/F1 per class)
  3. ROC curves (one-vs-rest, all models)
  4. Precision-Recall curves (all models)
  5. Model comparison summary table
  6. Error analysis: commonly misclassified sentences
  7. Learning curves (train size vs score)

Outputs:
  - results/figures/eval_confusion_matrices.png
  - results/figures/eval_roc_curves.png
  - results/figures/eval_precision_recall_curves.png
  - results/figures/eval_model_comparison.png
  - results/figures/eval_learning_curves.png
  - results/metrics/test_classification_reports.csv
  - results/metrics/test_summary.csv
  - results/metrics/error_analysis.csv

Usage:
  cd src && python evaluate_models.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, precision_recall_curve, average_precision_score,
)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import learning_curve, StratifiedKFold
import joblib

import config

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=1.1)
PALETTE = {"negative": "#e74c3c", "neutral": "#3498db", "positive": "#2ecc71"}
COLOR_LIST = ["#e74c3c", "#3498db", "#2ecc71"]

MODEL_NAMES = ["NaiveBayes", "SVM_Linear", "SVM_RBF", "RandomForest", "MLP"]
MODEL_DISPLAY = {
    "NaiveBayes": "Naive Bayes",
    "SVM_Linear": "SVM (Linear)",
    "SVM_RBF": "SVM (RBF)",
    "RandomForest": "Random Forest",
    "MLP": "MLP",
}


# ═══════════════════════════════════════════════════════════
# Load
# ═══════════════════════════════════════════════════════════

def load_test_data():
    X_test = sparse.load_npz(os.path.join(config.PROCESSED_DATA_DIR, "X_test.npz"))
    y_test = np.load(os.path.join(config.PROCESSED_DATA_DIR, "y_test.npy"))
    return X_test, y_test


def load_train_data():
    X_train = sparse.load_npz(os.path.join(config.PROCESSED_DATA_DIR, "X_train.npz"))
    y_train = np.load(os.path.join(config.PROCESSED_DATA_DIR, "y_train.npy"))
    return X_train, y_train


def load_models():
    models = {}
    for name in MODEL_NAMES:
        path = os.path.join(config.MODELS_DIR, f"{name}_best.joblib")
        if os.path.exists(path):
            models[name] = joblib.load(path)
            print(f"  Loaded: {name}")
        else:
            print(f"  WARNING: {path} not found, skipping.")
    return models


# ═══════════════════════════════════════════════════════════
# 1. Confusion Matrices
# ═══════════════════════════════════════════════════════════

def plot_confusion_matrices(models, X_test, y_test):
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    if n == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=config.LABEL_NAMES)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        acc = accuracy_score(y_test, y_pred)
        ax.set_title(f"{MODEL_DISPLAY[name]}\n(Acc: {acc:.3f})")

    fig.suptitle("Confusion Matrices — Test Set", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "eval_confusion_matrices.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: eval_confusion_matrices.png")


# ═══════════════════════════════════════════════════════════
# 2. Classification Reports
# ═══════════════════════════════════════════════════════════

def generate_classification_reports(models, X_test, y_test):
    all_reports = []

    for name, model in models.items():
        y_pred = model.predict(X_test)
        report = classification_report(
            y_test, y_pred,
            target_names=config.LABEL_NAMES,
            output_dict=True,
        )
        for label in config.LABEL_NAMES + ["macro avg", "weighted avg"]:
            row = {"model": MODEL_DISPLAY[name], "class": label}
            row.update(report[label])
            all_reports.append(row)

    reports_df = pd.DataFrame(all_reports)
    reports_df.to_csv(os.path.join(config.METRICS_DIR, "test_classification_reports.csv"),
                      index=False)
    print("  Saved: test_classification_reports.csv")
    return reports_df


# ═══════════════════════════════════════════════════════════
# 3. ROC Curves (One-vs-Rest)
# ═══════════════════════════════════════════════════════════

def plot_roc_curves(models, X_test, y_test):
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    n_classes = 3

    fig, axes = plt.subplots(1, n_classes, figsize=(18, 5))
    model_colors = plt.cm.Set1(np.linspace(0, 1, len(models)))

    for class_idx, (label, ax) in enumerate(zip(config.LABEL_NAMES, axes)):
        for (name, model), color in zip(models.items(), model_colors):
            try:
                if hasattr(model, "predict_proba"):
                    y_score = model.predict_proba(X_test)[:, class_idx]
                elif hasattr(model, "decision_function"):
                    y_score = model.decision_function(X_test)
                    if y_score.ndim > 1:
                        y_score = y_score[:, class_idx]
                else:
                    continue

                fpr, tpr, _ = roc_curve(y_test_bin[:, class_idx], y_score)
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, color=color, lw=2,
                        label=f"{MODEL_DISPLAY[name]} (AUC={roc_auc:.3f})")
            except Exception:
                continue

        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC — {label.capitalize()}")
        ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("ROC Curves (One-vs-Rest) — Test Set", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "eval_roc_curves.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: eval_roc_curves.png")


# ═══════════════════════════════════════════════════════════
# 4. Precision-Recall Curves
# ═══════════════════════════════════════════════════════════

def plot_pr_curves(models, X_test, y_test):
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    n_classes = 3

    fig, axes = plt.subplots(1, n_classes, figsize=(18, 5))
    model_colors = plt.cm.Set1(np.linspace(0, 1, len(models)))

    for class_idx, (label, ax) in enumerate(zip(config.LABEL_NAMES, axes)):
        for (name, model), color in zip(models.items(), model_colors):
            try:
                if hasattr(model, "predict_proba"):
                    y_score = model.predict_proba(X_test)[:, class_idx]
                elif hasattr(model, "decision_function"):
                    y_score = model.decision_function(X_test)
                    if y_score.ndim > 1:
                        y_score = y_score[:, class_idx]
                else:
                    continue

                prec, rec, _ = precision_recall_curve(y_test_bin[:, class_idx], y_score)
                ap = average_precision_score(y_test_bin[:, class_idx], y_score)
                ax.plot(rec, prec, color=color, lw=2,
                        label=f"{MODEL_DISPLAY[name]} (AP={ap:.3f})")
            except Exception:
                continue

        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"PR — {label.capitalize()}")
        ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("Precision-Recall Curves (One-vs-Rest) — Test Set", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "eval_precision_recall_curves.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: eval_precision_recall_curves.png")


# ═══════════════════════════════════════════════════════════
# 5. Model Comparison Summary
# ═══════════════════════════════════════════════════════════

def generate_summary_table(models, X_test, y_test):
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        rows.append({
            "Model": MODEL_DISPLAY[name],
            "Accuracy": accuracy_score(y_test, y_pred),
            "F1 (macro)": f1_score(y_test, y_pred, average="macro"),
            "F1 (weighted)": f1_score(y_test, y_pred, average="weighted"),
            "Precision (macro)": precision_score(y_test, y_pred, average="macro"),
            "Recall (macro)": recall_score(y_test, y_pred, average="macro"),
        })

    summary_df = pd.DataFrame(rows).sort_values("F1 (macro)", ascending=False)
    summary_df.to_csv(os.path.join(config.METRICS_DIR, "test_summary.csv"), index=False)

    # Print nicely
    print("\n  Test Set Performance Summary:")
    print("  " + "─" * 80)
    print(summary_df.to_string(index=False, float_format="%.4f"))
    print("  " + "─" * 80)

    # Bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics = ["Accuracy", "F1 (macro)", "Precision (macro)", "Recall (macro)"]
    x = np.arange(len(summary_df))
    width = 0.2
    colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6"]

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        bars = ax.bar(x + i * width, summary_df[metric], width,
                      label=metric, color=color, edgecolor="white")

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(summary_df["Model"], rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — Test Set Metrics")
    ax.legend(loc="lower right")
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "eval_model_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: eval_model_comparison.png, test_summary.csv")

    return summary_df


# ═══════════════════════════════════════════════════════════
# 6. Error Analysis
# ═══════════════════════════════════════════════════════════

def error_analysis(models, X_test, y_test, n_examples=10):
    """Identify sentences that most models get wrong."""
    test_df = pd.read_csv(config.TEST_FILE)

    # Collect predictions from all models
    pred_cols = {}
    for name, model in models.items():
        pred_cols[name] = model.predict(X_test)

    # Count how many models got each sample wrong
    n_models = len(models)
    wrong_counts = np.zeros(len(y_test), dtype=int)
    for name, preds in pred_cols.items():
        wrong_counts += (preds != y_test).astype(int)

    # Most confused samples (wrong by majority of models)
    hardest_idx = np.argsort(wrong_counts)[::-1]

    error_rows = []
    for idx in hardest_idx[:30]:
        row = {
            "sentence": test_df.iloc[idx]["sentence"][:150],
            "true_label": config.LABEL_NAMES[y_test[idx]],
            "n_models_wrong": wrong_counts[idx],
        }
        for name, preds in pred_cols.items():
            row[f"pred_{name}"] = config.LABEL_NAMES[preds[idx]]
        error_rows.append(row)

    error_df = pd.DataFrame(error_rows)
    error_df.to_csv(os.path.join(config.METRICS_DIR, "error_analysis.csv"), index=False)
    print(f"  Saved: error_analysis.csv ({len(error_df)} hardest samples)")
    return error_df


# ═══════════════════════════════════════════════════════════
# 7. Learning Curves
# ═══════════════════════════════════════════════════════════

def plot_learning_curves(X_train, y_train):
    """
    Learning curves for a subset of models (NB + SVM_Linear + RF).
    Shows how performance changes with training set size.
    MLP and SVM_RBF are omitted to save computation time.
    """
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.svm import LinearSVC
    from sklearn.ensemble import RandomForestClassifier

    lc_models = [
        ("Naive Bayes", MultinomialNB(alpha=0.1)),
        ("SVM (Linear)", LinearSVC(C=1.0, max_iter=5000, random_state=config.RANDOM_SEED, dual=True)),
        ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=config.RANDOM_SEED, n_jobs=-1)),
    ]

    train_sizes = np.linspace(0.1, 1.0, 8)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (name, model) in zip(axes, lc_models):
        sizes, train_scores, val_scores = learning_curve(
            model, X_train, y_train,
            train_sizes=train_sizes,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
        )
        train_mean = train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        val_mean = val_scores.mean(axis=1)
        val_std = val_scores.std(axis=1)

        ax.fill_between(sizes, train_mean - train_std, train_mean + train_std,
                        alpha=0.15, color="#3498db")
        ax.fill_between(sizes, val_mean - val_std, val_mean + val_std,
                        alpha=0.15, color="#e74c3c")
        ax.plot(sizes, train_mean, "o-", color="#3498db", label="Train")
        ax.plot(sizes, val_mean, "o-", color="#e74c3c", label="Validation")

        ax.set_xlabel("Training Set Size")
        ax.set_ylabel("F1 Score (macro)")
        ax.set_title(f"Learning Curve — {name}")
        ax.legend(loc="lower right")
        ax.set_ylim(0, 1.0)

    fig.suptitle("Learning Curves (F1 Macro)", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "eval_learning_curves.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: eval_learning_curves.png")


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("PHASE 3B: MODEL EVALUATION")
    print("Financial News Sentiment Classification")
    print("=" * 60)

    # Load
    print("\n[1] Loading test data and trained models...")
    X_test, y_test = load_test_data()
    models = load_models()
    print(f"  Test set: {X_test.shape}")

    # Confusion matrices
    print("\n[2] Generating confusion matrices...")
    plot_confusion_matrices(models, X_test, y_test)

    # Classification reports
    print("\n[3] Generating classification reports...")
    reports_df = generate_classification_reports(models, X_test, y_test)

    # ROC curves
    print("\n[4] Generating ROC curves...")
    plot_roc_curves(models, X_test, y_test)

    # Precision-Recall curves
    print("\n[5] Generating Precision-Recall curves...")
    plot_pr_curves(models, X_test, y_test)

    # Summary table
    print("\n[6] Generating model comparison summary...")
    summary_df = generate_summary_table(models, X_test, y_test)

    # Error analysis
    print("\n[7] Performing error analysis...")
    error_df = error_analysis(models, X_test, y_test)

    # Learning curves
    print("\n[8] Generating learning curves (may take 1-2 min)...")
    X_train, y_train = load_train_data()
    plot_learning_curves(X_train, y_train)

    print("\n" + "=" * 60)
    print("PHASE 3B COMPLETE — Full evaluation done!")
    print("=" * 60)
    print("\nAll outputs in results/figures/ and results/metrics/")


if __name__ == "__main__":
    main()
