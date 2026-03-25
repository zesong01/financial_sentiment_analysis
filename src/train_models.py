"""
Phase 3A: Model Training
Financial News Sentiment Classification

Trains four ML models with hyperparameter tuning via cross-validation:
  1. Multinomial Naive Bayes
  2. SVM — Linear Kernel
  3. SVM — RBF Kernel
  4. Random Forest
  5. MLP Neural Network

Each model is tuned with GridSearchCV (or RandomizedSearchCV for expensive
models), using 5-fold stratified CV on the training set. The best model
from each algorithm is saved to models/.

Outputs:
  - models/{model_name}_best.joblib       (5 trained models)
  - results/metrics/cv_results.csv        (CV scores for all configs)
  - results/metrics/best_params.csv       (best hyperparams per model)
  - results/figures/train_cv_scores.png   (comparison bar chart)

Usage:
  cd src && python train_models.py
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
import joblib

import config

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid", font_scale=1.1)

# ── Cross-validation setup ──
N_FOLDS = 5
SCORING = "f1_macro"  # primary metric (handles class imbalance better than accuracy)
CV = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)


# ═══════════════════════════════════════════════════════════
# Load Data
# ═══════════════════════════════════════════════════════════

def load_features():
    """Load precomputed TF-IDF matrices and labels."""
    X_train = sparse.load_npz(os.path.join(config.PROCESSED_DATA_DIR, "X_train.npz"))
    X_val = sparse.load_npz(os.path.join(config.PROCESSED_DATA_DIR, "X_val.npz"))
    y_train = np.load(os.path.join(config.PROCESSED_DATA_DIR, "y_train.npy"))
    y_val = np.load(os.path.join(config.PROCESSED_DATA_DIR, "y_val.npy"))
    return X_train, X_val, y_train, y_val


# ═══════════════════════════════════════════════════════════
# Model Definitions + Hyperparameter Grids
# ═══════════════════════════════════════════════════════════

def get_model_configs():
    """
    Returns a list of (name, estimator, param_grid, search_type) tuples.

    search_type: 'grid' for GridSearchCV, 'random' for RandomizedSearchCV
    """
    models = []

    # ── 1. Multinomial Naive Bayes ──
    models.append((
        "NaiveBayes",
        MultinomialNB(),
        {
            "alpha": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0],  # Laplace smoothing
            "fit_prior": [True, False],
        },
        "grid",
    ))

    # ── 2. SVM — Linear Kernel ──
    # Using LinearSVC (faster than SVC(kernel='linear') for large feature sets)
    # Wrapped in CalibratedClassifierCV to get predict_proba for ROC curves
    models.append((
        "SVM_Linear",
        CalibratedClassifierCV(
            LinearSVC(max_iter=5000, random_state=config.RANDOM_SEED, dual=True),
            cv=3,
        ),
        {
            "estimator__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
            "estimator__class_weight": [None, "balanced"],
        },
        "grid",
    ))

    # ── 3. SVM — RBF Kernel ──
    models.append((
        "SVM_RBF",
        SVC(
            kernel="rbf",
            random_state=config.RANDOM_SEED,
            probability=True,  # needed for ROC curves
        ),
        {
            "C": [0.1, 1.0, 10.0, 50.0],
            "gamma": ["scale", "auto", 0.01, 0.001],
            "class_weight": [None, "balanced"],
        },
        "grid",
    ))

    # ── 4. Random Forest ──
    models.append((
        "RandomForest",
        RandomForestClassifier(random_state=config.RANDOM_SEED, n_jobs=-1),
        {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 20, 40],
            "min_samples_split": [2, 5],
            "class_weight": [None, "balanced"],
        },
        "grid",
    ))

    # ── 5. MLP Neural Network ──
    models.append((
        "MLP",
        MLPClassifier(
            random_state=config.RANDOM_SEED,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
        ),
        {
            "hidden_layer_sizes": [(128,), (256,), (128, 64), (256, 128)],
            "activation": ["relu"],
            "alpha": [0.0001, 0.001, 0.01],  # L2 regularization
            "learning_rate_init": [0.001, 0.01],
        },
        "random",  # 24 combos × 5-fold = 120 fits; use randomized with n_iter
    ))

    return models


# ═══════════════════════════════════════════════════════════
# Training Loop
# ═══════════════════════════════════════════════════════════

def train_all_models(X_train, y_train):
    """
    Train all models with hyperparameter search.
    Returns dict of {name: (best_estimator, cv_results_df, best_params, best_score)}.
    """
    model_configs = get_model_configs()
    results = {}

    for name, estimator, param_grid, search_type in model_configs:
        print(f"\n{'─' * 55}")
        print(f"Training: {name}")
        print(f"{'─' * 55}")

        t0 = time.time()

        if search_type == "grid":
            search = GridSearchCV(
                estimator,
                param_grid,
                cv=CV,
                scoring=SCORING,
                refit=True,
                n_jobs=-1,
                verbose=0,
                return_train_score=True,
            )
        else:  # randomized
            search = RandomizedSearchCV(
                estimator,
                param_grid,
                n_iter=20,  # sample 20 combos
                cv=CV,
                scoring=SCORING,
                refit=True,
                n_jobs=-1,
                verbose=0,
                random_state=config.RANDOM_SEED,
                return_train_score=True,
            )

        # Fit
        search.fit(X_train, y_train)
        elapsed = time.time() - t0

        # Extract results
        best_score = search.best_score_
        best_params = search.best_params_
        cv_df = pd.DataFrame(search.cv_results_)

        print(f"  Best {SCORING}: {best_score:.4f}")
        print(f"  Best params: {best_params}")
        print(f"  Time: {elapsed:.1f}s")

        # Save model
        model_path = os.path.join(config.MODELS_DIR, f"{name}_best.joblib")
        joblib.dump(search.best_estimator_, model_path)
        print(f"  Saved: {model_path}")

        results[name] = (search.best_estimator_, cv_df, best_params, best_score)

    return results


# ═══════════════════════════════════════════════════════════
# Validation Set Quick Check
# ═══════════════════════════════════════════════════════════

def validate_models(results, X_val, y_val):
    """Quick accuracy + macro F1 on validation set for each model."""
    from sklearn.metrics import accuracy_score, f1_score

    print(f"\n{'─' * 55}")
    print("Validation Set Performance")
    print(f"{'─' * 55}")

    val_scores = []
    for name, (model, _, _, cv_score) in results.items():
        y_pred = model.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred, average="macro")
        val_scores.append({
            "model": name,
            "cv_f1_macro": cv_score,
            "val_accuracy": acc,
            "val_f1_macro": f1,
        })
        print(f"  {name:15s}  CV-F1={cv_score:.4f}  Val-Acc={acc:.4f}  Val-F1={f1:.4f}")

    return pd.DataFrame(val_scores)


# ═══════════════════════════════════════════════════════════
# Visualizations
# ═══════════════════════════════════════════════════════════

def plot_cv_comparison(val_scores_df):
    """Bar chart comparing CV and validation F1 scores across models."""
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(val_scores_df))
    width = 0.35

    bars1 = ax.bar(x - width/2, val_scores_df["cv_f1_macro"], width,
                   label="CV F1 (macro)", color="#3498db", edgecolor="white")
    bars2 = ax.bar(x + width/2, val_scores_df["val_f1_macro"], width,
                   label="Val F1 (macro)", color="#2ecc71", edgecolor="white")

    # Add value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Model")
    ax.set_ylabel("F1 Score (macro)")
    ax.set_title("Cross-Validation vs Validation F1 Scores")
    ax.set_xticks(x)
    ax.set_xticklabels(val_scores_df["model"], rotation=15, ha="right")
    ax.legend()
    ax.set_ylim(0, min(1.0, val_scores_df[["cv_f1_macro", "val_f1_macro"]].max().max() + 0.1))
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "train_cv_scores.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: train_cv_scores.png")


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("PHASE 3A: MODEL TRAINING")
    print("Financial News Sentiment Classification")
    print("=" * 60)

    # Load
    print("\n[1] Loading feature matrices...")
    X_train, X_val, y_train, y_val = load_features()
    print(f"  Train: {X_train.shape}  Val: {X_val.shape}")

    # Train
    print("\n[2] Training all models with hyperparameter tuning...")
    results = train_all_models(X_train, y_train)

    # Validate
    print("\n[3] Validation set evaluation...")
    val_scores_df = validate_models(results, X_val, y_val)

    # Save metrics
    val_scores_df.to_csv(os.path.join(config.METRICS_DIR, "validation_scores.csv"), index=False)

    # Save best params
    params_rows = []
    for name, (_, _, params, score) in results.items():
        row = {"model": name, "cv_f1_macro": score}
        row.update(params)
        params_rows.append(row)
    params_df = pd.DataFrame(params_rows)
    params_df.to_csv(os.path.join(config.METRICS_DIR, "best_params.csv"), index=False)
    print(f"\n  Saved: best_params.csv, validation_scores.csv")

    # Plot
    print("\n[4] Generating comparison plot...")
    plot_cv_comparison(val_scores_df)

    print("\n" + "=" * 60)
    print("PHASE 3A COMPLETE — All models trained and saved!")
    print("=" * 60)
    print("\nSaved models:")
    for name in results:
        print(f"  models/{name}_best.joblib")
    print("\nNext: run evaluate_models.py for full test-set evaluation.")


if __name__ == "__main__":
    main()
