"""
Phase 2: Feature Engineering
Financial News Sentiment Classification

This script:
  1. Loads the preprocessed train/val/test splits
  2. Fits TF-IDF vectorizers with different n-gram configurations
  3. Compares vocabulary sizes and sparsity across configs
  4. Performs chi-squared feature importance analysis
  5. Generates PCA and t-SNE visualizations of the TF-IDF feature space
  6. Saves the chosen TF-IDF vectorizer and transformed matrices

Outputs:
  - models/tfidf_vectorizer.joblib            (fitted vectorizer)
  - data/processed/X_train.npz, X_val.npz, X_test.npz  (sparse matrices)
  - data/processed/y_train.npy, y_val.npy, y_test.npy   (label arrays)
  - results/figures/feat_*.png                 (visualizations)
  - results/metrics/feature_engineering_summary.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE
import joblib

import config

sns.set_theme(style="whitegrid", font_scale=1.1)
PALETTE = {"negative": "#e74c3c", "neutral": "#3498db", "positive": "#2ecc71"}
COLOR_LIST = ["#e74c3c", "#3498db", "#2ecc71"]


# ═══════════════════════════════════════════════════════════
# 1. Load Data
# ═══════════════════════════════════════════════════════════

def load_splits():
    """Load train/val/test CSVs and return texts + encoded labels."""
    train = pd.read_csv(config.TRAIN_FILE)
    val = pd.read_csv(config.VAL_FILE)
    test = pd.read_csv(config.TEST_FILE)

    X_train_text = train["sentence_clean"].fillna("").values
    X_val_text = val["sentence_clean"].fillna("").values
    X_test_text = test["sentence_clean"].fillna("").values

    y_train = train["sentiment"].map(config.LABEL_MAP).values
    y_val = val["sentiment"].map(config.LABEL_MAP).values
    y_test = test["sentiment"].map(config.LABEL_MAP).values

    return X_train_text, X_val_text, X_test_text, y_train, y_val, y_test


# ═══════════════════════════════════════════════════════════
# 2. TF-IDF N-gram Comparison
# ═══════════════════════════════════════════════════════════

def compare_ngram_configs(X_train_text, y_train):
    """
    Fit TF-IDF with different n-gram ranges and compare:
    - Vocabulary size
    - Average document sparsity
    - Top chi-squared features per class
    """
    configs = [
        {"name": "Unigram (1,1)", "ngram_range": (1, 1)},
        {"name": "Bigram (1,2)", "ngram_range": (1, 2)},
        {"name": "Trigram (1,3)", "ngram_range": (1, 3)},
    ]

    results = []
    for cfg in configs:
        vec = TfidfVectorizer(
            ngram_range=cfg["ngram_range"],
            max_features=None,       # no limit for comparison
            min_df=2,                # must appear in >= 2 docs
            max_df=0.95,             # ignore terms in > 95% of docs
            sublinear_tf=True,       # apply log normalization to tf
        )
        X = vec.fit_transform(X_train_text)
        sparsity = 1.0 - X.nnz / (X.shape[0] * X.shape[1])

        results.append({
            "config": cfg["name"],
            "ngram_range": str(cfg["ngram_range"]),
            "vocab_size": len(vec.vocabulary_),
            "sparsity": sparsity,
            "matrix_shape": X.shape,
        })
        print(f"  {cfg['name']:20s}  vocab={len(vec.vocabulary_):>6,}  "
              f"sparsity={sparsity:.4f}  shape={X.shape}")

    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════
# 3. Fit Final TF-IDF Vectorizer
# ═══════════════════════════════════════════════════════════

def fit_tfidf(X_train_text, max_features=10000, ngram_range=(1, 2)):
    """
    Fit the production TF-IDF vectorizer on training data.

    Using (1,2) bigrams as the default — captures phrases like
    "net sales", "operating profit", "year-on-year" which are
    highly informative for financial sentiment.

    Parameters
    ----------
    max_features : int
        Cap vocabulary to top N features by tf-idf score.
    ngram_range : tuple
        (min_n, max_n) for n-gram extraction.

    Returns
    -------
    vectorizer : TfidfVectorizer (fitted)
    X_train : sparse matrix
    """
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        dtype=np.float64,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    return vectorizer, X_train


# ═══════════════════════════════════════════════════════════
# 4. Chi-Squared Feature Importance
# ═══════════════════════════════════════════════════════════

def analyze_chi2_features(vectorizer, X_train, y_train, top_n=15):
    """
    Compute chi-squared statistics between each feature and the target.
    Returns top_n features per class and generates a visualization.

    Measures whether occurrence of token is independent from label
        High χ² → token appears in one class much more than expected by chance
        Example: if “net income” appears mostly in positive articles => high χ² for positive
        If term equally common in all classes => low χ²
    """
    chi2_scores, p_values = chi2(X_train, y_train)
    feature_names = vectorizer.get_feature_names_out()

    # Overall top features
    top_idx = chi2_scores.argsort()[::-1][:50]
    top_features_df = pd.DataFrame({
        "feature": feature_names[top_idx],
        "chi2_score": chi2_scores[top_idx],
        "p_value": p_values[top_idx],
    })

    # Per-class analysis: which features correlate most with each class
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    per_class_results = {}

    for class_idx, (label, ax) in enumerate(zip(config.LABEL_NAMES, axes)):
        # Binary: this class vs rest
        y_binary = (y_train == class_idx).astype(int)
        scores, _ = chi2(X_train, y_binary)
        top = scores.argsort()[::-1][:top_n]
        names = feature_names[top]
        vals = scores[top]

        per_class_results[label] = list(zip(names, vals))

        y_pos = range(len(names) - 1, -1, -1)
        ax.barh(y_pos, vals, color=PALETTE[label], edgecolor="white")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names)
        ax.set_xlabel("Chi² Score")
        ax.set_title(f"Top {top_n} Features — {label.capitalize()}")

    fig.suptitle("Chi-Squared Feature Importance by Sentiment Class", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "feat_chi2_top_features.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: feat_chi2_top_features.png")

    return top_features_df, per_class_results


# ═══════════════════════════════════════════════════════════
# 5. Dimensionality Reduction Visualizations
# ═══════════════════════════════════════════════════════════

def plot_pca_variance(X_train):
    """Plot cumulative explained variance ratio from PCA."""
    # Use TruncatedSVD for sparse matrices (equivalent to PCA on centered data)
    n_components = min(100, X_train.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=config.RANDOM_SEED)
    svd.fit(X_train)
    """
    svd.fit():
    Learns singular vectors and singular values from X_train (TF-IDF sparse matrix)
    Decomposes X_train into low-rank approximation (U Σ Vᵀ) with n_components dimensions
    For sparse text data, this is the PCA-like method (TruncatedSVD is often called “latent semantic analysis” in NLP)
    """

    cumulative_var = np.cumsum(svd.explained_variance_ratio_) * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(1, n_components + 1), cumulative_var, "b-", linewidth=2)
    ax.fill_between(range(1, n_components + 1), cumulative_var, alpha=0.15)

    # Mark key thresholds
    for threshold in [50, 75, 90]:
        n_needed = np.searchsorted(cumulative_var, threshold) + 1
        if n_needed <= n_components:
            ax.axhline(y=threshold, color="gray", linestyle="--", alpha=0.5)
            ax.axvline(x=n_needed, color="gray", linestyle="--", alpha=0.5)
            ax.annotate(f"{threshold}% → {n_needed} components",
                       xy=(n_needed, threshold), fontsize=9,
                       xytext=(n_needed + 5, threshold - 3))

    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title("PCA: Cumulative Explained Variance (TF-IDF Features)")
    ax.set_xlim(1, n_components)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "feat_pca_variance.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: feat_pca_variance.png")


def plot_pca_2d(X_train, y_train):
    """2D PCA scatter plot of training data colored by sentiment."""
    svd = TruncatedSVD(n_components=2, random_state=config.RANDOM_SEED)
    X_2d = svd.fit_transform(X_train)

    fig, ax = plt.subplots(figsize=(10, 7))
    for class_idx, label in enumerate(config.LABEL_NAMES):
        mask = y_train == class_idx
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=PALETTE[label], label=label, alpha=0.4, s=15, edgecolors="none")
    ax.set_xlabel(f"PC1 ({svd.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({svd.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("PCA 2D Projection of TF-IDF Features")
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "feat_pca_2d.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: feat_pca_2d.png")


def plot_tsne_2d(X_train, y_train):
    """2D t-SNE scatter plot of training data colored by sentiment."""
    print("  Running t-SNE (this may take ~30s)...")
    # First reduce to 50 dims with SVD for speed
    svd = TruncatedSVD(n_components=50, random_state=config.RANDOM_SEED)
    X_50d = svd.fit_transform(X_train)

    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        random_state=config.RANDOM_SEED,
        max_iter=1000,
    )
    X_2d = tsne.fit_transform(X_50d)

    fig, ax = plt.subplots(figsize=(10, 7))
    for class_idx, label in enumerate(config.LABEL_NAMES):
        mask = y_train == class_idx
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=PALETTE[label], label=label, alpha=0.4, s=15, edgecolors="none")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("t-SNE 2D Projection of TF-IDF Features")
    ax.legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "feat_tsne_2d.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: feat_tsne_2d.png")


# ═══════════════════════════════════════════════════════════
# 6. Save Artifacts
# ═══════════════════════════════════════════════════════════

def save_artifacts(vectorizer, X_train, X_val, X_test, y_train, y_val, y_test):
    """Save vectorizer, feature matrices, and label arrays."""
    # Vectorizer
    vec_path = os.path.join(config.MODELS_DIR, "tfidf_vectorizer.joblib")
    joblib.dump(vectorizer, vec_path)
    print(f"  Saved vectorizer: {vec_path}")

    # Sparse matrices
    for name, mat in [("X_train", X_train), ("X_val", X_val), ("X_test", X_test)]:
        path = os.path.join(config.PROCESSED_DATA_DIR, f"{name}.npz")
        sparse.save_npz(path, mat)
        print(f"  Saved: {path}")

    # Label arrays
    for name, arr in [("y_train", y_train), ("y_val", y_val), ("y_test", y_test)]:
        path = os.path.join(config.PROCESSED_DATA_DIR, f"{name}.npy")
        np.save(path, arr)
        print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("PHASE 2: FEATURE ENGINEERING")
    print("Financial News Sentiment Classification")
    print("=" * 60)

    # ── Load data ──
    print("\n[1] Loading preprocessed splits...")
    X_train_text, X_val_text, X_test_text, y_train, y_val, y_test = load_splits()
    print(f"  Train: {len(X_train_text)}  Val: {len(X_val_text)}  Test: {len(X_test_text)}")

    # ── N-gram comparison ──
    print("\n[2] Comparing TF-IDF n-gram configurations...")
    ngram_df = compare_ngram_configs(X_train_text, y_train)

    # ── Plot n-gram comparison ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax1, ax2 = axes
    bars = ax1.bar(ngram_df["config"], ngram_df["vocab_size"],
                   color=["#3498db", "#2ecc71", "#e67e22"], edgecolor="white")
    for bar, val in zip(bars, ngram_df["vocab_size"]):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                 f"{val:,}", ha="center", fontweight="bold")
    ax1.set_ylabel("Vocabulary Size")
    ax1.set_title("Vocabulary Size by N-gram Range")

    bars2 = ax2.bar(ngram_df["config"], ngram_df["sparsity"] * 100,
                    color=["#3498db", "#2ecc71", "#e67e22"], edgecolor="white")
    for bar, val in zip(bars2, ngram_df["sparsity"] * 100):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f"{val:.2f}%", ha="center", fontweight="bold")
    ax2.set_ylabel("Sparsity (%)")
    ax2.set_title("Matrix Sparsity by N-gram Range")
    ax2.set_ylim(95, 100)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "feat_ngram_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: feat_ngram_comparison.png")

    # ── Fit final vectorizer ──
    print("\n[3] Fitting final TF-IDF vectorizer (unigram+bigram, max 10k features)...")
    vectorizer, X_train = fit_tfidf(X_train_text, max_features=10000, ngram_range=(1, 2))
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)
    print(f"  Final feature matrix shape: {X_train.shape}")
    print(f"  Vocabulary size: {len(vectorizer.vocabulary_):,}")

    # ── Chi-squared analysis ──
    print("\n[4] Chi-squared feature importance analysis...")
    top_features_df, per_class = analyze_chi2_features(vectorizer, X_train, y_train)
    print("\n  Top 10 overall chi² features:")
    print(top_features_df.head(10).to_string(index=False))

    # ── PCA variance plot ──
    print("\n[5] PCA explained variance analysis...")
    plot_pca_variance(X_train)

    # ── PCA 2D ──
    print("\n[6] PCA 2D visualization...")
    plot_pca_2d(X_train, y_train)

    # ── t-SNE ──
    print("\n[7] t-SNE 2D visualization...")
    plot_tsne_2d(X_train, y_train)

    # ── Save everything ──
    print("\n[8] Saving artifacts...")
    save_artifacts(vectorizer, X_train, X_val, X_test, y_train, y_val, y_test)

    # ── Summary report ──
    summary = {
        "setting": [
            "N-gram range", "Max features", "Min DF", "Max DF",
            "Sublinear TF", "Final vocab size",
            "Train shape", "Val shape", "Test shape",
            "Train sparsity",
        ],
        "value": [
            "(1, 2)", "10,000", "2", "0.95",
            "True", f"{len(vectorizer.vocabulary_):,}",
            str(X_train.shape), str(X_val.shape), str(X_test.shape),
            f"{1.0 - X_train.nnz / (X_train.shape[0] * X_train.shape[1]):.4f}",
        ],
    }
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(config.METRICS_DIR, "feature_engineering_summary.csv"),
                      index=False)

    # Save ngram comparison too
    ngram_df.to_csv(os.path.join(config.METRICS_DIR, "ngram_comparison.csv"), index=False)

    # Save chi2 top features
    top_features_df.to_csv(os.path.join(config.METRICS_DIR, "chi2_top_features.csv"),
                           index=False)

    print("\n" + "=" * 60)
    print("PHASE 2 COMPLETE — Feature engineering done!")
    print("=" * 60)
    print("\nKey files produced:")
    print("  models/tfidf_vectorizer.joblib")
    print("  data/processed/X_train.npz, X_val.npz, X_test.npz")
    print("  data/processed/y_train.npy, y_val.npy, y_test.npy")
    print("  results/figures/feat_*.png")
    print("  results/metrics/feature_engineering_summary.csv")


if __name__ == "__main__":
    main()
