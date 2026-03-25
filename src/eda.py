"""
Exploratory Data Analysis (EDA)
Financial News Sentiment Classification

Generates:
  1. Class distribution bar chart (primary + secondary)
  2. Sentence length distribution by sentiment
  3. Word count distribution by sentiment
  4. Top 20 most frequent words per sentiment class
  5. Agreement-level comparison chart
  6. Summary statistics saved to CSV

All figures saved to results/figures/
"""
import sys
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

import config
from data_loader import load_phrasebank_txt, load_phrasebank_csv

# ── Plot style ──
sns.set_theme(style="whitegrid", font_scale=1.1)
PALETTE = {"negative": "#e74c3c", "neutral": "#3498db", "positive": "#2ecc71"}
FIGSIZE = (10, 6)


def tokenize_simple(text: str) -> list:
    """Simple whitespace + punctuation tokenizer for EDA."""
    return re.findall(r"\b[a-z]+\b", text.lower())


def plot_class_distribution(df: pd.DataFrame, title: str, filename: str):
    """Bar chart of sentiment class distribution with counts and percentages."""
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df["sentiment"].value_counts().reindex(config.LABEL_NAMES)
    total = counts.sum()
    bars = ax.bar(counts.index, counts.values,
                  color=[PALETTE[l] for l in counts.index], edgecolor="white", linewidth=1.2)
    for bar, count in zip(bars, counts.values):
        pct = count / total * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + total * 0.01,
                f"{count}\n({pct:.1f}%)", ha="center", va="bottom", fontweight="bold")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.set_ylim(0, counts.max() * 1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {filename}")


def plot_agreement_comparison(df_50, df_75, df_100):
    """Compare class distributions across agreement levels."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    datasets = [
        (df_50, "≥50% Agreement", f"n={len(df_50)}"),
        (df_75, "≥75% Agreement", f"n={len(df_75)}"),
        (df_100, "100% Agreement", f"n={len(df_100)}"),
    ]
    for ax, (df, title, subtitle) in zip(axes, datasets):
        counts = df["sentiment"].value_counts(normalize=True).reindex(config.LABEL_NAMES) * 100
        bars = ax.bar(counts.index, counts.values,
                      color=[PALETTE[l] for l in counts.index], edgecolor="white")
        for bar, pct in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{pct:.1f}%", ha="center", va="bottom", fontsize=10)
        ax.set_title(f"{title}\n({subtitle})")
        ax.set_ylabel("Percentage (%)" if ax == axes[0] else "")
        ax.set_ylim(0, 80)
    fig.suptitle("Class Distribution Across Annotator Agreement Levels", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "eda_agreement_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: eda_agreement_comparison.png")


def plot_sentence_length_distribution(df: pd.DataFrame):
    """Histogram of sentence character length by sentiment."""
    df = df.copy()
    df["char_length"] = df["sentence"].str.len()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for label in config.LABEL_NAMES:
        subset = df[df["sentiment"] == label]["char_length"]
        ax.hist(subset, bins=50, alpha=0.55, label=label, color=PALETTE[label], edgecolor="white")
    ax.set_xlabel("Sentence Length (characters)")
    ax.set_ylabel("Frequency")
    ax.set_title("Sentence Length Distribution by Sentiment (75% Agreement)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "eda_sentence_length.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: eda_sentence_length.png")


def plot_word_count_distribution(df: pd.DataFrame):
    """Box plot of word counts by sentiment."""
    df = df.copy()
    df["word_count"] = df["sentence"].apply(lambda x: len(x.split()))

    fig, ax = plt.subplots(figsize=(8, 5))
    data_to_plot = [df[df["sentiment"] == l]["word_count"] for l in config.LABEL_NAMES]
    bp = ax.boxplot(data_to_plot, labels=config.LABEL_NAMES, patch_artist=True, notch=True)
    for patch, label in zip(bp["boxes"], config.LABEL_NAMES):
        patch.set_facecolor(PALETTE[label])
        patch.set_alpha(0.7)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Word Count")
    ax.set_title("Word Count Distribution by Sentiment (75% Agreement)")
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "eda_word_count_boxplot.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: eda_word_count_boxplot.png")


def plot_top_words(df: pd.DataFrame, n: int = 20):
    """Horizontal bar charts of top-N most frequent words per sentiment."""
    # Common English stopwords to exclude
    stopwords = set([
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "was", "are", "were", "be", "been",
        "has", "have", "had", "it", "its", "that", "this", "as", "not", "no",
        "will", "would", "can", "could", "should", "may", "might", "do", "does",
        "did", "than", "also", "about", "into", "over", "such", "after", "which",
        "their", "said", "he", "she", "they", "we", "you", "i", "me", "my",
        "your", "his", "her", "our", "them", "up", "out", "if", "more", "when",
        "who", "all", "so", "what", "there", "other", "some", "s", "during",
    ])

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    for ax, label in zip(axes, config.LABEL_NAMES):
        texts = df[df["sentiment"] == label]["sentence"]
        all_words = []
        for text in texts:
            words = tokenize_simple(text)
            all_words.extend([w for w in words if w not in stopwords and len(w) > 2])
        counter = Counter(all_words).most_common(n)
        words, counts = zip(*counter)
        y_pos = range(len(words) - 1, -1, -1)
        ax.barh(y_pos, counts, color=PALETTE[label], edgecolor="white")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(words)
        ax.set_xlabel("Frequency")
        ax.set_title(f"Top {n} Words — {label.capitalize()}")
    fig.suptitle("Most Frequent Words by Sentiment (stopwords removed)", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FIGURES_DIR, "eda_top_words.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: eda_top_words.png")


def compute_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-class summary statistics."""
    df = df.copy()
    df["char_length"] = df["sentence"].str.len()
    df["word_count"] = df["sentence"].apply(lambda x: len(x.split()))

    stats = []
    for label in config.LABEL_NAMES:
        subset = df[df["sentiment"] == label]
        stats.append({
            "sentiment": label,
            "count": len(subset),
            "pct": len(subset) / len(df) * 100,
            "avg_char_length": subset["char_length"].mean(),
            "std_char_length": subset["char_length"].std(),
            "avg_word_count": subset["word_count"].mean(),
            "std_word_count": subset["word_count"].std(),
            "min_word_count": subset["word_count"].min(),
            "max_word_count": subset["word_count"].max(),
        })
    stats_df = pd.DataFrame(stats)
    return stats_df


def main():
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("Financial News Sentiment Classification")
    print("=" * 60)

    # ── Load datasets ──
    print("\n[1] Loading datasets...")
    df_75 = load_phrasebank_txt(config.PRIMARY_DATASET)
    df_100 = load_phrasebank_txt(config.SECONDARY_DATASET)
    df_50 = load_phrasebank_csv(config.FULL_DATASET)
    print(f"  ≥50% agreement: {len(df_50)} sentences")
    print(f"  ≥75% agreement: {len(df_75)} sentences")
    print(f"  100% agreement: {len(df_100)} sentences")

    # ── Check for duplicates ──
    print("\n[2] Checking for duplicates in primary dataset...")
    n_dup = df_75.duplicated(subset=["sentence"]).sum()
    print(f"  Duplicate sentences found: {n_dup}")
    if n_dup > 0:
        df_75 = df_75.drop_duplicates(subset=["sentence"], keep="first")
        print(f"  After dedup: {len(df_75)} sentences")

    # ── Class distribution ──
    print("\n[3] Plotting class distributions...")
    plot_class_distribution(
        df_75,
        "Sentiment Class Distribution (≥75% Agreement)",
        "eda_class_distribution_75.png"
    )
    plot_class_distribution(
        df_100,
        "Sentiment Class Distribution (100% Agreement)",
        "eda_class_distribution_100.png"
    )

    # ── Agreement comparison ──
    print("\n[4] Plotting agreement-level comparison...")
    plot_agreement_comparison(df_50, df_75, df_100)

    # ── Sentence length ──
    print("\n[5] Plotting sentence length distribution...")
    plot_sentence_length_distribution(df_75)

    # ── Word count ──
    print("\n[6] Plotting word count distribution...")
    plot_word_count_distribution(df_75)

    # ── Top words ──
    print("\n[7] Plotting top words per sentiment...")
    plot_top_words(df_75, n=20)

    # ── Summary statistics ──
    print("\n[8] Computing summary statistics...")
    stats_75 = compute_summary_statistics(df_75)
    stats_100 = compute_summary_statistics(df_100)

    print("\n  Primary Dataset (≥75% Agreement):")
    print(stats_75.to_string(index=False))

    print("\n  Secondary Dataset (100% Agreement):")
    print(stats_100.to_string(index=False))

    # Save stats
    stats_75.to_csv(os.path.join(config.METRICS_DIR, "eda_stats_75agree.csv"), index=False)
    stats_100.to_csv(os.path.join(config.METRICS_DIR, "eda_stats_100agree.csv"), index=False)
    print("\n  Saved: eda_stats_75agree.csv, eda_stats_100agree.csv")

    print("\n" + "=" * 60)
    print("EDA COMPLETE — all figures in results/figures/")
    print("=" * 60)


if __name__ == "__main__":
    main()
