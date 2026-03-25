"""
Data Splitting & Preprocessing
Financial News Sentiment Classification

Loads raw data, applies preprocessing, creates stratified 70/15/15 splits,
and saves processed CSV files for both primary (75%) and secondary (100%) datasets.

Outputs:
  data/processed/train.csv, val.csv, test.csv          (75% agreement)
  data/processed/train_allagree.csv, val_allagree.csv, test_allagree.csv  (100%)
"""
import sys
import os

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

import config
from data_loader import load_phrasebank_txt
from preprocessing import get_default_preprocessor


def stratified_split(df: pd.DataFrame, seed: int = 42):
    """
    Split DataFrame into train/val/test with stratification on 'sentiment'.

    Ratios: 70% train, 15% val, 15% test
    """
    # First split: 70% train, 30% temp
    train_df, temp_df = train_test_split(
        df,
        test_size=(config.VAL_RATIO + config.TEST_RATIO),
        random_state=seed,
        stratify=df["sentiment"],
    )
    # Second split: 50/50 of temp → 15% val, 15% test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=seed,
        stratify=temp_df["sentiment"],
    )
    return train_df, val_df, test_df


def process_and_split(
    filepath: str,
    train_path: str,
    val_path: str,
    test_path: str,
    dataset_name: str,
):
    """Load, deduplicate, preprocess, split, and save a dataset."""
    print(f"\n{'─' * 50}")
    print(f"Processing: {dataset_name}")
    print(f"{'─' * 50}")

    # Load
    df = load_phrasebank_txt(filepath)
    print(f"  Loaded: {len(df)} sentences")

    # Deduplicate
    n_before = len(df)
    df = df.drop_duplicates(subset=["sentence"], keep="first").reset_index(drop=True)
    n_after = len(df)
    if n_before != n_after:
        print(f"  Removed {n_before - n_after} duplicate sentences → {n_after} remaining")

    # Preprocess
    print("  Preprocessing text...")
    preprocessor = get_default_preprocessor()
    df["sentence_clean"] = preprocessor.transform_batch(df["sentence"])

    # Remove any rows where cleaning resulted in empty text
    empty_mask = df["sentence_clean"].str.strip() == ""
    if empty_mask.sum() > 0:
        print(f"  Removing {empty_mask.sum()} empty-after-cleaning rows")
        df = df[~empty_mask].reset_index(drop=True)

    # Split
    print("  Creating stratified splits (70/15/15)...")
    train_df, val_df, test_df = stratified_split(df, seed=config.RANDOM_SEED)

    # Report
    for name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        dist = split_df["sentiment"].value_counts()
        print(f"    {name:5s}: {len(split_df):5d}  "
              f"(neg={dist.get('negative', 0)}, "
              f"neu={dist.get('neutral', 0)}, "
              f"pos={dist.get('positive', 0)})")

    # Save
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"  Saved to: {os.path.dirname(train_path)}/")


def main():
    print("=" * 60)
    print("DATA PREPROCESSING & SPLITTING")
    print("Financial News Sentiment Classification")
    print("=" * 60)

    # ── Primary dataset (≥75% agreement) ──
    process_and_split(
        filepath=config.PRIMARY_DATASET,
        train_path=config.TRAIN_FILE,
        val_path=config.VAL_FILE,
        test_path=config.TEST_FILE,
        dataset_name="Primary Dataset (≥75% Agreement)",
    )

    # ── Secondary dataset (100% agreement) ──
    process_and_split(
        filepath=config.SECONDARY_DATASET,
        train_path=config.SECONDARY_TRAIN_FILE,
        val_path=config.SECONDARY_VAL_FILE,
        test_path=config.SECONDARY_TEST_FILE,
        dataset_name="Secondary Dataset (100% Agreement)",
    )

    # ── Quick sanity check: show sample preprocessed sentences ──
    print(f"\n{'─' * 50}")
    print("Sample preprocessed sentences (train, 75%):")
    print(f"{'─' * 50}")
    train = pd.read_csv(config.TRAIN_FILE)
    for _, row in train.sample(5, random_state=config.RANDOM_SEED).iterrows():
        print(f"  [{row['sentiment']:8s}] {row['sentence_clean'][:100]}...")

    print("\n" + "=" * 60)
    print("PREPROCESSING & SPLITTING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
