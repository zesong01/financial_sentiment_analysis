"""
Project Configuration
Financial News Sentiment Classification
"""
import os

# ── Project root (adjust if needed) ──
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Data paths ──
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# Raw dataset filenames (place these in data/raw/)
PRIMARY_DATASET = os.path.join(RAW_DATA_DIR, "Sentences_75Agree.txt")
SECONDARY_DATASET = os.path.join(RAW_DATA_DIR, "Sentences_AllAgree.txt")
FULL_DATASET = os.path.join(RAW_DATA_DIR, "all-data.csv")

# ── Processed data filenames ──
TRAIN_FILE = os.path.join(PROCESSED_DATA_DIR, "train.csv")
VAL_FILE = os.path.join(PROCESSED_DATA_DIR, "val.csv")
TEST_FILE = os.path.join(PROCESSED_DATA_DIR, "test.csv")
SECONDARY_TRAIN_FILE = os.path.join(PROCESSED_DATA_DIR, "train_allagree.csv")
SECONDARY_VAL_FILE = os.path.join(PROCESSED_DATA_DIR, "val_allagree.csv")
SECONDARY_TEST_FILE = os.path.join(PROCESSED_DATA_DIR, "test_allagree.csv")

# ── Label encoding ──
LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
LABEL_NAMES = ["negative", "neutral", "positive"]

# ── Data split ratios ──
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ── Random seed for reproducibility ──
RANDOM_SEED = 42

# ── Create directories if they don't exist ──
for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)
