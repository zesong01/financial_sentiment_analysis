"""
Data Loader
Parses Financial PhraseBank dataset files into pandas DataFrames.
"""
import pandas as pd


def load_phrasebank_txt(filepath: str) -> pd.DataFrame:
    """
    Load a Financial PhraseBank .txt file (e.g., Sentences_75Agree.txt).

    Format: sentence@label (ISO-8859-1 encoded, one per line)

    Returns:
        DataFrame with columns ['sentence', 'sentiment']
    """
    sentences = []
    labels = []

    with open(filepath, "r", encoding="iso-8859-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Split on the LAST '@' to handle sentences that may contain '@'
            idx = line.rfind("@")
            if idx == -1:
                continue
            sentence = line[:idx].strip()
            label = line[idx + 1:].strip().lower()
            if label in ("positive", "negative", "neutral"):
                sentences.append(sentence)
                labels.append(label)

    df = pd.DataFrame({"sentence": sentences, "sentiment": labels})
    return df


def load_phrasebank_csv(filepath: str) -> pd.DataFrame:
    """
    Load the all-data.csv file.

    Format: label,"sentence" (ISO-8859-1 encoded)

    Returns:
        DataFrame with columns ['sentence', 'sentiment']
    """
    df = pd.read_csv(
        filepath,
        encoding="iso-8859-1",
        header=None,
        names=["sentiment", "sentence"],
        sep=",",
        quotechar='"',
        engine="python",
        on_bad_lines="skip",
    )
    df["sentiment"] = df["sentiment"].str.strip().str.lower()
    df["sentence"] = df["sentence"].str.strip()
    df = df[df["sentiment"].isin(["positive", "negative", "neutral"])]
    df = df.dropna(subset=["sentence"])
    return df[["sentence", "sentiment"]]


if __name__ == "__main__":
    import config

    print("Loading primary dataset (75% agreement)...")
    df_75 = load_phrasebank_txt(config.PRIMARY_DATASET)
    print(f"  Shape: {df_75.shape}")
    print(f"  Labels:\n{df_75['sentiment'].value_counts()}\n")

    print("Loading secondary dataset (100% agreement)...")
    df_all = load_phrasebank_txt(config.SECONDARY_DATASET)
    print(f"  Shape: {df_all.shape}")
    print(f"  Labels:\n{df_all['sentiment'].value_counts()}\n")

    print("Loading full dataset (50%+ agreement)...")
    df_full = load_phrasebank_csv(config.FULL_DATASET)
    print(f"  Shape: {df_full.shape}")
    print(f"  Labels:\n{df_full['sentiment'].value_counts()}")
