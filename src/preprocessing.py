"""
Text Preprocessing Pipeline
Financial News Sentiment Classification

Uses regex-based tokenization (no NLTK dependency required at this stage).
NLTK/spaCy can optionally be used on your local machine for lemmatization.

Steps:
  1. Lowercasing
  2. Number/currency normalization -> <NUM>
  3. Punctuation removal (keeps hyphens in compound words)
  4. Stopword removal (configurable)
  5. Optional lemmatization (basic suffix rules; upgrade to NLTK locally)
  6. Whitespace normalization
"""
import re


# ── English stopwords (sklearn's list) ──
ENGLISH_STOPWORDS = frozenset([
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "aren", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "couldn", "d",
    "did", "didn", "do", "does", "doesn", "doing", "don", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn", "has", "hasn",
    "have", "haven", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "isn", "it",
    "its", "itself", "just", "ll", "m", "ma", "me", "mightn", "more", "most",
    "mustn", "my", "myself", "needn", "no", "nor", "not", "now", "o", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "re", "s", "same", "shan", "she", "should",
    "shouldn", "so", "some", "such", "t", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "ve", "very",
    "was", "wasn", "we", "were", "weren", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "won", "wouldn", "y",
    "you", "your", "yours", "yourself", "yourselves",
    # additional common words
    "also", "said", "would", "could", "one", "two", "may", "like",
])


def _simple_lemmatize(word: str) -> str:
    """
    Very basic suffix-based lemmatization.
    For better results, use NLTK WordNetLemmatizer on your local machine.
    """
    if len(word) <= 3:
        return word
    # Plural nouns
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ses") or word.endswith("xes") or word.endswith("zes"):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    # Past tense / -ed
    if word.endswith("ied") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ed") and len(word) > 4:
        base = word[:-2]
        if base.endswith(base[-1]) and base[-1] not in "aeiou":
            return base[:-1]
        return base if len(base) > 2 else word
    # -ing
    if word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        if base.endswith(base[-1]) and base[-1] not in "aeiou":
            return base[:-1]
        return base if len(base) > 2 else word
    return word


class TextPreprocessor:
    """
    Configurable text preprocessing pipeline for financial news sentences.

    Parameters
    ----------
    lowercase : bool
        Convert text to lowercase.
    remove_numbers : bool
        Replace standalone numbers/currencies with <NUM>.
    remove_punctuation : bool
        Remove punctuation (keeps hyphens in compounds).
    remove_stopwords : bool
        Remove English stopwords.
    lemmatize : bool
        Apply basic lemmatization.
    custom_stopwords : list or None
        Additional domain-specific stopwords to remove.
    """

    def __init__(
        self,
        lowercase: bool = True,
        remove_numbers: bool = True,
        remove_punctuation: bool = True,
        remove_stopwords: bool = True,
        lemmatize: bool = True,
        custom_stopwords: list = None,
    ):
        self.lowercase = lowercase
        self.remove_numbers = remove_numbers
        self.remove_punctuation = remove_punctuation
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize

        self._stopwords = set(ENGLISH_STOPWORDS)
        if custom_stopwords:
            self._stopwords.update(custom_stopwords)

    def transform_text(self, text: str) -> str:
        """Apply the full preprocessing pipeline to a single text string."""
        if not isinstance(text, str):
            return ""

        # Step 1: Lowercase
        if self.lowercase:
            text = text.lower()

        # Step 2: Normalize numbers and currency amounts
        if self.remove_numbers:
            # Currency amounts: EUR 123.4, $12.5, USD 100, etc.
            text = re.sub(
                r"(?:eur|usd|gbp|sek|nok|dkk|chf|\$|\u20ac|\u00a3)\s*[\d,]+\.?\d*",
                " <NUM> ", text, flags=re.IGNORECASE
            )
            # Percentages
            text = re.sub(r"\d+\.?\d*\s*(?:%|percent|pct)", " <NUM> ", text)
            # Remaining standalone numbers
            text = re.sub(r"\b\d[\d,]*\.?\d*\b", "<NUM>", text)

        # Step 3: Remove punctuation (keep hyphens in compounds like "year-on-year")
        if self.remove_punctuation:
            text = re.sub(r"(?<!\w)-|-(?!\w)", " ", text)  # standalone hyphens
            text = re.sub(r"[^\w\s<>-]", " ", text)        # other punctuation

        # Step 4: Tokenize (simple split)
        tokens = text.split()

        # Step 5: Remove stopwords
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self._stopwords]

        # Step 6: Lemmatize
        if self.lemmatize:
            tokens = [_simple_lemmatize(t) for t in tokens]

        # Step 7: Remove very short tokens
        tokens = [t for t in tokens if len(t) > 1 or t == "<"]

        # Step 8: Rejoin and normalize whitespace
        text = " ".join(tokens)
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def transform_batch(self, texts) -> list:
        """Apply preprocessing to a list/Series of texts."""
        return [self.transform_text(t) for t in texts]


# ── Predefined pipeline configurations ──

def get_default_preprocessor() -> TextPreprocessor:
    """Standard: lowercase + numbers + punctuation + stopwords.

    Note: Basic lemmatization is disabled by default because our simple
    suffix-based approach can be too aggressive. On your local machine
    with NLTK installed, you can enable proper lemmatization by setting
    lemmatize=True and swapping _simple_lemmatize() for
    nltk.stem.WordNetLemmatizer().lemmatize().
    """
    return TextPreprocessor(
        lowercase=True,
        remove_numbers=True,
        remove_punctuation=True,
        remove_stopwords=True,
        lemmatize=False,
    )


def get_minimal_preprocessor() -> TextPreprocessor:
    """Minimal: lowercase + punctuation only (keeps stopwords, no lemma)."""
    return TextPreprocessor(
        lowercase=True,
        remove_numbers=False,
        remove_punctuation=True,
        remove_stopwords=False,
        lemmatize=False,
    )


if __name__ == "__main__":
    examples = [
        "Net sales rose 12.5% to EUR 1,234.5 mn in Q3 2010.",
        "The company's profit fell to $2.3 million from $5.6 million.",
        "Finnair said it carried 8.5 million passengers in 2005, an increase of 4.5 percent.",
        "According to Gran, the company has no plans to move all production to Russia.",
    ]

    preprocessor = get_default_preprocessor()
    print("Default preprocessing examples:\n")
    for ex in examples:
        cleaned = preprocessor.transform_text(ex)
        print(f"  Original:  {ex}")
        print(f"  Cleaned:   {cleaned}\n")
