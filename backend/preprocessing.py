import re
import string
import logging
from typing import List, Dict, Any, Tuple

logger = logging.getLogger("emosense.preprocessing")

# Contractions map for accurate emotional tone preservation
CONTRACTIONS = {
    "won't": "will not",
    "can't": "cannot",
    "i'm": "i am",
    "ain't": "is not",
    "aren't": "are not",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "he'd": "he would",
    "he'll": "he will",
    "he's": "he is",
    "i'd": "i would",
    "i'll": "i will",
    "i've": "i have",
    "isn't": "is not",
    "it's": "it is",
    "let's": "let us",
    "mightn't": "might not",
    "mustn't": "must not",
    "shan't": "shall not",
    "she'd": "she would",
    "she'll": "she will",
    "she's": "she is",
    "shouldn't": "should not",
    "that's": "that is",
    "there's": "there is",
    "they'd": "they would",
    "they'll": "they will",
    "they're": "they are",
    "they've": "they have",
    "we'd": "we would",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what'll": "what will",
    "what're": "what are",
    "what's": "what is",
    "what've": "what have",
    "where's": "where is",
    "who'd": "who would",
    "who'll": "who will",
    "who're": "who are",
    "who's": "who is",
    "who've": "who have",
    "won't": "will not",
    "wouldn't": "would not",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
    "you've": "you have"
}

_lemmatizer = None

def get_lemmatizer():
    global _lemmatizer
    if _lemmatizer is None:
        try:
            import nltk
            # Check if wordnet corpus data is locally present
            try:
                nltk.data.find('corpora/wordnet.zip')
                from nltk.stem import WordNetLemmatizer
                _lemmatizer = WordNetLemmatizer()
                _lemmatizer.lemmatize("running", "v")
            except LookupError:
                _lemmatizer = False
        except Exception as e:
            logger.info(f"Using rule-based lemmatization: {e}")
            _lemmatizer = False
    return _lemmatizer


def expand_contractions(text: str) -> str:
    """Expand contractions while preserving word boundaries."""
    pattern = re.compile(r'\b(' + '|'.join(re.escape(key) for key in CONTRACTIONS.keys()) + r')\b', re.IGNORECASE)
    def replace(match):
        matched_text = match.group(0).lower()
        return CONTRACTIONS.get(matched_text, match.group(0))
    return pattern.sub(replace, text)


def clean_text(text: str) -> str:
    """Normalize whitespace and remove distracting non-text artifacts while preserving emotional punctuation."""
    # Expand common contractions
    expanded = expand_contractions(text)
    # Remove HTML tags if present
    cleaned = re.sub(r'<[^>]+>', ' ', expanded)
    # Remove repeated excessive punctuation (e.g. "!!!!!" -> "!")
    cleaned = re.sub(r'([!?.]){2,}', r'\1', cleaned)
    # Normalize excessive whitespace
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def tokenize_text(text: str) -> List[str]:
    """Tokenize text into lowercase words while preserving apostrophes in words."""
    cleaned = clean_text(text).lower()
    tokens = re.findall(r"\b[a-z0-9']+\b", cleaned)
    return tokens


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """Lemmatize tokens using WordNet or fallback heuristics."""
    lemmatizer = get_lemmatizer()
    if lemmatizer:
        try:
            lemmas = []
            for t in tokens:
                # Lemmatize both verb and noun perspectives
                v_lemma = lemmatizer.lemmatize(t, pos='v')
                if v_lemma != t:
                    lemmas.append(v_lemma)
                else:
                    lemmas.append(lemmatizer.lemmatize(t, pos='n'))
            return lemmas
        except Exception:
            pass

    # Simple fallback heuristic
    lemmas = []
    for t in tokens:
        if t.endswith("ing") and len(t) > 5:
            lemmas.append(t[:-3])
        elif t.endswith("ed") and len(t) > 4:
            lemmas.append(t[:-2])
        elif t.endswith("s") and len(t) > 3 and not t.endswith("ss"):
            lemmas.append(t[:-1])
        else:
            lemmas.append(t)
    return lemmas


def preprocess_text(text: str) -> Dict[str, Any]:
    """
    Main preprocessing pipeline.
    Returns:
        - original_text: unmodified input
        - cleaned_text: normalized text with expanded contractions
        - tokens: token list
        - lemmatized_tokens: lemmatized token list
        - processed_text: processed text representation
        - token_count: word count
    """
    cleaned = clean_text(text)
    tokens = tokenize_text(cleaned)
    lemmas = lemmatize_tokens(tokens)
    processed_text = " ".join(lemmas) if lemmas else cleaned

    return {
        "original_text": text,
        "cleaned_text": cleaned,
        "tokens": tokens,
        "lemmatized_tokens": lemmas,
        "processed_text": processed_text,
        "token_count": len(tokens)
    }
