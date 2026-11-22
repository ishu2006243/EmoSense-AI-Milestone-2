import logging
from typing import Dict, Any, List

logger = logging.getLogger("emosense.sentiment")

_vader_analyzer = None

def get_vader_analyzer():
    global _vader_analyzer
    if _vader_analyzer is None:
        try:
            import nltk
            try:
                from nltk.sentiment.vader import SentimentIntensityAnalyzer
                _vader_analyzer = SentimentIntensityAnalyzer()
                # Test check
                _vader_analyzer.polarity_scores("good")
            except Exception:
                nltk.download("vader_lexicon", quiet=True)
                from nltk.sentiment.vader import SentimentIntensityAnalyzer
                _vader_analyzer = SentimentIntensityAnalyzer()
        except Exception as e:
            logger.warning(f"VADER sentiment analyzer could not be initialized ({e}). Fallback heuristic will be used.")
            _vader_analyzer = False
    return _vader_analyzer


# Basic fallback lexicon for sentiment if VADER lexicon download fails
FALLBACK_POSITIVE_WORDS = {
    "good", "great", "excellent", "happy", "joy", "love", "wonderful", "amazing",
    "awesome", "delighted", "peaceful", "calm", "confident", "satisfied", "excited",
    "glad", "hopeful", "grateful", "blessed", "proud", "optimistic", "cheerful"
}

FALLBACK_NEGATIVE_WORDS = {
    "bad", "terrible", "horrible", "sad", "depressed", "angry", "hate", "awful",
    "furious", "nervous", "anxious", "scared", "afraid", "worried", "stressed",
    "hopeless", "miserable", "hurt", "disappointed", "guilty", "annoyed", "frustrated"
}


def _fallback_sentiment(text: str) -> Dict[str, float]:
    """Reliable fallback sentiment scoring using word tokenization and polarity counts."""
    words = text.lower().split()
    total = len(words)
    if total == 0:
        return {"pos": 0.0, "neg": 0.0, "neu": 1.0, "compound": 0.0}

    pos_count = sum(1 for w in words if w.strip(",.!?") in FALLBACK_POSITIVE_WORDS)
    neg_count = sum(1 for w in words if w.strip(",.!?") in FALLBACK_NEGATIVE_WORDS)

    pos_score = round(pos_count / max(total, 1), 3)
    neg_score = round(neg_count / max(total, 1), 3)
    neu_score = round(max(0.0, 1.0 - (pos_score + neg_score)), 3)

    # Normalize compound between -1.0 and +1.0
    diff = pos_count - neg_count
    if diff > 0:
        compound = round(min(1.0, diff / max(total * 0.3, 1)), 3)
    elif diff < 0:
        compound = round(max(-1.0, diff / max(total * 0.3, 1)), 3)
    else:
        compound = 0.0

    return {"pos": pos_score, "neg": neg_score, "neu": neu_score, "compound": compound}


def analyze_sentiment(text: str) -> Dict[str, Any]:
    """
    Analyze sentiment polarity of input text.
    Returns:
        - sentiment: 'positive', 'negative', or 'neutral'
        - positive_score: 0.0 - 1.0
        - negative_score: 0.0 - 1.0
        - neutral_score: 0.0 - 1.0
        - compound_score: -1.0 - +1.0
        - influential_words: list of words driving the sentiment
    """
    analyzer = get_vader_analyzer()
    if analyzer:
        scores = analyzer.polarity_scores(text)
    else:
        scores = _fallback_sentiment(text)

    compound = scores["compound"]
    pos = scores["pos"]
    neg = scores["neg"]
    neu = scores["neu"]

    # Determine classification using standard VADER thresholds
    if compound >= 0.05:
        sentiment_label = "positive"
    elif compound <= -0.05:
        sentiment_label = "negative"
    else:
        sentiment_label = "neutral"

    # Explainability: inspect words that affect polarity
    influential_words = []
    if analyzer and hasattr(analyzer, "lexicon"):
        lexicon = analyzer.lexicon
        for word in text.lower().split():
            clean_word = word.strip(".,!?\"'()[]{}")
            if clean_word in lexicon:
                valence = lexicon[clean_word]
                if abs(valence) >= 1.0:
                    influential_words.append({
                        "word": clean_word,
                        "valence": round(valence, 2),
                        "polarity": "positive" if valence > 0 else "negative"
                    })

    return {
        "sentiment": sentiment_label,
        "positive_score": float(pos),
        "negative_score": float(neg),
        "neutral_score": float(neu),
        "compound_score": float(compound),
        "influential_words": influential_words[:8]
    }
