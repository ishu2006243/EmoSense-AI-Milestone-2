import re
import math
import logging
from typing import Dict, Any, List, Tuple
from preprocessing import tokenize_text, lemmatize_tokens

logger = logging.getLogger("emosense.emotion")

# Primary emotion categories
EMOTIONS = ["happiness", "sadness", "anger", "fear", "surprise", "neutral"]

# Affective Lexicons curated from psychological emotion models (Ekman & Plutchik)
EMOTION_LEXICON = {
    "happiness": {
        "happy": 2.0, "joy": 2.5, "delight": 2.2, "delighted": 2.2, "excited": 2.2,
        "ecstatic": 2.8, "glad": 1.5, "cheerful": 2.0, "blessed": 2.0, "grateful": 2.2,
        "gratitude": 2.2, "content": 1.6, "contentment": 1.8, "peaceful": 1.8,
        "thrilled": 2.6, "proud": 2.0, "pride": 1.8, "love": 2.4, "loving": 2.2,
        "wonderful": 2.2, "fantastic": 2.4, "amazing": 2.2, "awesome": 2.0,
        "hopeful": 1.8, "optimistic": 2.0, "celebrate": 2.0, "smiling": 1.8,
        "laughter": 2.2, "laugh": 1.8, "pleased": 1.6, "satisfied": 1.7,
        "enthusiastic": 2.2, "radiant": 2.0, "triumphant": 2.5, "euphoric": 3.0,
        "serene": 1.8, "fulfilled": 2.0, "warmth": 1.6, "brilliant": 1.8
    },
    "sadness": {
        "sad": 2.2, "unhappy": 2.0, "sorrow": 2.5, "depressed": 2.8, "depression": 2.8,
        "grief": 3.0, "mourn": 2.8, "crying": 2.4, "cry": 2.0, "weep": 2.5,
        "heartbroken": 3.0, "hopeless": 2.8, "lonely": 2.4, "loneliness": 2.6,
        "miserable": 2.8, "gloomy": 2.0, "downhearted": 2.2, "devastated": 3.0,
        "disappointed": 2.2, "disappointment": 2.2, "regret": 2.0, "hurting": 2.2,
        "hurt": 2.0, "pain": 2.0, "painful": 2.2, "agony": 2.8, "dejected": 2.4,
        "despair": 2.8, "loss": 2.0, "abandoned": 2.6, "worthless": 2.8,
        "empty": 2.0, "melancholy": 2.2, "blue": 1.5, "tears": 2.2, "tearful": 2.4
    },
    "anger": {
        "angry": 2.4, "furious": 3.0, "rage": 3.0, "mad": 2.0, "irritated": 2.0,
        "annoyed": 1.8, "frustrated": 2.2, "frustration": 2.2, "outraged": 2.8,
        "hate": 2.8, "hatred": 3.0, "hostile": 2.4, "hostility": 2.6, "resentful": 2.4,
        "resentment": 2.4, "infuriated": 3.0, "bitter": 2.0, "pissed": 2.4,
        "disgusted": 2.2, "loathe": 2.8, "fuming": 2.8, "spiteful": 2.4,
        "insulted": 2.2, "temper": 2.0, "wrath": 3.0, "offensive": 2.0, "irritating": 2.0
    },
    "fear": {
        "afraid": 2.4, "scared": 2.2, "fear": 2.5, "fearful": 2.5, "anxious": 2.5,
        "anxiety": 2.6, "terrified": 3.0, "terror": 3.0, "panic": 2.8, "panicking": 2.8,
        "worried": 2.0, "worry": 1.8, "nervous": 2.0, "dread": 2.6, "dreading": 2.6,
        "frightened": 2.4, "horrified": 2.8, "uneasy": 1.8, "apprehensive": 2.2,
        "threatened": 2.5, "stress": 2.0, "stressed": 2.2, "insecure": 2.0,
        "vulnerable": 1.8, "paranoid": 2.5, "alarmed": 2.2, "intimidated": 2.2
    },
    "surprise": {
        "surprised": 2.2, "surprise": 2.0, "shocked": 2.6, "shock": 2.4,
        "astonished": 2.8, "astounded": 2.8, "amazed": 2.2, "unbelievable": 2.2,
        "unexpected": 2.0, "stunned": 2.6, "speechless": 2.4, "startled": 2.2,
        "bewildered": 2.2, "wonder": 1.8, "awe": 2.0, "jaw-dropping": 2.5,
        "flabbergasted": 2.8, "unanticipated": 1.8, "breathtaking": 2.2
    }
}

# Negation terms that flip or diminish valence
NEGATIONS = {
    "not", "never", "no", "hardly", "barely", "scarcely", "neither", "nor",
    "cannot", "without", "rarely", "seldom", "ain't", "wasn't", "weren't",
    "isn't", "aren't", "don't", "didn't", "doesn't", "won't", "wouldn't"
}

# Intensifiers that amplify emotion
INTENSIFIERS = {
    "very": 1.5, "extremely": 1.8, "incredibly": 1.8, "deeply": 1.6, "totally": 1.5,
    "absolutely": 1.7, "super": 1.4, "so": 1.4, "really": 1.4, "extra": 1.3,
    "immensely": 1.7, "unbelievably": 1.8, "completely": 1.5, "hugely": 1.5
}


def _softmax(scores: Dict[str, float]) -> Dict[str, float]:
    """Compute softmax over raw score values to obtain normalized probabilities."""
    max_val = max(scores.values()) if scores else 0.0
    exp_scores = {k: math.exp(v - max_val) for k, v in scores.items()}
    sum_exp = sum(exp_scores.values())
    if sum_exp == 0:
        return {k: round(1.0 / len(scores), 4) for k in scores}
    return {k: round(v / sum_exp, 4) for k, v in exp_scores.items()}


def detect_emotion(text: str, sentiment_compound: float = 0.0) -> Dict[str, Any]:
    """
    Detects emotional tone from text using lexical feature extraction,
    negation handling, intensifier weighting, and sentiment alignment.

    Returns:
        - primary_emotion: string (happiness, sadness, anger, fear, surprise, neutral)
        - emotion_scores: dict mapping all 6 emotions to probability (0.0 to 1.0)
        - confidence: float (0.0 to 1.0)
        - evidence_words: dict listing words that triggered each emotion
        - explanation: human-readable explanation of why this emotion was detected
    """
    raw_tokens = tokenize_text(text)
    lemmas = lemmatize_tokens(raw_tokens)

    # Initialize raw emotion accumulators
    raw_scores = {e: 0.0 for e in EMOTIONS}
    # Base prior for neutral emotion
    raw_scores["neutral"] = 1.0

    evidence_words = {e: [] for e in EMOTIONS}

    # Sliding window of 3 tokens for negation & intensifier context
    n = len(raw_tokens)
    for i in range(n):
        token = raw_tokens[i]
        lemma = lemmas[i] if i < len(lemmas) else token

        # Check for intensifiers in previous 2 tokens
        multiplier = 1.0
        negated = False

        for lookback in [1, 2]:
            if i - lookback >= 0:
                prev_word = raw_tokens[i - lookback]
                if prev_word in INTENSIFIERS:
                    multiplier *= INTENSIFIERS[prev_word]
                if prev_word in NEGATIONS:
                    negated = True

        # Match tokens against emotion lexicons
        for emotion, lexicon in EMOTION_LEXICON.items():
            matched_weight = None
            if token in lexicon:
                matched_weight = lexicon[token]
            elif lemma in lexicon:
                matched_weight = lexicon[lemma]

            if matched_weight is not None:
                final_weight = matched_weight * multiplier

                if negated:
                    # If negated (e.g., "not happy"), invert signal:
                    # reduces happiness, shifts slightly toward sadness or neutral
                    raw_scores["neutral"] += final_weight * 0.6
                    if emotion == "happiness":
                        raw_scores["sadness"] += final_weight * 0.7
                    elif emotion in ("sadness", "anger", "fear"):
                        raw_scores["neutral"] += final_weight * 0.5
                    evidence_words[emotion].append(f"not {token}")
                else:
                    raw_scores[emotion] += final_weight
                    evidence_words[emotion].append(token)

    # Exclamation mark bonus for heightened emotion
    exclamation_count = text.count("!")
    if exclamation_count > 0:
        for em in ["happiness", "anger", "fear", "surprise"]:
            if raw_scores[em] > 0.5:
                raw_scores[em] += min(exclamation_count * 0.3, 1.2)

    # Sentiment correlation synergy
    if sentiment_compound >= 0.3:
        raw_scores["happiness"] += sentiment_compound * 1.5
    elif sentiment_compound <= -0.3:
        abs_neg = abs(sentiment_compound)
        # Distribute negative sentiment support according to dominant negative signals
        if raw_scores["sadness"] >= raw_scores["anger"] and raw_scores["sadness"] >= raw_scores["fear"]:
            raw_scores["sadness"] += abs_neg * 1.2
        elif raw_scores["anger"] >= raw_scores["fear"]:
            raw_scores["anger"] += abs_neg * 1.2
        else:
            raw_scores["fear"] += abs_neg * 1.2

    # If no significant affective signal was found, boost neutral
    total_affective = sum(raw_scores[e] for e in EMOTIONS if e != "neutral")
    if total_affective < 0.8:
        raw_scores["neutral"] += 2.5

    # Compute normalized probabilities using softmax
    normalized_scores = _softmax(raw_scores)

    # Identify primary emotion
    primary_emotion = max(normalized_scores, key=normalized_scores.get)
    confidence = normalized_scores[primary_emotion]

    # Synthesize explainability text
    evidence_list = [w for words in evidence_words.values() for w in words]
    if evidence_words[primary_emotion]:
        detected_triggers = ", ".join(f"'{w}'" for w in set(evidence_words[primary_emotion][:5]))
        explanation_msg = (
            f"The text exhibits strong indicators of {primary_emotion}, influenced by key emotional expressions "
            f"including {detected_triggers} and overall text tone."
        )
    elif primary_emotion == "neutral":
        explanation_msg = (
            "The text uses measured, factual, or balanced language without strong markers of extreme emotional polarity."
        )
    else:
        explanation_msg = (
            f"The overall sentiment and linguistic cadence align most closely with {primary_emotion}."
        )

    return {
        "primary_emotion": primary_emotion,
        "emotion_scores": normalized_scores,
        "confidence": confidence,
        "evidence_words": evidence_words,
        "explanation": explanation_msg
    }
