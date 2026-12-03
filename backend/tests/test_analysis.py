import pytest
from preprocessing import preprocess_text, clean_text, expand_contractions
from sentiment import analyze_sentiment
from emotion_detection import detect_emotion
from recommendations import (
    get_recommendations,
    get_milestone3_recommendations,
    AI_ESTIMATE_DISCLAIMER
)
from safety import detect_urgent_self_harm_risk


def test_contractions_expansion():
    text = "I don't think she'll come, but we're hopeful."
    expanded = expand_contractions(text)
    assert "do not" in expanded
    assert "she will" in expanded
    assert "we are" in expanded


def test_preprocessing_pipeline():
    sample = "I'm feeling incredibly excited and blessed today!!!"
    result = preprocess_text(sample)
    assert "original_text" in result
    assert "cleaned_text" in result
    assert "tokens" in result
    assert result["token_count"] > 0
    assert "excited" in result["tokens"]


def test_positive_sentiment():
    positive_sample = "Today was an amazing, wonderful, and uplifting day! I feel so proud and joyful."
    res = analyze_sentiment(positive_sample)
    assert res["sentiment"] == "positive"
    assert res["compound_score"] > 0.05
    assert res["positive_score"] > 0.0


def test_negative_sentiment():
    negative_sample = "I feel utterly terrible, heartbroken, and deeply sad about what happened."
    res = analyze_sentiment(negative_sample)
    assert res["sentiment"] == "negative"
    assert res["compound_score"] < -0.05
    assert res["negative_score"] > 0.0


def test_neutral_sentiment():
    neutral_sample = "The meeting is scheduled at 2 PM on Tuesday in room 304."
    res = analyze_sentiment(neutral_sample)
    assert res["sentiment"] == "neutral"
    assert res["neutral_score"] >= 0.5


def test_emotion_happiness():
    happy_sample = "I am so joyful and delighted with this wonderful news! Everything went amazingly well."
    res = detect_emotion(happy_sample, sentiment_compound=0.8)
    assert res["primary_emotion"] == "happiness"
    assert res["emotion_scores"]["happiness"] > 0.2
    assert "explanation" in res


def test_emotion_sadness():
    sad_sample = "I feel lonely, depressed, and heartbroken. The grief and loss is too heavy."
    res = detect_emotion(sad_sample, sentiment_compound=-0.8)
    assert res["primary_emotion"] == "sadness"
    assert res["emotion_scores"]["sadness"] > 0.2


def test_emotion_anger():
    angry_sample = "I am furious and outraged! I hate how unfair and bitter this whole thing was."
    res = detect_emotion(angry_sample, sentiment_compound=-0.7)
    assert res["primary_emotion"] == "anger"
    assert res["emotion_scores"]["anger"] > 0.2


def test_emotion_fear():
    fear_sample = "I am terrified and anxious about tomorrow. Panic and dread are keeping me awake."
    res = detect_emotion(fear_sample, sentiment_compound=-0.6)
    assert res["primary_emotion"] == "fear"
    assert res["emotion_scores"]["fear"] > 0.2


def test_emotion_negation_handling():
    # "Not happy" should not be classified as happiness
    negated_sample = "I am really not happy with these results."
    res = detect_emotion(negated_sample, sentiment_compound=-0.4)
    assert res["primary_emotion"] != "happiness"


def test_recommendations_generation():
    recs = get_recommendations("sadness", "negative")
    assert len(recs) >= 1
    assert "action_steps" in recs[0]
    assert len(recs[0]["action_steps"]) > 0
    assert AI_ESTIMATE_DISCLAIMER


def test_milestone3_recommendations_use_top_three_emotions():
    scores = {
        "joy": 0.08,
        "sadness": 0.07,
        "fear": 0.06,
        "neutral": 0.01,
    }

    recommendations = get_milestone3_recommendations(scores)

    assert {item["emotion"] for item in recommendations} == {
        "joy",
        "sadness",
        "fear",
    }
    assert all("emotion_score" in item for item in recommendations)
    assert [item["title"] for item in recommendations] == [
        "Capture Your Happy Moment",
        "Share Your Happiness",
        "Gentle Journaling",
        "Take a Short Walk",
        "Ground Yourself",
    ]


def test_milestone3_maps_goemotions_labels_to_matching_recommendations():
    recommendations = get_milestone3_recommendations({
        "admiration": 0.9,
        "annoyance": 0.8,
        "disappointment": 0.7,
        "neutral": 0.1,
    })

    assert [item["title"] for item in recommendations] == [
        "Capture Your Happy Moment",
        "Share Your Happiness",
        "Slow Breathing",
        "Gentle Journaling",
        "Take a Short Walk",
    ]
    assert [item["emotion"] for item in recommendations] == [
        "admiration",
        "admiration",
        "annoyance",
        "disappointment",
        "disappointment",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "I want to kill myself.",
        "I might hurt myself tonight.",
        "I am thinking about ending my life.",
        "I've been thinking about ending my life.",
        "I have suicidal thoughts.",
        "I have a plan to commit suicide.",
        "I can't keep myself safe.",
    ],
)
def test_urgent_self_harm_risk_is_detected(text):
    assert detect_urgent_self_harm_risk(text)


@pytest.mark.parametrize(
    "text",
    [
        "I feel sad and hopeless about my exams.",
        "I do not want to kill myself.",
        "The meeting is scheduled for Tuesday.",
        "My friend said they felt suicidal last year.",
    ],
)
def test_normal_or_non_self_directed_text_does_not_trigger_urgent_safety(text):
    assert not detect_urgent_self_harm_risk(text)
