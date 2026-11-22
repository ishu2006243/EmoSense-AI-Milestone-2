"""
EmoSense AI - Milestone 2: Configuration & Emotion Label Specifications
Defines the 28 emotion categories of the GoEmotions dataset (simplified configuration),
mappings between label IDs and readable names, mappings to the Ekman 6 emotions for
Milestone 1 recommendation synergy, and training hyperparameter defaults.
"""

import os
from typing import Dict, List

# Base Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

# Model-specific save paths
BERT_MODEL_DIR = os.path.join(MODELS_DIR, "bert")
DISTILBERT_MODEL_DIR = os.path.join(MODELS_DIR, "distilbert")
BEST_MODEL_DIR = os.path.join(MODELS_DIR, "best_model")

# 28 GoEmotions Emotion Categories (Alphabetical / Canonical simplified order)
EMOTIONS_28: List[str] = [
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral"
]

NUM_LABELS: int = len(EMOTIONS_28)
ID2LABEL: Dict[int, str] = {i: emotion for i, emotion in enumerate(EMOTIONS_28)}
LABEL2ID: Dict[str, int] = {emotion: i for i, emotion in enumerate(EMOTIONS_28)}

# Taxonomy mapping: 28 GoEmotions mapped to Ekman 6 emotions for Milestone 1 recommendation compatibility
EKMAN_MAPPING: Dict[str, str] = {
    # Happiness / Positive valence
    "admiration": "happiness",
    "amusement": "happiness",
    "approval": "happiness",
    "caring": "happiness",
    "desire": "happiness",
    "excitement": "happiness",
    "gratitude": "happiness",
    "joy": "happiness",
    "love": "happiness",
    "optimism": "happiness",
    "pride": "happiness",
    "relief": "happiness",

    # Sadness
    "disappointment": "sadness",
    "grief": "sadness",
    "remorse": "sadness",
    "sadness": "sadness",

    # Anger
    "anger": "anger",
    "annoyance": "anger",
    "disapproval": "anger",
    "disgust": "anger",

    # Fear / Anxiety
    "fear": "fear",
    "nervousness": "fear",
    "embarrassment": "fear",

    # Surprise
    "confusion": "surprise",
    "curiosity": "surprise",
    "realization": "surprise",
    "surprise": "surprise",

    # Neutral
    "neutral": "neutral"
}

# Polarity mapping for SemEval / Polarity validation
EMOTION_POLARITY: Dict[str, str] = {
    "admiration": "positive",
    "amusement": "positive",
    "approval": "positive",
    "caring": "positive",
    "desire": "positive",
    "excitement": "positive",
    "gratitude": "positive",
    "joy": "positive",
    "love": "positive",
    "optimism": "positive",
    "pride": "positive",
    "relief": "positive",

    "anger": "negative",
    "annoyance": "negative",
    "disappointment": "negative",
    "disapproval": "negative",
    "disgust": "negative",
    "embarrassment": "negative",
    "fear": "negative",
    "grief": "negative",
    "nervousness": "negative",
    "remorse": "negative",
    "sadness": "negative",

    "confusion": "neutral",
    "curiosity": "neutral",
    "realization": "neutral",
    "surprise": "neutral",
    "neutral": "neutral"
}

# Training Hyperparameters
MAX_SEQ_LENGTH = 50  # GoEmotions Reddit comments average 12 words; 50 tokens covers most samples.
DEFAULT_BATCH_SIZE = 8
DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_EPOCHS = 3
DECISION_THRESHOLD = 0.5  # Training selects a threshold using validation data.

