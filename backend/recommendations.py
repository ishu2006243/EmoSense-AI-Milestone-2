from typing import List, Dict, Any, Mapping

AI_ESTIMATE_DISCLAIMER = (
    "Note: AI emotional analysis provides an automated linguistic estimate and is not a clinical assessment. "
    "Use these insights as gentle prompts for personal reflection and well-being."
)

RECOMMENDATION_CATALOG = {
    "happiness": [
        {
            "category": "Gratitude & Amplification",
            "title": "Anchor Your Joy in a Gratitude Note",
            "description": "When experiencing happiness, actively recording the moments that brought you delight helps strengthen positive neural pathways.",
            "action_steps": [
                "Write down 3 specific details that contributed to your positive feeling today.",
                "Take a 60-second mindful pause to savor the warmth and contentment in your body.",
                "Consider sharing this uplifting energy with a friend or loved one via a quick text."
            ]
        },
        {
            "category": "Creative Momentum",
            "title": "Channel Positive Momentum Into a Passion Project",
            "description": "High-valence emotional states are ideal windows for brainstorming, creative problem solving, and starting inspiring projects.",
            "action_steps": [
                "Pick one goal or hobby you have put off and spend 15 focused minutes on it.",
                "Curate an upbeat music playlist to carry your positive rhythm forward.",
                "Reflect on how you can create more spaces for this state in your daily routine."
            ]
        }
    ],
    "sadness": [
        {
            "category": "Self-Compassion & Grounding",
            "title": "Practice Gentle Self-Compassion",
            "description": "Sadness is a natural signal that something meaningful requires care, patience, and tenderness. Honor how you are feeling without self-judgment.",
            "action_steps": [
                "Place a supportive hand on your chest and take three slow, soothing breaths.",
                "Acknowledge your emotions with kind words: 'It is okay to feel down right now.'",
                "Wrap yourself in a comfortable blanket, sip a warm beverage, or step into natural light."
            ]
        },
        {
            "category": "Reflective Journaling",
            "title": "Unburden Your Thoughts on Paper",
            "description": "Writing freely without worrying about spelling or grammar helps untangle heavy thoughts from emotional weight.",
            "action_steps": [
                "Write for 5 minutes answering: 'What is the kindest thing I need to hear right now?'",
                "Identify if there is any immediate pressure you can give yourself permission to drop today.",
                "Reach out to a trusted companion, friend, or mentor if you feel comfortable sharing."
            ]
        }
    ],
    "anger": [
        {
            "category": "Physical De-escalation",
            "title": "The 4-7-8 Somatic Reset",
            "description": "Anger elevates adrenaline and heart rate. Conscious somatic breathing activates the parasympathetic nervous system to restore emotional balance.",
            "action_steps": [
                "Inhale quietly through your nose for 4 seconds.",
                "Hold your breath gently for 7 seconds.",
                "Exhale completely and audibly through your mouth for 8 seconds. Repeat 4 times.",
                "Clench and deliberately release your hands, shoulders, and jaw."
            ]
        },
        {
            "category": "Constructive Expression",
            "title": "Channel Frustration Into Clear Boundaries",
            "description": "Anger often points to a crossed boundary or an unmet need. Separating the impulse from the underlying need creates healthy clarity.",
            "action_steps": [
                "Step away from the triggering situation or screen for a 10-minute cooling interval.",
                "Ask yourself: 'What boundary was crossed, and what is the most constructive way to express it?'",
                "Go for a brisk walk or engage in quick physical movement to discharge excess energy."
            ]
        }
    ],
    "fear": [
        {
            "category": "Sensory Grounding",
            "title": "The 5-4-3-2-1 Sensory Grounding Technique",
            "description": "When anxiety or apprehension pulls thoughts into catastrophic future scenarios, sensory grounding anchors you back into the present moment.",
            "action_steps": [
                "Identify 5 things you can see around the room.",
                "Identify 4 things you can physically touch or feel (e.g., fabric, chair, tabletop).",
                "Identify 3 distinct sounds you can hear.",
                "Identify 2 scents you can smell.",
                "Identify 1 taste or sensation inside your mouth."
            ]
        },
        {
            "category": "Cognitive Reframing",
            "title": "Differentiating Control from Uncertainty",
            "description": "Anxiety thrives on uncertainty. Sorting concerns into what is within your direct control helps reduce mental overwhelm.",
            "action_steps": [
                "Draw two columns: 'Things within my direct control' and 'Things outside my control'.",
                "Choose one manageable micro-step you can execute right now for column 1.",
                "Gently repeat: 'I do not have to solve everything today; I only need to take the next step.'"
            ]
        }
    ],
    "surprise": [
        {
            "category": "Mindful Integration",
            "title": "Pause to Process the Unexpected",
            "description": "Surprise interrupts cognitive expectations. Giving your mind a moment to absorb sudden information prevents overwhelm.",
            "action_steps": [
                "Take a deliberate 2-minute pause before reacting or making sudden decisions.",
                "Notice if this surprise opens new opportunities, perspectives, or questions.",
                "Jot down your first honest impressions while they are fresh."
            ]
        },
        {
            "category": "Curiosity & Exploration",
            "title": "Reframe Shock Into Curiosity",
            "description": "Shifting from startled defensiveness to curious observation expands adaptability and resilience.",
            "action_steps": [
                "Ask yourself: 'What is this unexpected moment teaching me?'",
                "Discuss the surprising occurrence with an objective peer to gain an outside view."
            ]
        }
    ],
    "neutral": [
        {
            "category": "Mindful Presence",
            "title": "Nurture Calm and Present-Moment Awareness",
            "description": "Neutral emotional equilibrium is a valuable resting state that allows for clarity, restoration, and steady focus.",
            "action_steps": [
                "Spend 5 minutes stretching or doing mindful breathing at your desk.",
                "Use this steady mental clarity to organize your priorities for the day.",
                "Check in with your physical body: hydrate, rest your eyes, and adjust your posture."
            ]
        },
        {
            "category": "Intentional Living",
            "title": "Set a Gentle Intention for Your Day",
            "description": "In a calm state, you have the greatest freedom to steer your day with intention and ease.",
            "action_steps": [
                "Pick one value (e.g., patience, curiosity, kindness) to embody today.",
                "Take a short walk outdoors without checking your phone."
            ]
        }
    ]
}

MILESTONE3_RECOMMENDATION_BANK = {
    "joy": [
        {
            "title": "Capture Your Happy Moment",
            "description": "Write down what made you happy today.",
            "category": "Journaling"
        },
        {
            "title": "Share Your Happiness",
            "description": "Connect with someone you enjoy spending time with.",
            "category": "Social Wellness"
        }
    ],
    "sadness": [
        {
            "title": "Gentle Journaling",
            "description": "Write about your feelings without judging yourself.",
            "category": "Self Reflection"
        },
        {
            "title": "Take a Short Walk",
            "description": "Consider spending a few minutes outdoors.",
            "category": "Physical Wellness"
        }
    ],
    "anger": [
        {
            "title": "Slow Breathing",
            "description": "Take a few slow, comfortable breaths.",
            "category": "Relaxation"
        }
    ],
    "fear": [
        {
            "title": "Ground Yourself",
            "description": "Notice five things you can see around you.",
            "category": "Mindfulness"
        }
    ],
    "nervousness": [
        {
            "title": "Breathing Exercise",
            "description": "Breathe slowly and comfortably for a few moments.",
            "category": "Relaxation"
        }
    ],
    "gratitude": [
        {
            "title": "Gratitude Journal",
            "description": "Write down three things you appreciate.",
            "category": "Positive Reflection"
        }
    ],
    "neutral": [
        {
            "title": "Explore an Activity",
            "description": "Try a hobby or activity that interests you.",
            "category": "Personal Growth"
        }
    ]
}

MILESTONE3_DEFAULT_RECOMMENDATIONS = [
    {
        "title": "Mindful Pause",
        "description": "Take a moment to notice how you are feeling.",
        "category": "Mindfulness"
    }
]

MILESTONE3_EMOTION_ALIASES = {
    "admiration": "joy",
    "amusement": "joy",
    "approval": "joy",
    "caring": "joy",
    "desire": "joy",
    "excitement": "joy",
    "love": "joy",
    "optimism": "joy",
    "pride": "joy",
    "relief": "joy",
    "disappointment": "sadness",
    "grief": "sadness",
    "remorse": "sadness",
    "annoyance": "anger",
    "disapproval": "anger",
    "disgust": "anger",
    "embarrassment": "fear",
}


def get_milestone3_recommendations(
    emotion_scores: Mapping[str, float]
) -> List[Dict[str, Any]]:
    """Apply Milestone 3's top-three GoEmotions recommendation selection."""
    top_emotions = sorted(
        emotion_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )[:3]
    recommendations = []

    for emotion, score in top_emotions:
        recommendation_key = (
            emotion
            if emotion in MILESTONE3_RECOMMENDATION_BANK
            else MILESTONE3_EMOTION_ALIASES.get(emotion)
        )
        suggestions = MILESTONE3_RECOMMENDATION_BANK.get(recommendation_key)
        if suggestions is None:
            suggestions = MILESTONE3_DEFAULT_RECOMMENDATIONS

        for suggestion in suggestions:
            recommendations.append({
                **suggestion,
                "emotion": emotion,
                "emotion_score": round(float(score), 4)
            })

    unique_recommendations = []
    seen_titles = set()
    for recommendation in recommendations:
        if recommendation["title"] not in seen_titles:
            seen_titles.add(recommendation["title"])
            unique_recommendations.append(recommendation)
    return unique_recommendations


def get_recommendations(primary_emotion: str, sentiment: str) -> List[Dict[str, Any]]:
    """
    Generate tailored well-being recommendations based on primary emotion and sentiment.
    """
    emotion_key = primary_emotion.lower() if primary_emotion.lower() in RECOMMENDATION_CATALOG else "neutral"
    recommendations = RECOMMENDATION_CATALOG.get(emotion_key, RECOMMENDATION_CATALOG["neutral"])
    
    # Return deep copy of recommendations
    return [dict(rec) for rec in recommendations]
