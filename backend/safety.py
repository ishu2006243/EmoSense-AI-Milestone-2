import re


_URGENT_RISK_PATTERNS = (
    re.compile(r"\b(?:i(?:'m| am)|i feel|i have been feeling)\s+(?:so\s+)?suicidal\b", re.IGNORECASE),
    re.compile(
        r"\b(?:i have|i'm having|i am having)\s+suicidal thoughts\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i\s+)?(?:want|wanna|wish|plan|intend|am going|might|may|could|will|need)\s+"
        r"(?:to\s+)?(?:die|kill myself|hurt myself|harm myself|end my life|take my(?: own)? life|commit suicide)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:(?:i(?:'m| am)\s+)|(?:i(?:'ve| have)\s+been\s+))?"
        r"(?:thinking|thought)\s+(?:about|of)\s+"
        r"(?:suicide|killing myself|ending my life|hurting myself|harming myself)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i have|i've got|i have got)\s+(?:a\s+)?(?:plan|intent)\s+to\s+"
        r"(?:kill myself|end my life|take my life|commit suicide)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i\s+)?(?:can't|cannot)\s+(?:keep myself safe|stop myself from "
        r"(?:hurting|harming) myself)\b",
        re.IGNORECASE,
    ),
)

_NEGATED_INTENT = re.compile(
    r"\b(?:do not|don't|never|not)\s+(?:(?:really|actually)\s+)?$",
    re.IGNORECASE,
)


def detect_urgent_self_harm_risk(text: str) -> bool:
    """Flag explicit first-person self-harm or suicide-risk expressions."""
    for pattern in _URGENT_RISK_PATTERNS:
        for match in pattern.finditer(text):
            preceding_text = text[max(0, match.start() - 40):match.start()]
            if not _NEGATED_INTENT.search(preceding_text):
                return True
    return False
