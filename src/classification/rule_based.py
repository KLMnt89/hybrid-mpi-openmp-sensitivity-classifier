"""
Stage 1: rule-based detection.

Each rule has its own strength, so a phone number does not weigh as much as a password.
"""

import re

# (pattern, score 0-10), matched against lowercased bytes
RULES = {
    "password": (rb"\bpassword\s*[:=]\s*\S", 10.0),
    "secret marker": (rb"\b(?:secret|classified)\b", 10.0),
    "confidential marker": (rb"\b(?:confidential|restricted)\b", 7.0),
    "social security number": (rb"\b\d{3}-\d{2}-\d{4}\b", 7.0),
    "card number": (rb"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b", 7.0),
    "email address": (rb"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", 3.0),
    "phone number": (rb"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", 3.0),
}
_COMPILED = [(re.compile(pattern), score) for pattern, score in RULES.values()]


def rule_score(content: bytes) -> float:
    """Strength of the strongest rule that matches, or 0."""
    text = content.lower()
    return max((score for pattern, score in _COMPILED if pattern.search(text)), default=0.0)
