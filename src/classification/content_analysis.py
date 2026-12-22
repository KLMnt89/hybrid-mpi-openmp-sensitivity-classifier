"""Stage 2: content analysis, from byte entropy and the density of sensitive keywords."""

import re

from .entropy_calc import shannon_entropy

SENSITIVE_KEYWORDS = (
    b"password", b"confidential", b"secret", b"private", b"classified",
    b"proprietary", b"internal", b"restricted", b"financial", b"credit",
)
_WORD = re.compile(rb"[a-z0-9_]+")


def content_score(content: bytes) -> float:
    """0-10: up to 5 points for entropy, up to 5 for keywords (full at 2% of all words)."""
    words = _WORD.findall(content.lower())
    hits = sum(word in SENSITIVE_KEYWORDS for word in words)
    density = 100.0 * hits / len(words) if words else 0.0
    return min(shannon_entropy(content) / 7.5, 1.0) * 5 + min(density / 2.0, 1.0) * 5
