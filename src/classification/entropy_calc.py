"""Stage 4: entropy. Encrypted and compressed content looks random, so its entropy is high."""

import math
from collections import Counter


def shannon_entropy(content: bytes) -> float:
    """H = -sum(p * log2(p)) over byte values, 0-8 bits."""
    total = len(content)
    return -sum(n / total * math.log2(n / total) for n in Counter(content).values())


def entropy_score(content: bytes) -> float:
    """0-10: up to 7 points for entropy, 3 more when almost no byte value repeats."""
    if not content:
        return 0.0
    barely_repeats = len(set(content)) > 0.9 * len(content)
    return min(shannon_entropy(content) / 8.0, 1.0) * 7 + (3.0 if barely_repeats else 0.0)
