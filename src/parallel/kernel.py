"""
The four stages compiled to machine code, with an OpenMP parallel loop over the files.

Python threads cannot speed this up: the interpreter lets one thread run at a time. Compiled by
Numba, the loop runs without the interpreter, and `prange` becomes an OpenMP parallel for.
"""

import math

import numba
import numpy as np
from numba import njit, prange

from ..classification.content_analysis import SENSITIVE_KEYWORDS
from ..classification.metadata_scoring import READABLE_BY_ALL, SENSITIVE_PATHS
from ..classification.pipeline import ALPHA, BETA, GAMMA
from ..classification.rule_based import RULES
from .batch import Batch, pack

# fail instead of quietly using a thread pool that is not OpenMP
numba.config.THREADING_LAYER = "omp"

PASSWORD = RULES["password"][1]
SECRET = RULES["secret marker"][1]
CONFIDENTIAL = RULES["confidential marker"][1]
SSN = RULES["social security number"][1]
CARD = RULES["card number"][1]
EMAIL = RULES["email address"][1]
PHONE = RULES["phone number"][1]

MARKERS = {b"secret": SECRET, b"classified": SECRET, b"confidential": CONFIDENTIAL, b"restricted": CONFIDENTIAL}
KEYWORDS, KEYWORD_STARTS = pack(SENSITIVE_KEYWORDS)
KEYWORD_RULES = np.array([MARKERS.get(word, 0.0) for word in SENSITIVE_KEYWORDS])
PASSWORD_INDEX = SENSITIVE_KEYWORDS.index(b"password")
FOLDERS, FOLDER_STARTS = pack(SENSITIVE_PATHS)

SPACE, DASH, DOT, AT = ord(" "), ord("-"), ord("."), ord("@")
SSN_GROUPS, CARD_GROUPS, PHONE_GROUPS = (3, 2, 4), (4, 4, 4, 4), (3, 3, 4)


@njit(inline="always")
def _lower(c):
    return c + 32 if 65 <= c <= 90 else c


@njit(inline="always")
def _digit(c):
    return 48 <= c <= 57


@njit(inline="always")
def _letter(c):
    return 97 <= _lower(c) <= 122


@njit(inline="always")
def _word(c):
    return _letter(c) or _digit(c) or c == 95


@njit(inline="always")
def _space(c):
    return c == 32 or 9 <= c <= 13


@njit
def _equals(text, a, b, table, starts, k):
    if b - a != starts[k + 1] - starts[k]:
        return False
    for i in range(b - a):
        if _lower(text[a + i]) != table[starts[k] + i]:
            return False
    return True


@njit
def _number(text, i, end, groups, separators, optional):
    """Groups of digits from i, split by one of two separators, ending at a word boundary."""
    for g in range(len(groups)):
        if g > 0:
            if i < end and (text[i] == separators[0] or text[i] == separators[1]):
                i += 1
            elif not optional:
                return False
        for _ in range(groups[g]):
            if i >= end or not _digit(text[i]):
                return False
            i += 1
    return i >= end or not _word(text[i])


@njit
def _email_around(text, at, start, end):
    i = at - 1
    named = False
    while i >= start and (_word(text[i]) or text[i] in (DOT, 37, 43, DASH)):
        named = named or _word(text[i])
        i -= 1
    if not named:
        return False
    i = at + 1
    while i < end and (_letter(text[i]) or _digit(text[i]) or text[i] in (DOT, DASH)):
        if text[i] == DOT and i > at + 1:
            j = i + 1
            while j < end and _letter(text[j]):
                j += 1
            if j - i > 2 and (j >= end or not _word(text[j])):
                return True
        i += 1
    return False


@njit
def _password_value(text, i, end):
    while i < end and _space(text[i]):
        i += 1
    if i >= end or text[i] not in (58, 61):
        return False
    i += 1
    while i < end and _space(text[i]):
        i += 1
    return i < end


@njit
def _rules_and_keywords(text, start, end):
    """The strongest rule, and which share of the words is a sensitive keyword."""
    rule, words, hits = 0.0, 0, 0
    i = start
    while i < end:
        c = text[i]
        if c == AT and rule < EMAIL and _email_around(text, i, start, end):
            rule = EMAIL
        if not _word(c):
            i += 1
            continue
        if _digit(c):
            if rule < SSN and _number(text, i, end, SSN_GROUPS, (DASH, DASH), False):
                rule = SSN
            if rule < CARD and _number(text, i, end, CARD_GROUPS, (SPACE, DASH), True):
                rule = CARD
            if rule < PHONE and _number(text, i, end, PHONE_GROUPS, (DASH, DOT), True):
                rule = PHONE
        first = i
        while i < end and _word(text[i]):
            i += 1
        words += 1
        for k in range(len(KEYWORD_RULES)):
            if _equals(text, first, i, KEYWORDS, KEYWORD_STARTS, k):
                hits += 1
                rule = max(rule, KEYWORD_RULES[k])
                if k == PASSWORD_INDEX and _password_value(text, i, end):
                    rule = max(rule, PASSWORD)
                break
    return rule, 100.0 * hits / words if words else 0.0


@njit
def _entropy(text, start, end):
    counts = np.zeros(256, dtype=np.int64)
    for i in range(start, end):
        counts[text[i]] += 1
    entropy, distinct = 0.0, 0
    for n in counts:
        if n:
            distinct += 1
            p = n / (end - start)
            entropy -= p * math.log2(p)
    return entropy, distinct


@njit
def _in_sensitive_folder(paths, start, end):
    for k in range(len(FOLDER_STARTS) - 1):
        length = FOLDER_STARTS[k + 1] - FOLDER_STARTS[k]
        for i in range(start, end - length + 1):
            if _equals(paths, i, i + length, FOLDERS, FOLDER_STARTS, k):
                return True
    return False


@njit(parallel=True)
def _classify(content, content_starts, paths, path_starts, permissions, privileged):
    scores = np.empty((len(permissions), 5))
    for f in prange(len(permissions)):
        start, end = content_starts[f], content_starts[f + 1]
        rule, density = _rules_and_keywords(content, start, end)
        entropy, distinct = _entropy(content, start, end)
        text = min(entropy / 7.5, 1.0) * 5 + min(density / 2.0, 1.0) * 5
        random = min(entropy / 8.0, 1.0) * 7 + (3.0 if distinct > 0.9 * (end - start) else 0.0)
        metadata = 5.0 if _in_sensitive_folder(paths, path_starts[f], path_starts[f + 1]) else 0.0
        if not permissions[f] & READABLE_BY_ALL:
            metadata += 3.0
        if privileged[f]:
            metadata += 2.0
        scores[f, 0] = rule
        scores[f, 1] = text
        scores[f, 2] = metadata
        scores[f, 3] = random
        scores[f, 4] = max(rule, ALPHA * text + BETA * metadata + GAMMA * random)
    return scores


def classify(batch: Batch, threads: int) -> np.ndarray:
    """One row per file: rule, content, metadata, entropy and final score."""
    numba.set_num_threads(threads)
    return _classify(
        batch.content, batch.content_starts, batch.paths, batch.path_starts,
        batch.permissions, batch.privileged,
    )
