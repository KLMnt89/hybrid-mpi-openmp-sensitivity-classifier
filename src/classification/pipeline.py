"""
The four stages and how they combine: S = max(S_rule, a*S_content + b*S_metadata + g*S_entropy)

This is the readable reference. `src/parallel/kernel.py` is the compiled version that the
benchmark runs; `tests/test_kernel.py` checks that both give the same answer.
"""

from ..utils.data_structures import ClassificationResult, FileMetadata, SensitivityLevel
from .content_analysis import content_score
from .entropy_calc import entropy_score
from .metadata_scoring import PRIVILEGED_OWNERS, metadata_score
from .rule_based import rule_score

ALPHA, BETA, GAMMA = 0.4, 0.35, 0.25
# lowest score of INTERNAL, CONFIDENTIAL and SECRET
THRESHOLDS = (3.0, 6.0, 8.5)


def level_of(score: float) -> SensitivityLevel:
    return SensitivityLevel(sum(score >= limit for limit in THRESHOLDS))


def classify_file(file: FileMetadata) -> ClassificationResult:
    content = file.content.encode("utf-8", errors="ignore")
    rule = rule_score(content)
    text = content_score(content)
    metadata = metadata_score(
        file.path.encode("utf-8", errors="ignore"),
        file.permissions,
        file.owner in PRIVILEGED_OWNERS,
    )
    entropy = entropy_score(content)
    final = max(rule, ALPHA * text + BETA * metadata + GAMMA * entropy)
    return ClassificationResult(
        filename=file.filename,
        rule_score=rule,
        content_score=text,
        metadata_score=metadata,
        entropy_score=entropy,
        final_score=final,
        sensitivity_level=level_of(final),
    )
