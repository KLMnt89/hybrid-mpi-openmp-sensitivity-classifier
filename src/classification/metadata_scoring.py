"""Stage 3: metadata, from where a file lives, who may read it and who owns it."""

SENSITIVE_PATHS = (
    b"/confidential/", b"/secret/", b"/private/", b"/internal/", b"/financial/", b"/finance/",
    b"/legal/", b"/hr/", b"/executive/", b"/classified/", b"/proprietary/",
)
PRIVILEGED_OWNERS = {"admin", "root", "executive", "ceo"}
READABLE_BY_ALL = 0o004


def metadata_score(path: bytes, permissions: int, privileged_owner: bool) -> float:
    """0-10: 5 for a sensitive folder, 3 if others cannot read it, 2 for a privileged owner."""
    lowered = path.lower()
    score = 5.0 if any(folder in lowered for folder in SENSITIVE_PATHS) else 0.0
    if not permissions & READABLE_BY_ALL:
        score += 3.0
    if privileged_owner:
        score += 2.0
    return score
