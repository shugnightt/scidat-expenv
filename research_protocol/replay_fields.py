"""Canonical field headings for the second replay of the V17–28 briefs."""
import re

from .replay_middle import InvalidBrief


_LABELS = {"ru": ("Содержание", "Профиль"), "en": ("Content", "Profile")}
_NAME = r"Содержание|Профиль|Content|Profile"
# Match decorated labels first. A colon may go inside or outside the emphasis.
# Keep the original plain-label boundary so even an embedded duplicate counts.
_FIELD = re.compile(
    rf"(?<!\w)(?:(?P<mark>\*{{1,2}}|_{{1,2}})(?P<styled>{_NAME})"
    rf"(?:\s*:(?P=mark)|(?P=mark)(?:\s*:)?)|(?P<plain>{_NAME})\s*:)",
    re.I,
)
_DIVIDER = re.compile(r"(?:^|\s)(?:-{3,}|_{3,}|\*{3,}|#{1,6})$")


def canonical_brief(summary: str, language: str) -> str:
    """Return a rendering copy of a normalized brief. Preserve both field bodies."""
    if not isinstance(summary, str) or language not in ("ru", "en"):
        raise InvalidBrief("ambiguous_fields")
    labels = _LABELS[language]
    matches = list(_FIELD.finditer(summary))
    if len(matches) != 2 or matches[0].start():
        raise InvalidBrief("ambiguous_fields")
    for label, match in zip(labels, matches):
        if (match["plain"] or match["styled"]).casefold() != label.casefold():
            raise InvalidBrief("ambiguous_fields")
        # Refuse partial matches in unbalanced markup or a glued-on word.
        if match.start() and summary[match.start() - 1] in "*_":
            raise InvalidBrief("ambiguous_fields")
        if match["styled"] and match.end() < len(summary) and not summary[match.end()].isspace():
            raise InvalidBrief("ambiguous_fields")
    first, second = matches
    content = summary[first.end():second.start()].strip()
    profile = summary[second.end():].strip()
    if _DIVIDER.search(content):
        # A flattened separator cannot safely be assigned to either field.
        raise InvalidBrief("ambiguous_fields")
    if not content.strip(" ◇") or not profile.strip(" ◇"):
        raise InvalidBrief("empty_field")
    return f"{labels[0]}: {content} {labels[1]}: {profile}"
