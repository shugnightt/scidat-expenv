"""Length and block screening for the two-stage corpus protocol."""
import re
from typing import Any

SUMMARY_TOO_LONG = "summary_content_exceeds_50_percent_of_source"
SUMMARY_BLOCKS_INVALID = "summary_blocks_invalid"
_SUMMARY_LABEL = re.compile(r"(?<!\w)(Содержание|Профиль|Content|Profile)\s*:", re.IGNORECASE)
_LEGACY_SUMMARY_LABEL = re.compile(r"(?<!\w)(Содержание|Профиль)(?!\w)")


def summary_length_screening(source_text: str, summary: str) -> dict[str, Any]:
    """Measure unambiguous content/profile blocks; cap only content at 50%.

    Explicit RU or EN labels take priority over ordinary words inside blocks.
    Only when no explicit labels exist may unambiguous legacy RU labels omit
    colons. The profile and reasoning tokens never contribute to the ceiling.
    """
    source_chars = len(" ".join(source_text.split()))
    normalized = " ".join(summary.split())
    result = {"normalization": "single_spaces", "source_chars": source_chars,
              "summary_chars": len(normalized), "content_chars": None,
              "profile_chars": None, "content_source_fraction": None,
              "max_source_fraction": 0.5, "blocks_status": "invalid",
              "blocks_error": None, "label_format": None, "reason": SUMMARY_BLOCKS_INVALID}
    labels = list(_SUMMARY_LABEL.finditer(normalized))
    explicit = bool(labels)
    if not explicit:
        labels = list(_LEGACY_SUMMARY_LABEL.finditer(normalized))
    canonical_names = {"содержание": "Содержание", "профиль": "Профиль",
                       "content": "Content", "profile": "Profile"}
    names = [canonical_names[match.group(1).casefold()] for match in labels]
    if explicit:
        ru = any(name in ("Содержание", "Профиль") for name in names)
        en = any(name in ("Content", "Profile") for name in names)
        result["label_format"] = "mixed" if ru and en else "canonical_ru" if ru else "alias_en"
    elif labels:
        result["label_format"] = "legacy_ru"
    names = [{"Content": "Содержание", "Profile": "Профиль"}.get(name, name) for name in names]
    if result["label_format"] == "mixed":
        result["blocks_error"] = "mixed_label_sets"
    elif "Содержание" not in names or "Профиль" not in names:
        result["blocks_error"] = "missing_labels"
    elif len(labels) != 2:
        result["blocks_error"] = "repeated_labels"
    elif names != ["Содержание", "Профиль"]:
        result["blocks_error"] = "wrong_order"
    elif labels[0].start() != 0:
        result["blocks_error"] = "unexpected_preamble"
    else:
        content = normalized[labels[0].end():labels[1].start()].strip()
        profile = normalized[labels[1].end():].strip()
        result.update(content_chars=len(content), profile_chars=len(profile),
                      content_source_fraction=len(content) / source_chars if source_chars else None)
        if not content or not profile:
            result["blocks_error"] = "empty_content" if not content else "empty_profile"
        else:
            result.update(blocks_status="ok",
                          reason=SUMMARY_TOO_LONG if 2 * len(content) > source_chars else None)
    return result
