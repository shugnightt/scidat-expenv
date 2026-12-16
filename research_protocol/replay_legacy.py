"""V1 through V8 prompt pairs. The shared final delivery instruction belongs to the caller."""
from pathlib import Path
from string import Formatter

from generation.protocol import validate_pair
from pipeline.io import canonical, hexdigest, read


# The retained fields have their own digest. Each pair_sha256 refers to its full
# historical JSON, including research notes intentionally omitted from the templates.
TEMPLATES = Path(__file__).with_suffix(".json")
TEMPLATES_SHA256 = "5f1fbc12f99b74497a3f69c0096a7e00ae14d99fd3b05337cec26217bd57a5ef"
NOTES = {
    "v01": "V1 compact content and profile. The writer is asked to match source character length closely.",
    "v02": "V2 preserves meaningful repetition. The writer can vary wording and treats length as a guide.",
    "v03": "V2 summary with the V3 writer expanding the synopsis and keeping stable terminology.",
    "v04": "V4 links values to their groups and conditions in the summary. The writer is shared with V3.",
    "v05": "V4 summary with the V5 writer developing genre-specific arguments from supplied evidence.",
    "v06": "V6 adds a line of supporting evidence to the summary. The writer is shared with V5.",
    "v07": "V7 preserves the scope of measurements and the status of claims in both stages.",
    "v08": "V8 pilot candidate clarifies referents in the summary. Its control used the V7 pair.",
}
FIELDS = {
    "summary": {"language", "content_label", "profile_label", "content_length_target", "text"},
    "article": {"language", "source_length", "text"},
}


def _load():
    pairs = read(TEMPLATES)
    if set(pairs) != set(NOTES) or hexdigest(canonical(pairs)) != TEMPLATES_SHA256:
        raise ValueError("Unexpected legacy prompt inventory")
    arms, aliases, seen = {}, {}, {}
    for key, note in NOTES.items():
        pair = pairs[key]
        validate_pair(pair)
        arm = dict(first="max", writer="max", kind="summary")
        for stage, required in FIELDS.items():
            template = pair[stage]
            fields = [name for _, name, _, _ in Formatter().parse(template["text"]) if name is not None]
            if template["system"] or set(fields) != required or fields.count("text") != 1:
                raise ValueError(f"Unexpected {key} {stage} template")
            arm[stage] = {lang: dict(template) for lang in ("ru", "en")}
        identity = canonical(arm)
        if identity in seen:
            aliases[key] = seen[identity]
        else:
            seen[identity] = key
            arms[key] = dict(arm, note=note)
    return arms, aliases


ARMS, ALIASES = _load()
