"""Unicode source positions and auditable dictionary perturbations."""
import re
import unicodedata


JOINERS = "-\u2010\u2011'\u2019\u02bc"
GRAMMAR = {"id": "scidat_letters_marks_v1", "joiners": JOINERS,
           "lookup_normalization": "NFC casefold", "unicode_version": unicodedata.unidata_version,
           "identifiers": "skip alphanumeric and underscore runs"}


def word_spans(text):
    """Scan once. Modifier-letter apostrophes count as joiners only between letters."""
    def kind(ch):
        if ch in JOINERS:
            return "J"
        return "_" if ch == "_" else unicodedata.category(ch)[0]

    i = 0
    while i < len(text):
        if kind(text[i]) not in ("L", "N", "_"):
            i += 1
            continue
        start = i
        identifier = False
        while i < len(text):
            char = kind(text[i])
            if char in ("L", "M", "N", "_"):
                identifier |= char in ("N", "_")
                i += 1
            elif (char == "J" and i + 1 < len(text) and kind(text[i-1]) in ("L", "M")
                  and kind(text[i+1]) == "L"):
                i += 1
            else:
                break
        if not identifier:
            yield start, i


def normalized(word):
    return unicodedata.normalize("NFC", word.casefold())


def options_for(word, lookup):
    if word.isupper():
        restore = str.upper
    elif word.islower():
        restore = str.lower
    elif word[0].isupper() and word[1:] == word[1:].lower():
        restore = str.capitalize
    else:
        return ()
    original = normalized(word)
    choices = set()
    for candidate in lookup(original):
        replacement = restore(unicodedata.normalize("NFC", candidate.replace("_", " ").strip()))
        if replacement and normalized(replacement) != original:
            choices.add(replacement)
    return tuple(sorted(choices))


def inventory(text, lookup):
    positions = list(word_spans(text))
    available = {}
    for i, (start, end) in enumerate(positions):
        choices = options_for(text[start:end], lookup)
        if choices:
            available[i] = choices
    return positions, available


def substitute_available(text, positions, available, fraction, rng, *, density=None):
    n, a = len(positions), len(available)
    target = round(a * fraction) if density is None else (density*n + 500)//1000
    achievable = 1 <= target <= a
    chosen = sorted(rng.sample(list(available), target)) if achievable else []
    changes, chunks, cursor = [], [], 0
    for i in chosen:
        start, end = positions[i]
        replacement = rng.choice(available[i])
        if text[start:end] == replacement:
            raise ValueError("Selected dictionary candidate leaves the position unchanged")
        changes.append([start, end, replacement])
        chunks.extend((text[cursor:start], replacement))
        cursor = end
    k = len(changes)
    trace = {"N": n, "A": a, "target_k": target, "selected": len(chosen), "k": k,
             "A_over_N": a/n if n else None, "k_over_A": k/a if a else None,
             "k_over_N": k/n if n else None, "selected_positions": chosen,
             "substitutions": changes, "target_density": density, "reason": None}
    if not achievable:
        trace["reason"] = ("fixed_density_unattainable" if density is not None else
                           "no_eligible_dictionary_positions" if not a else "rounded_count_zero")
        return None, trace
    return "".join(chunks) + text[cursor:], trace


def public_substitute(text, fraction, rng, first_lemma):
    """Preserve underscores and case returned by the first lemma, as in the EN script."""
    elements = list(re.finditer(r"\S+", text))
    selected, changes, words = [], [], []
    for index, match in enumerate(elements):
        word = match.group()
        replacement = word
        if rng.random() < fraction:
            selected.append(index)
            replacement = first_lemma(word) or word
            if replacement != word:
                changes.append([*match.span(), replacement])
        words.append(replacement)
    transformed = " ".join(words)
    return transformed, {"N": len(words), "selected_positions": selected, "selected": len(selected),
                         "k": len(changes), "substitutions": changes,
                         "whitespace_only": transformed != text and not changes,
                         "identity_transform": transformed == text}
