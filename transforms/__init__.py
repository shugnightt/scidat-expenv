"""Reproducible SaT sentence permutations and lexical substitutions."""
from contextlib import ExitStack
from pathlib import Path
import random
import re
import time

from pipeline.io import canonical, filehash, hexdigest, read, save
from pipeline.profiling import enabled, span
from .dictionaries import FILES, checked, lookup
from .sat import ASSETS, original_spans, runtime_identity, segmenter

LEXEME = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def shuffle(text, bounds, fraction, rng):
    chosen = sorted(rng.sample(range(len(bounds)), round(len(bounds) * fraction)))
    order = list(range(len(bounds)))
    for target, source in zip(chosen, reversed(chosen)):
        order[target] = source
    if len(bounds) < 2:
        return None, chosen, order
    pieces, pos = [], 0
    for (lo, hi), index in zip(bounds, order):
        a, b = bounds[index]
        pieces.extend((text[pos:lo], text[a:b]))
        pos = hi
    return "".join(pieces) + text[pos:], chosen, order


def substitute(text, fraction, rng, candidates):
    tokens = list(LEXEME.finditer(text))
    selected = rng.sample(range(len(tokens)), round(len(tokens) * fraction))
    replacements = []
    for i in selected:
        match = tokens[i]
        word = match.group()
        if word.isalpha():
            options = candidates(word.lower())
            if options:
                new = rng.choice(options)
                if word.istitle():
                    new = new.capitalize()
                elif word.isupper():
                    new = new.upper()
                if new != word:
                    replacements.append([match.start(), match.end(), new])
    replacements.sort()
    output, cursor = [], 0
    for lo, hi, new in replacements:
        output.extend((text[cursor:lo], new))
        cursor = hi
    return ("".join(output) + text[cursor:] if replacements else None,
            replacements, len(tokens), len(selected))


def profiled_substitute(text, fraction, rng, candidates):
    # A single record per document keeps metrics bounded even for long articles.
    with span("transforms.substitute") as metrics:
        if not enabled():
            return substitute(text, fraction, rng, candidates)
        calls = lookup_ns = 0
        def timed_lookup(word):
            nonlocal calls, lookup_ns
            calls += 1
            started = time.perf_counter_ns()
            try:
                return candidates(word)
            finally:
                lookup_ns += time.perf_counter_ns() - started
        try:
            return substitute(text, fraction, rng, timed_lookup)
        finally:
            metrics.update(lookup_calls=calls, lookup_seconds=lookup_ns / 1e9)


def synthetic_split(text):
    """A deterministic offline stand-in used by the synthetic CLI and unit tests."""
    words = list(re.finditer(r"\w+|[^\w\s.?!,]", text))
    offsets = [0, *(word.start() for word in words[7::7]), len(text)]
    return [text[a:b] for a, b in zip(offsets, offsets[1:])]


def prepare(samples, output_dir, config, *, progress, synthetic=False, previous=None):
    cfg = config.get("transforms", config)
    sf, pf = cfg["shuffle_fraction"], cfg["synonym_fraction"]
    if not (0 <= sf <= 1 and 0 <= pf <= 1):
        raise ValueError("Доли преобразований должны лежать в [0,1]")
    requested_device = config.get("measurement", {}).get("device", "auto")
    runtime = {"device": "synthetic"} if synthetic else runtime_identity(requested_device)
    module = Path(__file__).parent
    method = hexdigest(canonical({
        "assets": None if synthetic else ASSETS, "settings": cfg, "runtime": runtime,
        "code": {name: filehash(module / name) for name in ("__init__.py", "sat.py", "dictionaries.py")},
        "lexicons": {} if synthetic else {lang: spec[2] for lang, spec in FILES.items()},
    }))
    output = {}
    predict = None
    first = True
    dictionaries = {}
    with ExitStack() as stack:
        for sample in sorted(samples, key=lambda item: item["lang"]):
            key = sample["source_id"], sample["origin"]
            text, lang = sample["text"], sample["lang"]
            if lang not in FILES:
                raise ValueError(f"Unsupported document language {lang}")
            with span("transforms.document", source_id=key[0], origin=key[1], lang=lang, synthetic=synthetic):
                with span("transforms.checkpoint_key"):
                    digest = hexdigest(text.encode("utf-8"))
                    signature = hexdigest(canonical([method, key, lang, digest]))
                    relative = Path("transformations") / (signature + ".json")
                    dest = Path(output_dir) / relative
                    saved = dest
                    if not saved.exists() and previous is not None:
                        saved = Path(previous) / relative
                if saved.is_file():
                    with span("transforms.reuse_checkpoint"):
                        checkpoint = read(saved)
                        row = dict(checkpoint)
                        checksum = row.pop("payload_sha256", None)
                        if (checksum != hexdigest(canonical(row)) or row.get("signature") != signature
                                or row.get("text_sha256") != digest):
                            raise ValueError("Повреждена запись преобразования")
                        if saved != dest:
                            save(dest, checkpoint)
                else:
                    progress("transformations_" + lang, len(output), len(samples), source_id=key[0], origin=key[1])
                    if predict is None:
                        with span("transforms.sbd_model_load", device=runtime["device"], synthetic=synthetic):
                            predict = synthetic_split if synthetic else stack.enter_context(segmenter(runtime["device"]))
                    if lang not in dictionaries:
                        with span("transforms.lexicon_open", lang=lang):
                            dictionaries[lang] = ((lambda word: (word + "x",)) if synthetic
                                                  else lookup(lang, checked(lang)))
                    seed = int(hexdigest(canonical([cfg["seed"], *key]))[:16], 16)
                    with span("transforms.sbd_infer", scope="first" if first else "warm", chars=len(text)):
                        parts = predict(text)
                    first = False
                    with span("transforms.project_boundaries"):
                        bounds = original_spans(text, parts)
                    with span("transforms.shuffle", sentences=len(bounds)):
                        shuffled, slots, order = shuffle(text, bounds, sf, random.Random(seed))
                    perturbed, changes, total, selected = profiled_substitute(
                        text, pf, random.Random(seed), dictionaries[lang])
                    row = dict(source_id=key[0], origin=key[1], lang=lang, signature=signature,
                               method_sha256=method, segmenter="synthetic" if synthetic else "sat-3l-sm",
                               text_sha256=digest, seed=seed, spans=bounds, sentence_count=len(bounds),
                               shuffled=shuffled, selected_slots=slots, sentence_order=order,
                               moved_slots=sum(i != j for i, j in enumerate(order)),
                               shuffled_sha256=hexdigest(shuffled.encode()) if shuffled is not None else None,
                               perturbed=perturbed, substitutions=changes, token_count=total,
                               perturbed_sha256=hexdigest(perturbed.encode()) if perturbed is not None else None,
                               sampled_token_count=selected, lexicon_sha256=None if synthetic else FILES[lang][2])
                    with span("transforms.write_checkpoint"):
                        save(dest, {**row, "payload_sha256": hexdigest(canonical(row))})
                output[key] = row
                progress("transformations_" + lang, len(output), len(samples))
    return output
