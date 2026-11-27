"""Project DeepPavlov start labels onto original Unicode text."""
from contextlib import contextmanager, ExitStack
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import os
import json
from pathlib import Path
import random
import re
import subprocess

from pipeline.io import canonical, hexdigest, read, save
from .dictionaries import FILES, checked, lookup

ROOT = Path(__file__).resolve().parents[1]
LEXEME = re.compile(r"\w+|[^\w\s]", re.UNICODE)
# The upstream models learn sentence starts on text stripped of .?!,
MODEL_TOKEN = re.compile(r"\w+|[^\w\s.?!,]", re.UNICODE)


def segments(text, spans, tags):
    if len(spans) != len(tags) or any(t not in {"B-Q", "B-S", "O"} for t in tags):
        raise ValueError("SentSeg вернул неполные или неизвестные метки")
    if not text.strip():
        return []
    start = len(text) - len(text.lstrip())
    end = len(text.rstrip())
    positions = [start]
    for (left, _), label in zip(spans[1:], tags[1:]):
        if label == "O":
            continue
        # Keep opening quotes and brackets attached to a tagged first word.
        prefix = left
        while prefix > positions[-1] and text[prefix - 1] in '«“„"([{':
            prefix -= 1
        if prefix > 0 and text[prefix - 1].isspace():
            left = prefix
        if positions[-1] < left < end:
            positions.append(left)
    out = []
    for left, right in zip(positions, positions[1:] + [end]):
        right = left + len(text[left:right].rstrip())
        if right > left:
            out.append([left, right])
    return out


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


@contextmanager
def tagger(lang, synthetic, timeout):
    if synthetic:
        yield lambda words: ["B-S" if i % 7 == 0 else "O" for i in range(len(words))]
        return
    runtime = ROOT / ".runtime" / "sbd"
    python = runtime / lang / "bin" / "python"
    args = [str(python), str(ROOT / "transforms" / "worker.py"), lang, str(runtime / "assets" / lang)]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                          text=True, encoding="utf-8", bufsize=1) as child, ThreadPoolExecutor(1) as io:
        def exchange(words):
            if not words:
                return []
            child.stdin.write(json.dumps({"tokens": words}, ensure_ascii=False) + "\n")
            child.stdin.flush()
            line = child.stdout.readline()
            if not line:
                raise RuntimeError(f"Остановился процесс DeepPavlov {lang}, код {child.poll()}")
            return json.loads(line)["tags"]
        def predict(words):
            try:
                return io.submit(exchange, words).result(timeout=timeout)
            except TimeoutError as exc:
                child.kill()
                raise RuntimeError(f"DeepPavlov {lang}: нет ответа за {timeout} секунд") from exc
        try:
            yield predict
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def prepare(samples, output_dir, config, *, progress, synthetic=False):
    cfg = config.get("transforms", config)
    sf, pf = cfg["shuffle_fraction"], cfg["synonym_fraction"]
    if not (0 <= sf <= 1 and 0 <= pf <= 1):
        raise ValueError("Доли преобразований должны лежать в [0,1]")
    output = {}
    for lang in sorted({s["lang"] for s in samples}):
        candidates = predict = None
        with ExitStack() as stack:
            for sample in (s for s in samples if s["lang"] == lang):
                key = sample["source_id"], sample["origin"]
                text = sample["text"]
                signature = hexdigest(canonical([key, lang, text, cfg, synthetic]))
                path = Path(output_dir) / "transformations" / (signature + ".json")
                if path.exists():
                    row = read(path)
                    checksum = row.pop("payload_sha256", None)
                    if checksum != hexdigest(canonical(row)) or row["signature"] != signature:
                        raise ValueError("Повреждена запись преобразования")
                else:
                    progress("transformations_" + lang, len(output), len(samples), source_id=key[0], origin=key[1])
                    if predict is None:
                        predict = stack.enter_context(tagger(lang, synthetic, cfg["sbd_timeout_seconds"]))
                        candidates = (lambda word: (word + "x",)) if synthetic else lookup(lang, checked(lang))
                    seed = int(hexdigest(canonical([cfg["seed"], *key]))[:16], 16)
                    tokens = list(MODEL_TOKEN.finditer(text))
                    tags = predict([m.group() for m in tokens])
                    bounds = segments(text, [m.span() for m in tokens], tags)
                    shuffled, slots, order = shuffle(text, bounds, sf, random.Random(seed))
                    perturbed, changes, total, selected = substitute(text, pf, random.Random(seed), candidates)
                    row = dict(source_id=key[0], origin=key[1], lang=lang, signature=signature,
                               text_sha256=hexdigest(text.encode()), seed=seed, spans=bounds,
                               shuffled=shuffled, selected_slots=slots, sentence_order=order,
                               moved_slots=sum(i != j for i, j in enumerate(order)),
                               perturbed=perturbed, substitutions=changes, token_count=total,
                               sampled_token_count=selected, lexicon_sha256=None if synthetic else FILES[lang][2])
                    save(path, {**row, "payload_sha256": hexdigest(canonical(row))})
                output[key] = row
                progress("transformations_" + lang, len(output), len(samples))
    return output
