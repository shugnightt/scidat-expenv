"""Adapters for the ten original releases in the first half of Table 3."""
import hashlib
import io
import pickle
import pickletools
from pathlib import Path

from .sampling import stream_jsonl
from .data_b import _language, _table


def _entry(name, source, revision, splits, note):
    return {"name": name, "source": source, "revision": revision,
            "expected_splits": splits.split(), "protocol": note, "notes": note}


CATALOG = {
    "gpt2": _entry("GPT-2", "https://github.com/openai/gpt-2-output-dataset", "output-dataset/v1",
                   "train validation test", "WebText and four size-specific outputs. Plain decoding is an assumption."),
    "hc3": _entry("HC3", "https://github.com/Hello-SimpleAI/chatgpt-comparison-detection", "HC3 2023 English",
                  "train test", "English, unfiltered full answers only. Raw HC3 all.jsonl alone has no test split."),
    "ghostbuster": _entry("GhostBuster", "https://github.com/vivek3141/ghostbuster-data", "NAACL 2024 data",
                         "unspecified", "Three English domains. Survey test membership is unresolved."),
    "mgtbench": _entry("MGTBench", "https://github.com/xinleihe/MGTBench", "CCS 2024 Essay, WP, Reuters",
                       "unspecified", "Per-generator binary splits differ. A combined survey test is unresolved."),
    "mage": _entry("MAGE", "https://huggingface.co/datasets/yaful/MAGE", "342663f0a2b775455c023f5d36a1341ff0ec5402",
                   "train validation test", "Standard test.csv. MAGE uses 1 for human and 0 for machine."),
    "m4": _entry("M4", "https://github.com/mbzuai-nlp/M4", "original M4, EACL 2024",
                 "unspecified", "English only. The original paired release has no unique survey test partition."),
    "outfox": _entry("OutFox", "https://github.com/ryuryukke/OUTFOX", "AAAI 2024 original essays",
                     "train validation test", "English student essays and three original model outputs, no attack variants."),
    "tweepfake": _entry("TweepFake", "https://github.com/tizfa/tweepfake_deepfake_text_detection",
                       "TweepFake original CSV splits", "train validation test", "English tweets, human versus all bot types."),
    "semeval24-mono": _entry("SemEval24 Mono", "https://github.com/mbzuai-nlp/SemEval2024-task8",
                            "SemEval 2024 task 8 A monolingual", "train validation test", "English subtask A gold labels."),
    "semeval24-multi": _entry("SemEval24 Multi", "https://github.com/mbzuai-nlp/SemEval2024-task8",
                             "SemEval 2024 task 8 A multilingual", "train validation test", "Subtask A multilingual gold labels."),
}


def _row(doc_id, text, label, split, language="en", **meta):
    if not isinstance(text, str):
        raise ValueError(f"{doc_id}: expected original text, got {type(text).__name__}")
    return dict(id=str(doc_id), text=text, label=label, split=split, language=language, **meta)


def iter_records(dataset_id, root):
    root = Path(root)
    if dataset_id not in CATALOG:
        raise ValueError(f"Unknown dataset {dataset_id!r}")
    yield from _READERS[dataset_id](dataset_id, root)


_SPLITS = {"train": "train", "valid": "validation", "test": "test"}


def _csv(path, delimiters=","):
    delimiter = delimiters
    if len(delimiters) > 1:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            delimiter = max(delimiters, key=stream.readline().count)
    yield from enumerate(_table(path, delimiter))


def _parts(root, filenames):
    seen = False
    for split, filename in filenames:
        path = root / filename
        if path.is_file():
            seen = True
            yield split, path
    if not seen:
        raise FileNotFoundError(f"{root}: no recognized release files; see DATA_A.md")


def _binary(value, *, human="0", machine="1"):
    labels = {human: "human", machine: "machine"}
    key = str(value).strip().lower()
    if key not in labels:
        raise ValueError(f"Unknown reference label: {value!r}")
    return labels[key]


def _gpt2(slug, root):
    models = ("webtext", "small-117M", "medium-345M", "large-762M", "xl-1542M")
    filenames = [(split, f"webtext.{part}.jsonl") for part, split in _SPLITS.items()]
    for split, webtext in _parts(root, filenames):
        for model in models:
            path = webtext.with_name(webtext.name.replace("webtext.", model + ".", 1))
            for idx, row in enumerate(stream_jsonl(path)):
                yield _row(f"{model}/{row.get('id', idx)}", row["text"],
                           "human" if model == "webtext" else "machine", split, generator=model)


def _hc3(slug, root):
    native = [(split, f"en_{split}.csv") for split in ("train", "test")]
    if any((root / filename).is_file() for _, filename in native):
        if (root / "all.jsonl").exists():
            raise ValueError("HC3: choose the English unfiltered-full split release or the raw corpus")
        for split, path in _parts(root, native):
            for i, row in _csv(path):
                label = _binary(row["label"])
                yield _row(f"{path.name}/{i}", row["answer"], label, split, source=row.get("source"))
        return
    for i, row in enumerate(stream_jsonl(root / "all.jsonl")):
        for label, key in (("human", "human_answers"), ("machine", "chatgpt_answers")):
            if not isinstance(row[key], list):
                raise ValueError(f"HC3 row {i}: expected a list of {key}")
            for j, text in enumerate(row[key]):
                yield _row(f"{i}/{key}/{j}", text, label, "unspecified", source=row["source"])


def _ghostbuster(slug, root):
    generators = ("human", "gpt", "claude", "gpt_prompt1", "gpt_prompt2", "gpt_writing", "gpt_semantic")
    for domain in ("essay", "reuter", "wp"):
        for generator in generators:
            folder = root / domain / generator
            paths = [p for p in sorted(folder.rglob("*.txt"))
                     if "logprobs" not in p.relative_to(folder).parts]
            if not paths:
                raise FileNotFoundError(f"GhostBuster: missing documents in {folder}")
            for path in paths:
                with path.open(encoding="utf-8", newline="") as stream:
                    yield _row(path.relative_to(root).as_posix(), stream.read(),
                               "human" if generator == "human" else "machine",
                               "unspecified", domain=domain, generator=generator)


def _mgtbench(slug, root):
    # Each file is wide: one original human response and separate generated responses.
    generators = ("ChatGLM", "Dolly", "ChatGPT-turbo", "GPT4All", "StableLM", "Claude")
    for domain in ("Essay", "WP", "Reuters"):
        path = root / f"{domain}_LLMs.csv"
        for i, row in _csv(path):
            # The attribution loader explicitly omits a separate ChatGPT column.
            # Retain this original column when delivered, independently of ChatGPT-turbo.
            columns = ("human", *generators, "ChatGPT") if "ChatGPT" in row else ("human", *generators)
            for source in columns:
                yield _row(f"{domain}/{i}/{source}", row[source], "human" if source == "human" else "machine",
                           "unspecified", domain=domain, generator=source)


def _mage(slug, root):
    for split, path in _parts(root, [(s, f"{p}.csv") for p, s in _SPLITS.items()]):
        for i, row in _csv(path):
            yield _row(f"{path.name}/{i}", row["text"], _binary(row["label"], human="1", machine="0"),
                       split, source=row.get("src"))


def _m4(slug, root):
    # Do not infer EN from a missing language field in a multilingual release.
    domains = {"arxiv", "peerread", "wikipedia", "wikihow", "reddit"}
    generators = {"chatgpt", "davinci", "davinci003", "davinci-003", "cohere", "dolly", "dolly-v2", "bloomz"}
    files = []
    for path in sorted(root.glob("*.jsonl")):
        domain, sep, generator = path.stem.lower().partition("_")
        if domain in domains and sep:
            if generator not in generators:
                raise ValueError(f"{path.name}: unsupported M4 generator variant; verify the release")
            files.append((path, domain, generator))
    if not files:
        raise FileNotFoundError(f"{root}: expected original EN domain_generator.jsonl files")
    human_ids = set()
    for path, domain, generator in files:
        for i, row in enumerate(stream_jsonl(path)):
            paired_ids = []
            for label, field in (("human", "human_text"), ("machine", "machine_text")):
                value = row[field]
                pieces = value if isinstance(value, list) else [value]
                if not pieces:
                    raise ValueError(f"{path.name} row {i}: empty {field} list")
                for j, text in enumerate(pieces):
                    locator = f"{path.name}/{i}/{field}/{j}"
                    if not isinstance(text, str):
                        raise ValueError(f"{locator}: expected a string")
                    if label == "human":
                        doc_id = f"{domain}/human/" + hashlib.sha256(text.encode("utf-8")).hexdigest()
                        paired_ids.append(doc_id)
                        if doc_id not in human_ids:
                            human_ids.add(doc_id)
                            yield _row(doc_id, text, label, "unspecified", domain=domain, first_record=locator)
                    else:
                        yield _row(locator, text, label, "unspecified", domain=domain, generator=generator,
                                   paired_human_ids=list(paired_ids))


class _PlainDataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Object constructors are not permitted in essay archives")


def _essay_list(path):
    # Only primitive list-of-strings opcodes used by the official data are admitted.
    allowed = {"PROTO", "FRAME", "MARK", "STOP", "EMPTY_LIST", "LIST", "APPEND", "APPENDS",
               "UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "MEMOIZE",
               "PUT", "BINPUT", "LONG_BINPUT", "GET", "BINGET", "LONG_BINGET"}
    data = path.read_bytes()
    for opcode, _, _ in pickletools.genops(data):
        if opcode.name not in allowed:
            raise ValueError(f"{path.name}: unsupported pickle opcode {opcode.name}")
    items = _PlainDataUnpickler(io.BytesIO(data)).load()
    if not isinstance(items, list) or not all(isinstance(text, str) for text in items):
        raise ValueError(f"{path.name}: expected a list of essays")
    return items


def _outfox(slug, root):
    generators = ("chatgpt", "text_davinci_003", "flan_t5_xxl")
    for split, first in _parts(root, [(s, f"chatgpt/{p}/{p}_humans.pkl") for p, s in _SPLITS.items()]):
        part = first.parent.name
        humans = _essay_list(first)
        for i, text in enumerate(humans):
            yield _row(f"{part}/human/{i}", text, "human", split)
        for generator in generators:
            folder = root / generator / part
            other_humans = folder / f"{part}_humans.pkl"
            if other_humans != first and other_humans.exists() and _essay_list(other_humans) != humans:
                raise ValueError(f"{other_humans}: differing human essays across generators")
            machine = _essay_list(folder / f"{part}_lms.pkl")
            if len(machine) != len(humans):
                raise ValueError(f"OutFox {generator} {part}: different human and machine list lengths")
            for i, text in enumerate(machine):
                yield _row(f"{part}/{generator}/{i}", text, "machine", split, generator=generator)


def _tweepfake(slug, root):
    splits = [(s, p + ".csv") for p, s in _SPLITS.items()]
    if (root / "validation.csv").exists():
        if (root / "valid.csv").exists():
            raise ValueError("TweepFake: ambiguous validation split")
        splits = [(s, "validation.csv" if s == "validation" else name) for s, name in splits]
    for split, path in _parts(root, splits):
        for i, row in _csv(path, delimiters=",;"):
            label = _binary(row["account.type"], human="human", machine="bot")
            yield _row(f"{path.name}/{i}", row["text"], label, split, generator=row.get("class_type"))


def _semeval(slug, root):
    track = "monolingual" if slug.endswith("-mono") else "multilingual"
    parts = [("train", f"subtaskA_train_{track}.jsonl"), ("validation", f"subtaskA_dev_{track}.jsonl"),
             ("test", f"subtaskA_{track}.jsonl")]
    for split, path in _parts(root, parts):
        supplemental = root / "additional_information" / path.name
        rows = stream_jsonl(path)
        if split == "test" and track == "multilingual" and supplemental.is_file():
            rows = _semeval_languages(rows, stream_jsonl(supplemental))
        gold_path = root / f"subtaskA_{track}_gold.jsonl"
        gold = {}
        if split == "test" and gold_path.exists():
            for answer in stream_jsonl(gold_path):
                key = str(answer["id"])
                if key in gold:
                    raise ValueError(f"Duplicate gold ID {key}")
                gold[key] = _binary(answer["label"])
        join = split == "test" and gold_path.exists()
        for row in rows:
            key = row["id"]
            if type(key) not in (str, int) or not str(key).strip():
                raise ValueError("SemEval requires a nonempty native ID")
            label = _binary(row["label"]) if "label" in row else None
            if join:
                if str(key) not in gold:
                    raise ValueError(f"{path}: missing gold ID {key}")
                ref = gold.pop(str(key))
                if label is not None and label != ref:
                    raise ValueError(f"Conflicting SemEval label for {key}")
                label = ref
            if label is None:
                raise ValueError(f"SemEval {key}: official gold labels required")
            lang = _language(row.get("language", row.get("lang", "en" if track == "monolingual" else "und")))
            if track == "monolingual" and lang != "en":
                raise ValueError(f"{path}: non-English document in the monolingual track")
            yield _row(key, row["text"], label, split, lang, source=row.get("source"))
        if gold:
            raise ValueError(f"{path}: unmatched gold IDs")


def _semeval_languages(records, metadata):
    domain_languages = {"outfox":"en","italian":"it","german":"de","arabic":"ar"}
    for row, other in zip(records, metadata, strict=True):
        if (row["text"] != other["text"] or row["label"] != other["label"]
                or "id" in other and str(other["id"]) != str(row["id"])):
            raise ValueError("SemEval official supplemental text or gold mismatch")
        lang = domain_languages.get(other["domain"])
        if not lang or row.get("language",lang) != lang:
            raise ValueError("Unexpected SemEval supplemental language")
        yield {**row, "language":lang, "source":other["domain"]}


_READERS = {"gpt2": _gpt2, "hc3": _hc3, "ghostbuster": _ghostbuster, "mgtbench": _mgtbench,
            "mage": _mage, "m4": _m4, "outfox": _outfox, "tweepfake": _tweepfake,
            "semeval24-mono": _semeval, "semeval24-multi": _semeval}
