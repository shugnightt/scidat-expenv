"""Readers for the original shared-task releases in rows 11–20."""

import csv
from pathlib import Path

from .sampling import stream_jsonl


AUTEX = "https://huggingface.co/datasets/symanto/autextification2023"
MGT = "https://github.com/mbzuai-nlp/COLING-2025-Workshop-on-MGT-Detection-Task1"
TRACE = "https://huggingface.co/datasets/iitolstykh/LLMTrace_classification"


def _entry(name, source, revision, splits, note):
    return {"name": name, "source": source, "revision": revision,
            "expected_splits": splits.split(), "protocol": note, "notes": note}


CATALOG = {
    "ruatd": _entry("RuATD", "https://www.kaggle.com/competitions/ruatd-2022-bi",
                    "Dialogue 2022 binary", "train validation test",
                    "Полный тест включает публичную и приватную части. Нужна эталонная разметка H/M."),
    "dagpap22": _entry("DAGPap22", "https://www.kaggle.com/competitions/detecting-generated-scientific-papers",
                       "SDP at COLING 2022", "train test",
                       "Английские научные фрагменты. 5,327 документов train и 21,310 test по данным организаторов."),
    "pan24": _entry("PAN24", "https://pan.webis.de/clef24/pan24-web/generated-content-analysis.html",
                    "PAN at CLEF 2024, news", "bootstrap test_pair_occurrence",
                    "Основной тест образован из 272 человеческих статей. Повтор статьи в разных парах "
                    "не добавляет независимый документ. Порог 500 human недостижим."),
    "autex23-eng": _entry("AuTex23 Eng", AUTEX, "737e99bb54a938366b8b2be72db520ae97fac03d",
                          "train test", "Subtask 1, английский язык, метки human/generated."),
    "autex23-esp": _entry("AuTex23 Esp", AUTEX, "737e99bb54a938366b8b2be72db520ae97fac03d",
                          "train test", "Subtask 1, испанский язык, метки human/generated."),
    "iberautex": _entry("IberAuTex", "https://huggingface.co/datasets/Genaios/iberautextification",
                        "5c1c380eb27b7a73bb75ee6239ff25db10c144ae", "train test",
                        "Subtask 1, все шесть языков в одном тесте. Сохранены исходные доли."),
    "mgt1-mono": _entry("MGT-1 Mono", MGT, "Gold release 2024-11-07, Subtask A",
                        "train validation dev-test test", "Англоязычный финальный тест, 73,941 запись."),
    "mgt1-multi": _entry("MGT-1 Multi", MGT, "Gold release 2024-11-07, Subtask B",
                         "train validation dev-test test", "Финальный тест, 151,425 записей, 15 языков."),
    "llmtrace-en": _entry("LLMTrace (EN)", TRACE, "252e21e3dca713bc82bc3c1ef73bf533d7c9fc7e",
                         "train validation test", "Классификация, lang=eng. Объём выборки для таблицы 2 неизвестен."),
    "llmtrace-ru": _entry("LLMTrace (RU)", TRACE, "252e21e3dca713bc82bc3c1ef73bf533d7c9fc7e",
                         "train validation test", "Классификация, lang=ru. Объём выборки для таблицы 2 неизвестен."),
}

_NUMERIC = {"0": "human", "1": "machine"}
_TEXTUAL = {"human": "human", "generated": "machine"}
_LANGUAGES = {
    "english": "en", "eng": "en", "russian": "ru", "spanish": "es", "basque": "eu",
    "galician": "gl", "portuguese": "pt", "catalan": "ca", "arabic": "ar",
    "chinese": "zh", "bulgarian": "bg", "urdu": "ur", "indonesian": "id",
    "italian": "it", "german": "de", "dutch": "nl", "hebrew": "he", "hindi": "hi",
    "japanese": "ja", "kazakh": "kk", "norwegian": "no", "vietnamese": "vi",
    "ukrainian": "uk", "czech": "cs", "swedish": "sv",
}


def _label(value, mapping):
    try:
        return mapping[str(value).strip()]
    except KeyError as exc:
        raise ValueError(f"Unknown binary reference label {value!r}") from exc


def _language(value):
    if value is None or value == "":
        return "und"
    value = str(value).strip().lower()
    value = _LANGUAGES.get(value, value)
    if value != "und" and not (len(value) == 2 and value.isascii() and value.isalpha()):
        raise ValueError(f"Unrecognized language code {value!r}")
    return value


def _record(doc_id, text, label, lang, split, **metadata):
    if doc_id is None or isinstance(doc_id, bool) or not str(doc_id).strip():
        raise ValueError("Missing or invalid native document ID")
    if not isinstance(text, str):
        raise ValueError(f"Non-text content in {doc_id}")
    return {"id": str(doc_id), "text": text, "label": label, "language": lang,
            "split": split, **{k: v for k, v in metadata.items() if v is not None}}


def _table(path, separator):
    # The standard reader defaults to 128 Ki characters per field; keep complete documents.
    csv.field_size_limit(max(csv.field_size_limit(), 2**31 - 1))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=separator, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path}: missing or duplicate header")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}: wrong column count at line {reader.line_num}")
            yield row


def _splits(root, paths):
    found = False
    for split, relpath in paths.items():
        path = root / relpath
        if path.is_file():
            found = True
            yield split, path
    if not found:
        raise FileNotFoundError(f"{root}: expected one or more files: {', '.join(paths.values())}")


def _gold_map(rows, id_key, label_key):
    labels = {}
    for row in rows:
        native_id = row[id_key]
        key = str(native_id)
        if native_id is None or isinstance(native_id, bool) or not key.strip() or key in labels:
            raise ValueError(f"Missing or duplicate reference ID {key!r}")
        labels[key] = row[label_key]
    return labels


def _kaggle(slug, root):
    if slug == "ruatd":
        paths = {"train": "train.csv", "validation": "val.csv", "test": "test.csv"}
        id_key, text_key, label_key = "Id", "Text", "Class"
        mapping, lang = {"H": "human", "M": "machine"}, "ru"
    else:
        paths = {"train": "train.csv", "test": "test.csv"}
        id_key, text_key, label_key = "id", "text", "fake"
        mapping, lang = _NUMERIC, "en"
    for split, path in _splits(root, paths):
        gold_path = root / "test_gold.csv"
        gold = (_gold_map(_table(gold_path, ","), id_key, label_key)
                if split == "test" and gold_path.is_file() else None)
        for row in _table(path, ","):
            key = row[id_key]
            value = row.get(label_key)
            if gold is not None:
                if key not in gold:
                    raise ValueError(f"{path}: missing reference label or repeated ID {key!r}")
                matched = gold.pop(key)
                if value and value != matched:
                    raise ValueError(f"{path}: conflicting labels for {key!r}")
                value = matched
            if not value:
                raise ValueError(f"{path}: missing {label_key} for {key!r}; supply official test_gold.csv")
            yield _record(key, row[text_key], _label(value, mapping), lang, split)
        if gold:
            raise ValueError(f"{gold_path}: {len(gold)} unmatched IDs")


def _autex(slug, root):
    bilingual = slug != "iberautex"
    language = "en" if slug == "autex23-eng" else "es"
    paths = {s: f"data/{s}/subtask_1/{language}/{s}.tsv" if bilingual
             else f"data/subtask_1/{s}.tsv" for s in ("train", "test")}
    for split, path in _splits(root, paths):
        for row in _table(path, "\t"):
            lang = language if bilingual else _language(row["language"])
            if not bilingual and lang not in {"ca", "en", "es", "eu", "gl", "pt"}:
                raise ValueError(f"{path}: unexpected IberAuTex language {lang!r}")
            yield _record(row["id"], row["text"], _label(row["label"], _TEXTUAL), lang, split,
                          generator=row.get("model"), domain=row.get("domain"))


def _mgt(slug, root):
    mono = slug == "mgt1-mono"
    track = "en" if mono else "multilingual"
    paths = {"train": f"{track}_train.jsonl", "validation": f"{track}_dev.jsonl",
             "dev-test": f"devtest_{track}_with_label.jsonl", "test": f"test_set_{track}_with_label.jsonl"}
    for split, path in _splits(root, paths):
        for row in stream_jsonl(path):
            lang = _language(row.get("lang") or row.get("language"))
            if mono:
                if lang not in {"en", "und"}:
                    raise ValueError(f"{path}: non-English {lang} in Subtask A")
                lang = "en"
            native_id = row.get("testset_id", row.get("id")) if split == "test" else row.get("id")
            yield _record(native_id, row["text"], _label(row["label"], _NUMERIC), lang, split,
                          generator=row.get("model"), domain=row.get("sub_source") or row.get("domain"),
                          corpus=row.get("source"))


def _trace(slug, root):
    wanted = "eng" if slug == "llmtrace-en" else "ru"
    for split, path in _splits(root, {"train": "train.jsonl", "validation": "valid.jsonl", "test": "test.jsonl"}):
        for index, row in enumerate(stream_jsonl(path), 1):
            if row["lang"] not in {"eng", "ru"}:
                raise ValueError(f"{path}:{index}: unexpected LLMTrace lang {row['lang']!r}")
            if "intervals" in row or "topic_id" not in row:
                raise ValueError(f"{path}:{index}: expected LLMTrace classification schema")
            label = _label(row["label"], {"human": "human", "ai": "machine"})
            if row["lang"] == wanted:
                yield _record(f"{path.name}:{index}", row["text"], label, _language(wanted), split,
                              topic_id=row["topic_id"], generator=row.get("model"), domain=row.get("data_type"),
                              prompt_type=row.get("prompt_type"))


def _pan(root):
    # Keep every presentation of a pair visible. Each underlying source article
    # may have different length truncations across pairs, so a text hash cannot
    # be used to identify 500 independent original human documents.
    bootstrap = sorted((root / "bootstrap").glob("*.jsonl"))
    pairs = root / "main-test" / "dataset.jsonl"
    if not bootstrap and not pairs.is_file():
        raise FileNotFoundError(f"{root}: expected bootstrap/*.jsonl or main-test/dataset.jsonl with gold")
    for path in bootstrap:
        label = "human" if path.stem == "human" else "machine"
        for row in stream_jsonl(path):
            if str(row["id"]).split("/", 1)[0] != path.stem:
                raise ValueError(f"{path}: document ID disagrees with author filename")
            yield _record(row["id"], row["text"], label, "en", "bootstrap",
                          generator=path.stem, domain="news")
    if pairs.is_file():
        gold = _gold_map(stream_jsonl(pairs.with_name("truth.jsonl")), "id", "is_human")
        for row in stream_jsonl(pairs):
            key = str(row["id"])
            if key not in gold:
                raise ValueError(f"{pairs}: missing reference label or repeated pair ID {key}")
            side = gold.pop(key)
            if type(side) is not int or side not in (0, 1):
                raise ValueError(f"{pairs}: expected a binary gold side for {key}, got {side!r}")
            for idx in (0, 1):
                label = "human" if side == idx else "machine"
                lang = "en" if label == "human" else _language(row.get(f"lang{idx+1}"))
                yield _record(f"{key}:text{idx+1}", row[f"text{idx+1}"], label, lang,
                              "test_pair_occurrence", pair_id=key, domain="news")
        if gold:
            raise ValueError(f"{pairs}: {len(gold)} unmatched gold IDs")


def iter_records(dataset_id, root: Path):
    """Yield original source records, including non-test partitions when supplied."""
    root = Path(root)
    if dataset_id not in CATALOG:
        raise KeyError(dataset_id)
    if dataset_id in {"ruatd", "dagpap22"}:
        reader = _kaggle(dataset_id, root)
    elif dataset_id == "pan24":
        reader = _pan(root)
    elif dataset_id.startswith("llmtrace-"):
        reader = _trace(dataset_id, root)
    elif dataset_id.startswith("mgt1-"):
        reader = _mgt(dataset_id, root)
    else:
        reader = _autex(dataset_id, root)
    try:
        yield from reader
    except KeyError as exc:
        raise ValueError(f"{dataset_id} in {root}: missing native field {exc}") from exc
