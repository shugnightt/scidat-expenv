"""Publish and audit a derived corpus of whole-sentence intervals."""
from bisect import bisect_right
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import platform
import shutil
import stat
import statistics
import subprocess
import tempfile
import zipfile

from .io import canonical, filehash, hexdigest, identifier, lock, read, safe_parts, save
from .segment_source import digest, documents, open_parent, plain_path

ROOT = Path(__file__).resolve().parents[1]
MINIMUM = 5000
PROFILE = "sat-12l-sm"
FIXTURE = "test-punctuation-boundaries-v1"
COHORT = "tables/memberships.csv:status=ok"
FILES = ("segments.jsonl", "segments-manifest.jsonl", "parents.jsonl", "summary.json", "passport.json")
ARCHIVE_MANIFEST = "segment-archive-manifest.json"
ZIP_NAME = "segments.zip"


def segmenter_spec(synthetic, device):
    if synthetic:
        return {"profile": FIXTURE, "punctuation": ".!?", "tokenizer": None, "device": "cpu"}
    from transforms.sat import assets_for
    if device not in ("cpu", "cuda"):
        raise ValueError("Неизвестное устройство сегментатора")
    return {"profile": PROFILE, "resources": assets_for(PROFILE), "device": device,
            "predict_proba_stride": 64}


def parameters(synthetic, device):
    model = segmenter_spec(synthetic, device)
    files = ("pipeline/segments.py", "pipeline/segment_source.py", "transforms/sat.py")
    return {"algorithm": "first-confirmed-content-end-v1", "strict_min_chars": MINIMUM,
            "coordinates": "zero-based half-open Unicode code points", "cohort": COHORT,
            "segmenter": model, "implementation_sha256": {name: filehash(ROOT / name) for name in files}}


def fixture_ends(text):
    return [i for i, char in enumerate(text, 1) if char in ".!?"]


@contextmanager
def boundary_reader(params):
    model = params["segmenter"]
    if model["profile"] == FIXTURE:
        yield fixture_ends, {"python": platform.python_version(), "device": "cpu", "test_fixture": True}
        return
    import torch
    from transforms.sat import segmenter
    device = model["device"]
    runtime = {"python": platform.python_version(), "platform": platform.platform(),
               "torch": str(torch.__version__), "cuda": torch.version.cuda, "device": device,
               "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
    with segmenter(device, profile=PROFILE) as split:
        yield split.confirmed_ends, runtime


def confirmed_ends(text, ends):
    ends = list(ends)
    previous = 0
    for end in ends:
        if type(end) is not int or not previous < end <= len(text) or text[end - 1].isspace():
            raise ValueError("Некорректный конец содержательной части предложения")
        previous = end
    return ends


def segment_document(segmentation_id, doc, text, ends):
    if len(text) != doc["chars"]:
        raise ValueError(f"Длина статьи расходится с родительским составом: {doc['source_id']}")
    ends = confirmed_ends(text, ends)
    start = 0
    rows = []
    for end in ends:
        if end - start <= MINIMUM:
            continue
        raw = text[start:end].encode("utf-8")
        sha = hexdigest(raw)
        sid = digest(["scidat-segment-v1", segmentation_id, doc["parent_document_id"], start, end, sha])
        rows.append({"segment_id": sid, "parent_document_id": doc["parent_document_id"],
                     "source_group_id": doc["source_group_id"], "ordinal": len(rows) + 1,
                     "start": start, "end": end, "chars": end - start, "bytes": len(raw), "sha256": sha,
                     "lang": doc["lang"], "label": doc["label"]})
        start = end
    remainder = text[start:]
    reason = None
    if remainder:
        reason = "tail_at_most_5000" if len(remainder) <= MINIMUM else "no_confirmed_end_over_threshold"
    content_end = len(text.rstrip())
    parent_row = {**doc, "confirmed_sentence_ends": ends,
                  "eos_confirmed": bool(ends and ends[-1] == content_end),
                  "segment_ids": [row["segment_id"] for row in rows],
                  "remainder": {"start": start, "end": len(text), "chars": len(remainder),
                                "bytes": len(remainder.encode()), "sha256": hexdigest(remainder.encode()),
                                "reason": reason}}
    return parent_row, rows


def segment_record(row, text):
    return {"segment_id": row["segment_id"], "text": text[row["start"]:row["end"]],
            "lang": row["lang"], "label": row["label"]}


def distribution(values):
    if not values:
        return {"count": 0, "min": None, "median": None, "max": None}
    return {"count": len(values), "min": min(values), "median": statistics.median(values), "max": max(values)}


class Composition:
    def __init__(self):
        self.groups = {(lang, label): {"counts": [], "lengths": [], "chars": 0, "discarded": 0,
                                       "reasons": Counter()} for lang in ("ru", "en") for label in ("human", "ai")}

    def add(self, parent, rows):
        group = self.groups[parent["lang"], parent["label"]]
        group["counts"].append(len(rows))
        group["lengths"].extend(row["chars"] for row in rows)
        group["chars"] += parent["chars"]
        group["discarded"] += parent["remainder"]["chars"]
        reason = parent["remainder"]["reason"]
        if reason:
            group["reasons"][reason] += 1

    def report(self):
        report = []
        for (lang, label), g in self.groups.items():
            report.append({"lang": lang, "label": label, "parents": len(g["counts"]),
                           "parents_without_segments": g["counts"].count(0), "segments": len(g["lengths"]),
                           "segments_per_parent": distribution(g["counts"]),
                           "segment_chars": distribution(g["lengths"]),
                           "chars_above_5000": distribution([n - MINIMUM for n in g["lengths"]]),
                           "parent_chars": g["chars"], "discarded_chars": g["discarded"],
                           "discarded_fraction": g["discarded"] / g["chars"] if g["chars"] else None,
                           "discard_reasons_by_parent": dict(g["reasons"])})
        return report


def write_rows(folder, parent, docs, segmentation_id, predict):
    summary = Composition()
    with ExitStack() as stack:
        parents, manifest, segments = [stack.enter_context((folder / name).open("wb"))
                                       for name in ("parents.jsonl", "segments-manifest.jsonl", "segments.jsonl")]
        for doc in docs:
            text = parent.bytes(doc["article_path"]).decode("utf-8")
            parent_row, rows = segment_document(segmentation_id, doc, text, predict(text))
            summary.add(parent_row, rows)
            parents.write(canonical(parent_row) + b"\n")
            for row in rows:
                manifest.write(canonical(row) + b"\n")
                segments.write(canonical(segment_record(row, text)) + b"\n")
    return summary.report()


def build_zip(folder, target, segmentation_id):
    entries = []
    for name in FILES:
        path = folder / name
        entries.append({"path": name, "size": path.stat().st_size, "sha256": filehash(path)})
    manifest = {"schema": "scidat-segment-zip-v1", "segmentation_id": segmentation_id, "files": entries}
    (folder / ARCHIVE_MANIFEST).write_bytes(canonical(manifest))
    with zipfile.ZipFile(target, "x") as archive:
        for name in (*FILES, ARCHIVE_MANIFEST):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            with (folder / name).open("rb") as src, archive.open(info, "w", force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
    return manifest


def same(actual, expected, message):
    if canonical(actual) != canonical(expected):
        raise ValueError(message)


def verify_zip(archive, segmentation_id):
    infos = archive.infolist()
    for info in infos:
        safe_parts(info.filename)
        if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError("Недопустимый элемент ZIP сегментов")
    if len(infos) != len(FILES) + 1 or set(archive.namelist()) != {*FILES, ARCHIVE_MANIFEST}:
        raise ValueError("Неизвестный состав ZIP сегментов")
    entries = []
    for name in FILES:
        with archive.open(name) as stream:
            entries.append({"path": name, "size": archive.getinfo(name).file_size,
                            "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    manifest = {"schema": "scidat-segment-zip-v1", "segmentation_id": segmentation_id, "files": entries}
    same(json.loads(archive.read(ARCHIVE_MANIFEST)), manifest, "Повреждён манифест ZIP сегментов")
    return manifest


def record(stream):
    line = stream.readline()
    if not line.endswith(b"\n"):
        raise ValueError("Незавершённый или пустой манифест JSONL")
    return json.loads(line.decode("utf-8"))


def audit_rows(archive, parent, docs, segmentation_id):
    composition = Composition()
    with ExitStack() as stack:
        parents, manifest, segments = [stack.enter_context(archive.open(name))
                                       for name in ("parents.jsonl", "segments-manifest.jsonl", "segments.jsonl")]
        for doc in docs:
            stored = record(parents)
            text = parent.bytes(doc["article_path"]).decode("utf-8")
            expected, rows = segment_document(segmentation_id, doc, text, stored["confirmed_sentence_ends"])
            same(stored, expected, "Расхождение записи родителя или остатка")
            ends = expected["confirmed_sentence_ends"]
            for row in rows:
                # Independently locate the first qualifying model boundary by binary search.
                if ends[bisect_right(ends, row["start"] + MINIMUM)] != row["end"]:
                    raise ValueError("Граница сегмента не минимальна")
                same(record(manifest), row, "Расхождение манифеста сегмента и родительской статьи")
                same(record(segments), segment_record(row, text), "Неверные текст, метка или язык сегмента")
            composition.add(expected, rows)
        if any(s.read(1) for s in (parents, manifest, segments)):
            raise ValueError("В выпуске есть записи вне родительского состава")
    return composition.report()


def receipt_for(path, manifest, passport):
    return {"schema": "scidat-segment-receipt-v1", "boundary": "verified_segments_ready",
            "segmentation_id": passport["segmentation_id"], "archive": ZIP_NAME,
            "size": path.stat().st_size, "sha256": filehash(path), "manifest_sha256": digest(manifest),
            "parent_archive_sha256": passport["parent"]["archive_sha256"],
            "parameters_sha256": passport["parameters_sha256"], "parents": passport["parents"],
            "segments": passport["segments"], "empty_output": passport["segments"] == 0}


def verify_release(directory, parent, docs, *, expected_id=None, expected_params=None):
    path = plain_path(directory, ZIP_NAME)
    receipt = read(plain_path(directory, "receipt.json"))
    sid = identifier(receipt["segmentation_id"])
    if expected_id is not None and sid != expected_id:
        raise ValueError("В каталоге другой segmentation_id")
    if receipt.get("boundary") != "verified_segments_ready" or receipt.get("sha256") != filehash(path):
        raise ValueError("Размер, хеш или состояние внешней квитанции выпуска не подтверждены")
    with zipfile.ZipFile(path) as archive:
        manifest = verify_zip(archive, sid)
        passport = json.loads(archive.read("passport.json"))
        same(passport["parent"], parent.lineage, "Родительский архив не соответствует ID выпуска")
        params = passport["parameters"]
        if (passport["schema"] != "scidat-segments-v1" or passport["segmentation_id"] != sid
                or params["algorithm"] != "first-confirmed-content-end-v1" or params["cohort"] != COHORT
                or params["strict_min_chars"] != MINIMUM or passport["parameters_sha256"] != digest(params)):
            raise ValueError("Неизвестная схема, состав или параметры выпуска")
        if expected_params is not None:
            same(params, expected_params, "Параметры изменились, требуется новый segmentation_id")
        model = params["segmenter"]
        if not isinstance(model, dict) or model.get("profile") not in (PROFILE, FIXTURE):
            raise ValueError("Неизвестный профиль сегментатора")
        fixture = model["profile"] == FIXTURE
        if fixture and parent.conditions["synthetic"] is not True:
            raise ValueError("Профиль сегментатора не соответствует родительскому корпусу")
        same(model, segmenter_spec(fixture, model.get("device")),
             "Ресурсы или параметры сегментатора отличаются от зарегистрированного профиля")
        runtime = passport["runtime"]
        if (runtime.get("test_fixture", False) is not fixture or runtime.get("device") != model["device"]):
            raise ValueError("Профиль сегментатора не соответствует сохранённым условиям выполнения")
        hashes = {i["path"]: i["sha256"] for i in manifest["files"] if i["path"] != "passport.json"}
        same(passport["output_sha256"], hashes, "Паспорт содержит другие хеши выпуска")
        summary = audit_rows(archive, parent, docs, sid)
        same(json.loads(archive.read("summary.json")), summary, "Сводка сегментов расходится с манифестами")
        same(passport["parents"], len(docs), "Расходится число родителей")
        same(passport["segments"], sum(row["segments"] for row in summary), "Расходится число сегментов")
    same(receipt, receipt_for(path, manifest, passport), "Не совпала внешняя квитанция выпуска")
    return receipt


def create(parent, docs, sid, workspace, params):
    exports = workspace / "exports" / "segments"
    exports.mkdir(parents=True, exist_ok=True)
    target = exports / identifier(sid)
    with lock(workspace / ".runtime" / ("segments-" + sid + ".lock")):
        if target.exists():
            return verify_release(target, parent, docs, expected_id=sid, expected_params=params)
        with tempfile.TemporaryDirectory(dir=exports) as tmp:
            files = Path(tmp)
            delivery = files / "delivery"
            delivery.mkdir()
            with boundary_reader(params) as (predict, runtime):
                summary = write_rows(files, parent, docs, sid, predict)
            save(files / "summary.json", summary)
            revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
            if revision.returncode and params["segmenter"]["profile"] != FIXTURE:
                raise ValueError("Для научного выпуска требуется проверяемая ревизия Git")
            git = revision.stdout.strip() or None
            passport = {"schema": "scidat-segments-v1", "segmentation_id": sid, "parent": parent.lineage,
                        "parameters": params, "parameters_sha256": digest(params), "git_head": git,
                        "runtime": runtime, "parents": len(docs), "segments": sum(x["segments"] for x in summary),
                        "output_sha256": {name: filehash(files / name) for name in FILES if name != "passport.json"}}
            save(files / "passport.json", passport)
            archive = delivery / ZIP_NAME
            manifest = build_zip(files, archive, sid)
            receipt = receipt_for(archive, manifest, passport)
            save(delivery / "receipt.json", receipt)
            verify_release(delivery, parent, docs, expected_id=sid, expected_params=params)
            delivery.rename(target)
            return receipt


def add_commands(commands, root):
    segment = commands.add_parser("segment", help="Выпустить сегменты из проверенного полного корпуса")
    segment.add_argument("--segmentation-id", required=True)
    segment.add_argument("--workspace", type=Path, default=root, help="Корень поставок exports/segments/")
    segment.add_argument("--synthetic", action="store_true", help="Тестовые границы для синтетического родителя")
    segment.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    verify = commands.add_parser("verify-segments", help="Сверить выпуск сегментов с полным корпусом")
    verify.add_argument("--release", required=True, type=Path, help="Каталог с segments.zip и receipt.json")
    for command in (segment, verify):
        command.add_argument("--parent", type=Path, required=True, help="Проверенный ZIP или каталог импорта")
        command.add_argument("--receipt", type=Path, help="Внешняя квитанция ZIP, если её имя нестандартно")


def execute(args):
    with open_parent(args.parent, args.receipt) as parent:
        docs = documents(parent)
        if args.command == "verify-segments":
            return verify_release(args.release, parent, docs)
        if args.synthetic and parent.conditions["synthetic"] is not True:
            raise ValueError("Тестовый сегментатор разрешён только для синтетического родителя")
        return create(parent, docs, identifier(args.segmentation_id), args.workspace.resolve(),
                      parameters(args.synthetic, args.device))
