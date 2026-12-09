"""Read a verified full-article delivery without modifying the parent."""
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import zipfile

from .archive import MANIFEST, import_confirmation, verify
from .io import canonical, filehash, hexdigest, identifier, read, safe_parts


def digest(value):
    return hexdigest(canonical(value))


def plain_path(root, name):
    path = root
    for part in safe_parts(name):
        path = path / part
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError(f"Недопустимая ссылка в поставке: {name}")
    if not path.is_file():
        raise ValueError(f"Ожидался файл поставки: {name}")
    return path


def check_receipt(receipt, run_id):
    if (receipt.get("boundary") != "verified_archive_ready" or receipt.get("run_id") != run_id
            or type(receipt.get("size")) is not int or receipt["size"] < 1
            or not re.fullmatch(r"[a-f0-9]{64}", str(receipt.get("sha256")))):
        raise ValueError("Требуется внешняя квитанция verified_archive_ready для родительского запуска")


class Parent:
    def __init__(self, manifest, receipt, read_file):
        self.run_id = identifier(manifest["run_id"])
        self.files = {i["path"]: i for i in manifest["files"]}
        self.read_file = read_file
        self.conditions = self.json("conditions.json")
        if self.conditions["run_id"] != self.run_id:
            raise ValueError("Разные run_id у условий и манифеста")
        self.lineage = {"run_id": self.run_id, "archive_sha256": receipt["sha256"],
                        "archive_bytes": receipt["size"], "manifest_sha256": digest(manifest),
                        "conditions_sha256": self.files["conditions.json"]["sha256"],
                        "input_manifest_sha256": self.files["input/manifest.json"]["sha256"],
                        "memberships_sha256": self.files["tables/memberships.csv"]["sha256"],
                        "cohort_sha256": self.files["cohort.json"]["sha256"]}

    def bytes(self, name):
        safe_parts(name)
        if name not in self.files:
            raise ValueError(f"Файл отсутствует в проверенном манифесте: {name}")
        data = self.read_file(name)
        record = self.files[name]
        if len(data) != record["size"] or hexdigest(data) != record["sha256"]:
            raise ValueError(f"Файл изменился после проверки: {name}")
        return data

    def json(self, name):
        return json.loads(self.bytes(name))


@contextmanager
def open_parent(path, receipt_path=None):
    path = Path(path)
    if path.is_dir():
        if receipt_path is not None:
            raise ValueError("Для каталога импорта используется его сохранённая квитанция")
        manifest = read(plain_path(path, MANIFEST))
        receipt = read(plain_path(path, "receipt.json"))
        check_receipt(receipt, identifier(manifest["run_id"]))
        try:
            confirmation = read(plain_path(path, "import-verification.json"))
        except FileNotFoundError as exc:
            raise ValueError("Нет подтверждения проверки квитанции. Повторите import с ZIP и квитанцией.") from exc
        if manifest.get("schema_version") != 1 or confirmation != import_confirmation(manifest, receipt):
            raise ValueError("Расхождение подтверждения импорта, квитанции или манифеста")
        names = set()
        for item in manifest["files"]:
            name = item["path"]
            normalized = name.casefold()
            if normalized in names or normalized == MANIFEST.casefold():
                raise ValueError("Повтор пути в манифесте родителя")
            names.add(normalized)
            member = plain_path(path, "result/" + name)
            if member.stat().st_size != item["size"] or filehash(member) != item["sha256"]:
                raise ValueError(f"Повреждён файл родителя: {name}")
        yield Parent(manifest, receipt, lambda name: plain_path(path, "result/" + name).read_bytes())
        return
    receipt = read(Path(receipt_path) if receipt_path else path.with_suffix(".receipt.json"))
    with path.open("rb") as stream:
        check_receipt(receipt, identifier(receipt["run_id"]))
        if (os.fstat(stream.fileno()).st_size != receipt["size"]
                or hashlib.file_digest(stream, "sha256").hexdigest() != receipt["sha256"]):
            raise ValueError("Размер или SHA-256 родительского ZIP расходится с квитанцией")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            manifest = verify(archive)
            check_receipt(receipt, manifest["run_id"])
            yield Parent(manifest, receipt, archive.read)


def unique_sources(rows):
    records = {}
    for row in rows:
        sid = identifier(row["source_id"])
        if sid in records:
            raise ValueError(f"Повтор source_id в родительской поставке: {sid}")
        records[sid] = row
    return records


def documents(parent):
    inputs = parent.json("input/manifest.json")
    if digest(inputs) != parent.conditions["dataset_manifest_sha256"]:
        raise ValueError("Изменился исходный манифест набора")
    sources = unique_sources(inputs["documents"])
    cohort = unique_sources(parent.json("cohort.json"))
    members = unique_sources(csv.DictReader(io.StringIO(
        parent.bytes("tables/memberships.csv").decode("utf-8-sig"), newline="")))
    if cohort.keys() != members.keys() or cohort.keys() != sources.keys():
        raise ValueError("Исходный манифест, cohort и memberships описывают разные составы")
    selected = []
    for sid, member in sorted(members.items()):
        if member["status"] == "excluded" and member["reason"]:
            continue
        article = cohort[sid]
        source = sources[sid]
        if (member["status"] != "ok" or member["reason"] or article["status"] != "ok" or article["reason"]
                or member["human_status"] != "ok" or member["generated_status"] != "ok"
                or member["lang"] not in ("ru", "en") or member["lang"] != article["lang"]
                or member["lang"] != source["lang"] or source["sha256"] != article["source_sha256"]
                or article["source_path"] != "input/" + source["path"]
                or article["article_path"] != "corpus/" + sid + ".txt"):
            raise ValueError(f"Неподтверждённая официальная пара {sid}")
        for key in ("summary_meta", "article_meta"):
            meta = article.get(key) or {}
            if meta.get("finish_reason") != "stop" or meta.get("status") != "complete":
                raise ValueError(f"Нет подтверждения полного ответа {sid}/{key}")
        group = source.get("duplicate_group")
        if not isinstance(group, str) or not group:
            raise ValueError(f"Не задана группа исходной работы {sid}")
        for origin, label, prefix, length_field in (
                ("human", "human", "source", "source_chars"),
                ("generated", "ai", "article", "generated_chars")):
            sha = article[prefix + "_sha256"]
            path = article[prefix + "_path"]
            safe_parts(path)
            if (path not in parent.files or member[prefix + "_sha256"] != sha
                    or sha != parent.files[path]["sha256"]
                    or int(member[length_field]) != article[length_field] or article[length_field] < 1):
                raise ValueError(f"Расходится хеш или длина полной статьи {sid}/{origin}")
            selected.append({"parent_document_id": digest(["scidat-document-v1", parent.run_id, sid, origin, sha]),
                             "parent_run_id": parent.run_id, "source_id": sid, "duplicate_group": group,
                             "source_group_id": digest(["scidat-source-group-v1", group]),
                             "origin": origin, "label": label, "lang": member["lang"],
                             "article_path": path, "article_sha256": sha,
                             "chars": article[length_field], "bytes": parent.files[path]["size"]})
    totals = {scope: sum(d["origin"] == "human" and (scope == "ALL" or d["lang"].upper() == scope)
                         for d in selected) for scope in ("ALL", "RU", "EN")}
    summary = parent.json("tables/summary.json")
    if len(summary) != 3 or {row["scope"]: row["n_pairs"] for row in summary} != totals:
        raise ValueError("Размер официального состава расходится с tables/summary.json")
    return selected
