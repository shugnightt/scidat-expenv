"""Read-only delivery audit of verified runs. No access to outcome values in the decision path."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import re
import difflib
from generation.records import read_record
from pipeline.io import filehash, hexdigest, read, save
from pipeline.iteration import sources_from
from . import final18_quality as q
from .night18_panels import BLOCKS

_CHAT = re.compile(r"(?:\b(?:AI language model|please (?:note|provide)|your (?:prompt|request)|as requested|"
                   r"provided (?:source|materials?|text)|original (?:prompt|assignment)|word limit|"
                   r"в соответствии с заданием|в представленном (?:материале|исходном)|по вашему запросу|"
                   r"предоставленн\w* (?:исходн\w*|текст\w*|материал\w*)|языковая модель)\b)", re.I)
_REF = re.compile(r"\b(?:references|bibliography|источники и литература|список (?:литературы|источников)|"
                  r"библиографический список)\b", re.I)
_META = re.compile(r"\b(?:doi\s*[:.]?\s*10\.|orcid|(?:e-?)?mail:|УДК\b|©|UDC\b|"
                   r"received[: ]+\d|принята к печати|конфликт интересов|conflict[s]? of interest"
                   r"|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,})", re.I)
_ABS = re.compile(r"\b(?:abstract|keywords|key words|ключевые слова|аннотация)\b", re.I)
_SEC = re.compile(r"\b(?:introduction|materials and methods|discussion|conclusions?|"
                  r"введение|обсуждение|заключение|выводы)\b", re.I)
_MARK = re.compile(r"\*{2}|\x60|(?:^|\s)#{1,6}\s|\|[ :\-]{3,}\||\[[^]]{1,100}\]\(http"
                   r"|_{2,}|(?:^|\s)---(?:\s|$)")
_SLOT = re.compile(r"(?:\[(?:author|insert|name|date|year|missing|add|укажите|вставьте|фио|автор)\b"
                   r"|placeholder|lorem ipsum|XXXX|<[^<>]{0,20}(?:NAME|AUTHOR|YEAR)>)", re.I)


def summary(body):
    n = len(body)
    t = q.words(body)
    return dict(chars=n, words=len(t), latin=len(re.findall(r"[a-z]", body, re.I)),
                cyr=len(re.findall("[а-яё]", body, re.I)), digits=len(re.findall(r"\d", body)),
                punct=len(re.findall(r"[^\w\s]", body)), doubles=body.count("  "),
                brackets=len(re.findall(r"[\[(]", body)), dashes=len(re.findall(r"[—–]", body)),
                quotes=len(re.findall(r'["«”]', body)), colons=body.count(":"), dots=body.count("."),
                newline=body.count("\n"), semis=body.count(";"), lists=len(re.findall(r" \d{1,2}\. ", body)),
                chat=bool(_CHAT.search(body)), refs=bool(_REF.search(body)), meta=bool(_META.search(body)),
                abstract=bool(_ABS.search(body)), sections=len(_SEC.findall(body)),
                mark=bool(_MARK.search(body)), slot=bool(_SLOT.search(body)),
                repeat8=max(0, len(t)-7-len(set(q.grams(t, 8)))),
                repeat25=max(0, len(t)-24-len(set(q.grams(t, 25)))))


def similarity(h, g):
    ht, gt = q.words(h), q.words(g)
    src = set(q.grams(ht, 8))
    hits = [i for i, window in enumerate(q.grams(gt, 8)) if window in src]
    # Adjacent matches need not be adjacent in the source. Verify long spans directly.
    longest = 0
    if hits:
        m = difflib.SequenceMatcher(None, ht, gt, autojunk=False).find_longest_match()
        longest = m.size
    return dict(common8=len(hits), contiguous=longest,
                ratio=len(g)/max(1, len(h)), longest_exact=bool(hits))


def journals(base, d):
    prefix = base / "generation/documents" / hexdigest(d["source_id"].encode())
    out = []
    for path in sorted(prefix.glob("*/attempt-*.json")):
        j = read_record(path)
        v = j.get("response") or {}
        u = v.get("meta", {}).get("usage") or {}
        out.append(dict(stage=path.parent.name, seq=j["attempt"], state=j["state"],
                        reason=j.get("reason"), secs=j.get("duration_seconds"),
                        prompt=u.get("prompt_tokens"), completion=u.get("completion_tokens"),
                        response=v))
    return out


def inspect(base, doc, article, policy=True):
    journal = journals(base, doc)
    h, lang = doc["text"], doc["lang"]
    row = dict(source_id=doc["source_id"], lang=lang, h=doc["sha256"],
               g=hexdigest(article.encode()) if article else None,
               H=summary(h), G=summary(article) if article else None,
               compare=similarity(h, article) if article else None)
    if policy:
        try:
            row["human_edits"] = q.render_en({"raw":h}) != q.fold(h)
        except ValueError:
            row["human_edits"] = None
    opening = next((j["response"]["normalized"] for j in journal
                    if j["stage"] == "opening" and j["state"] == "succeeded"), None)
    for j in journal:
        v = j.pop("response")
        if not v or j["stage"] != "article":
            continue
        raw = v["raw"]
        if policy:
            problem = (q.reason_en("article", v, doc, None) if lang == "en"
                       else q.reason_ru("article", v, doc, None, opening))
            j["candidate"] = problem or "ok"
            if not problem and lang == "en":
                j["edits"] = q.edits(raw)
                body = q.render_en(v)
                assert q.render_en({"raw":body}) == body
                j["rendered"] = hexdigest(body.encode())
        if j["state"] == "succeeded" and article:
            body = (opening + " " if opening else "") + v["normalized"]
            row["raw"] = summary(body)
            row["lexical"] = q._WORD.findall(body) == q._WORD.findall(article)
            row["old_edited"] = body != article
            row["structure"] = bool(re.search(r"(?m)^\s*(?:[>+]\s+|\|.+\||[-_*]{3,}$|\x60{3,})", raw))
            row["ambiguous"] = bool(re.search(r"(?m)^\s*[>+]\s*(?:\d|\w\s*[=<>])|\w\s*\*\*\s*\d", raw))
    row["journal"] = journal
    return row


def compact(rows):
    for lang in ("ru", "en"):
        part = [r for r in rows if r["lang"] == lang]
        if not part:
            continue
        old = [r for r in part if r.get("raw")]
        req = [j for r in part for j in r["journal"]]
        print(lang, len(part), "saved", len(old), "requests", len(req),
              "usage", sum(j["completion"] is not None for j in req),
              "changed/lexical loss/structured/risk", *(sum(x[k] for x in old)
              for k in ("old_edited",)) , sum(not x["lexical"] for x in old),
              *(sum(x[k] for x in old) for k in ("structure","ambiguous")),
              "human edit", sum(bool(x.get("human_edits")) for x in part), flush=True)
        for side in ("H", "G", "raw"):
            print(side, "chat slot mark refs meta abs rep25", *(sum(bool(x[side][k]) for x in old)
                  for k in ("chat","slot","mark","refs","meta","abstract","repeat25")))
        print("copy 10,25,50", *(sum(x["compare"]["contiguous"] >= n for x in old) for n in (10,25,50)),
              "new policy", dict(Counter(j["candidate"] for j in req if "candidate" in j)))


def scan(root, out, portion):
    idx = root / "assessment/history18-v1/verified"
    rows = []
    files = sorted(idx.glob("[0-9][0-9].json"))
    if len(files) != 73:
        raise ValueError(f"History count {len(files)}")
    for f in files:
        info = read(f)
        name = info["name"]
        selected = (BLOCKS[:6] if portion == "dev" else BLOCKS[6:10])
        if portion != "all" and name not in selected:
            continue
        dest = out / (f.stem + ".json")
        if dest.exists():
            data = read(dest)
            if data["policy"] != filehash(Path(q.__file__)) or data["archive"] != info["sha"]:
                raise ValueError("Cache mismatch")
            rows += data["rows"]
            continue
        if filehash(root / "lab/exports" / (name+".zip")) != info["sha"]:
            raise ValueError("Archive changed")
        base = root / "lab/runs" / name / "result"
        _, docs = sources_from(base / "input")
        roster = {x["source_id"]: x for x in info["rows"]}
        block = []
        for d in docs:
            sid = d["source_id"]
            z = roster.pop(sid)
            if d["sha256"] != z["h"]:
                raise ValueError("Input changed")
            body = (base / "corpus" / (sid + ".txt")).read_text(encoding="utf-8") if z["g"] else None
            obs = inspect(base, d, body, policy=portion != "all")
            if obs["g"] != z["g"]:
                raise ValueError("Output changed")
            block.append(dict(obs, run=int(f.stem)))
        if roster:
            raise ValueError("Unmatched IDs")
        print(f.stem, name, len(block), flush=True)
        save(dest, dict(rows=block, archive=info["sha"], policy=filehash(Path(q.__file__))))
        rows += block
    compact(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("portion", choices=["all","dev","check"])
    args = cli.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    scan(args.root, args.output, args.portion)
