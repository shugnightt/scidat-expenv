"""Two fixed out-of-source tests. Keep all FARS pairs and a keyed Russian sample."""
from collections import Counter, defaultdict
import hashlib
import os
from pathlib import Path
import shutil
import statistics
import sys
import urllib.request

from pipeline.io import canonical, filehash, hexdigest, lock, read
from .detector_transfer import remove_io
from .panel import ensure, normalized
from .replication import seal
from .writing import words, grams

ID = "science-transfer-v1"
RU = "CoffeBank"
EN = "yerimoh"
CONFIG = {
    RU: ("Ru-hard-detection-dataset", "2d6477427de88ec8ad86698917fe16f49a556b81",
         ["README.md", "long_sc/rus_scientific_articles_part1.json",
          "long_sc/rus_scientific_articles_part2.json", "long_sc/generated_articles.json"]),
    EN: ("ScientificSlop", "c21ab06c5bea3e6f311f2d2e230d8cc00dc3a76d",
         ["scislopbench/README.md", "scislopbench/data/pairs.parquet", "scislopbench/data/papers.parquet"]),
}
N = 143


def source_check(root, fetch=False):
    base = root/"external/science-sources-v1"
    base.mkdir(exist_ok=True, parents=True)
    records = []
    for owner, (project, sha, names) in CONFIG.items():
        repo = owner+"/"+project
        path = base/(owner+"-tree.json")
        if fetch and not path.exists():
            with urllib.request.urlopen(f"https://api.github.com/repos/{repo}/git/trees/{sha}?recursive=1",
                                        timeout=60) as stream:
                import json
                document = json.load(stream)
            ensure(document["sha"] == sha and not document.get("truncated"), "Incomplete source inventory")
            seal(path, [d for d in document["tree"] if d["path"] in names])
        tree = {d["path"]:d for d in read(path)}
        for name in names:
            f = base/owner/name
            url = f"https://raw.githubusercontent.com/{repo}/{sha}/{name}"
            expected = tree[name]
            def verify(item):
                size = expected["size"]
                ensure(item.stat().st_size == size, "Incomplete download")
                obj = hashlib.sha1(b"blob "+str(size).encode()+b"\0")
                with item.open("rb") as stream:
                    for part in iter(lambda:stream.read(1<<20), b""):
                        obj.update(part)
                ensure(obj.hexdigest()==expected["sha"], "Git blob integrity")
            if fetch and not f.exists():
                ensure(shutil.disk_usage(root).free > (60<<30), "Disk reserve")
                f.parent.mkdir(exist_ok=True,parents=True)
                stage = f.with_suffix(f.suffix+".part")
                with urllib.request.urlopen(url,timeout=120) as stream, stage.open("wb") as target:
                    shutil.copyfileobj(stream,target)
                verify(stage)
                stage.replace(f)
            verify(f)
            records.append(dict(path=str(f.relative_to(base)),url=url,revision=sha,
                                size=f.stat().st_size,sha256=filehash(f)))
    receipt = base/"files-verified-v1.json"
    seal(receipt,records)
    return base, filehash(receipt)


def row(name, lang, label, text, group, **extra):
    ensure(isinstance(text,str) and text.strip(), "Missing text")
    return dict(source_id=name,lang=lang,label=label,text=text,group=group,sha=hexdigest(text.encode()),
                characters=len(text),**extra)


def russian(base):
    pool = {0:[],1:[]}
    for path in CONFIG[RU][2][1:]:
        data = read(base/RU/path)
        label = int(path.endswith("/generated_articles.json"))
        ensure(len(data)==len({r["id"] for r in data})==(1449 if label else 1239), "Russian inventory")
        for d in data:
            ensure(type(d["id"]) is int and d["source"]==("ai" if label else "human")
                   and d.get("model")==("gemini-2.0-flash" if label else None), "Russian label drift")
            file = Path(path).name
            name = file+"/"+str(d["id"])
            key = hexdigest(canonical([ID,file,d["id"]]))
            pool[label].append(row(name,"ru",label,d["text"],name,rank=key))
    chosen = []
    for label, sample in pool.items():
        chosen.extend(sorted(sample,key=lambda x:(x["rank"],x["source_id"]))[:N])
    return chosen


def english(base):
    import pyarrow.parquet as pq
    area = base/EN/"scislopbench/data"
    pairs = [p for p in pq.read_table(area/"pairs.parquet").to_pylist() if p["source"]=="fars"]
    data = pq.read_table(area/"papers.parquet").to_pylist()
    papers = {p["paper_id"]:p for p in data}
    ensure(len(data)==len(papers) and len({p["pair_id"] for p in pairs})==len(pairs)==N and
           Counter(p["sim_tier"] for p in pairs)=={1:27,2:23,3:93},"English inventory")
    result = []
    for p in sorted(pairs,key=lambda p:str(p["pair_id"])):
        for label, role in enumerate(("human","ai")):
            item = papers[p[role+"_paper_id"]]
            ensure(item["label"]==label and item["role"]==role and "fars" in item["source"],
                   "Unlinked English pair")
            result.append(row(str(item["paper_id"]),"en",label,item["body_txt"],str(p["pair_id"]),
                              tier=p["sim_tier"]))
    return result


def panel(root, fetch=False):
    base, receipt = source_check(root,fetch)
    tests = {"ru":russian(base),"en":english(base)}
    info = {}
    for lang, rows in tests.items():
        ensure(len({r["source_id"] for r in rows})==2*N and
               Counter(r["label"] for r in rows)=={0:N,1:N}, "Broken test")
        counts = Counter(normalized(r["text"]) for r in rows)
        lengths = [statistics.median(r["characters"] for r in rows if r["label"]==i) for i in (0,1)]
        info[lang] = dict(rows=remove_io(rows),normalized_excess=sum(v-1 for v in counts.values()),
                          medians=lengths,group_count=len({r["group"] for r in rows}))
        print("science",lang,len(rows),"groups",info[lang]["group_count"],"normalized excess",
              info[lang]["normalized_excess"],"lengths H G",lengths,flush=True)
    seal(root/ID/"panel.json",dict(files=receipt,implementation=filehash(Path(__file__)),tests=info))
    return tests


def overlap(reference, samples):
    """Any 50 matched words contain a 25-word key at a reference position divisible by 26."""
    index = defaultdict(set)
    known = defaultdict(set)
    for i, doc in enumerate(reference):
        known[normalized(doc["text"])].add(i)
        seq = words(doc["text"])
        for j in range(0,len(seq)-24,26):
            index[tuple(seq[j:j+25])].add(i)
    output = []
    for d in samples:
        exact = known.get(normalized(d["text"]),set())
        target = words(d["text"])
        possible = set(exact)
        for key in grams(target,25):
            possible.update(index.get(key,()))
        if not possible:
            continue
        lookup = set(grams(target,50))
        for i in sorted(possible):
            src = words(reference[i]["text"])
            hits = sum(k in lookup for k in grams(src,50))
            if hits or i in exact:
                output.append(dict(source=reference[i]["source_id"],label=reference[i]["label"],
                                   test=d["source_id"],exact=i in exact,matched_50=hits,
                                   source_50=max(0,len(src)-49)))
    return output


if __name__=="__main__":
    os.umask(0o077)
    root = Path(sys.argv[1]).resolve(strict=True)
    ensure(sys.argv[2:] in ([],["--fetch"]), "Unknown option")
    with lock(root/"checks/science-panel.lock"):
        panel(root,bool(sys.argv[2:]))
