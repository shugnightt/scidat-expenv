"""Choose non-adjacent whole contexts, before any writer is called.

The selector is H-only. Scores and offsets never go into the message.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import os
from pathlib import Path
import re
import statistics
import unicodedata

from pipeline.io import canonical, hexdigest, read

BOUNDARIES = "iter042-plain120-v1"
SEPARATOR = "\n\n---\n\n"


def validate(text, spans):
    end = 0
    for a,b in spans:
        if (type(a) is not int or type(b) is not int or not end<=a<b<=len(text)
                or text[end:a].strip() or text[a].isspace() or text[b-1].isspace()):
            raise ValueError("Invalid or incomplete SaT spans")
        end = b
    if not spans or text[end:].strip():
        raise ValueError("Missing SaT coverage")


def address(method, text):
    return hexdigest(canonical([method,hexdigest(text.encode())]))+".json"


def checked_spans(text, path, envelope):
    body = dict(envelope)
    check = body.pop("payload_sha256")
    if (check!=hexdigest(canonical(body)) or body["text_sha256"]!=hexdigest(text.encode())
            or Path(path).name!=address(body["method_sha256"],text)):
        raise ValueError("Wrong boundary checkpoint")
    validate(text,body["spans"])
    return body["spans"]


@lru_cache(maxsize=2)
def first_method(location):
    return read(next(location.glob("*.json")))["method_sha256"]


def source_spans(text):
    directory = Path(os.environ["SCIDAT_PARENT_WORKSPACE"])/"runs"/BOUNDARIES/"result/sentence-boundaries"
    path = directory/address(first_method(directory),text)
    return checked_spans(text,path,read(path))


def archived_spans(parent, text):
    """For segment verification only. No dependency on loose files in a prior run."""
    first = next(k for k in parent.files if k.startswith("sentence-boundaries/") and k.endswith(".json"))
    name = "sentence-boundaries/"+address(parent.json(first)["method_sha256"],text)
    return checked_spans(text,name,parent.json(name))


def words(text):
    folded = unicodedata.normalize("NFKC",text).casefold()
    return {w for w in re.findall(r"[^\W\d_]{4,}",folded) if w.isalpha()}


def select(text, spans):
    validate(text,spans)
    size,n = len(text),len(spans)
    terms = [words(text[a:b]) for a,b in spans]
    counts = Counter(w for row in terms for w in row)
    eligible = {w for w,k in counts.items() if 2<=k<=max(2,n//5)}
    budget = size//4
    for width in (2,1):
        pool = []
        for i in range(n-width+1):
            a,b = spans[i][0],spans[i+width-1][1]
            quarter = 2*(a+b)//size
            features = eligible.intersection(set.union(*terms[i:i+width]))
            numeric = int(bool(re.search(r"\d{2,}",text[a:b])))
            pool.append((i,a,b,quarter,features,numeric))
        if not pool:
            continue
        median = statistics.median(b-a for _,a,b,*_ in pool)
        covered,quarters,selected = set(),set(),[]
        pool = [c for c in pool if c[2]-c[1]<=budget]

        def rank(candidate):
            _,a,b,quarter,features,number = candidate
            score = Fraction(2*(1+len(features-covered)+number)**2, 2*(b-a)+int(2*median))
            return quarter not in quarters,score,-a

        while pool:
            i,a,b,q,keys,_ = max(pool,key=rank)
            selected.append([a,b])
            budget -= b-a
            covered.update(keys)
            quarters.add(q)
            pool = [c for c in pool if abs(c[0]-i)>width and c[2]-c[1]<=budget]
        if selected:
            return sorted(selected)
    return []


def assemble(form, source, summary):
    text = source["text"]
    if (summary is None)!=(form["passages"]=="extract-only"):
        raise ValueError("Wrong stage for the supplied context")
    spans = source.get("_verified_spans")
    if spans is None:
        spans = source_spans(text)
    chosen = select(text,spans)
    passages = SEPARATOR.join(text[a:b] for a,b in chosen) or form["empty"]
    return (summary or form["infer"])+"\n\n"+form["heading"]+SEPARATOR+passages+SEPARATOR+form["end"]
