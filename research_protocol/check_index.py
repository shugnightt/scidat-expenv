"""Prove the lookup index on an actual acceptance set, without network or text output."""
import argparse
from pathlib import Path
import time

from research_protocol.indexed_ru import IndexedRuWordNet
from transforms.dictionaries import checked, lookup
from pipeline.io import filehash, read
from pipeline.iteration import sources_from
from transforms import prepare
from tempfile import TemporaryDirectory
from unittest.mock import patch


def check(dataset, result):
    from run import runtime_environment
    runtime_environment(False)
    _, sources = sources_from(dataset)
    samples = [dict(origin="human", source_id=s["source_id"], lang=s["lang"], text=s["text"])
               for s in sources]
    if result:
        for item in read(result / 'cohort.json'):
            if item['status'] == 'ok':
                samples.append(dict(origin="generated", lang=item["lang"], source_id=item["source_id"],
                                    text=(result / item["article_path"]).read_text(encoding="utf-8")))
    if len(samples) < 2:
        raise ValueError("Empty lexical check")
    dictionary = checked("ru")
    standard = lookup('ru', dictionary)
    indexed = IndexedRuWordNet(dictionary)
    with patch('ruwordnet.RuWordNet', lambda path: indexed):
        fast = lookup('ru', dictionary)
    times = [0.0, 0.0]
    tested = set()

    def wrapper(word):
        start = time.monotonic()
        value = standard(word)
        middle = time.monotonic()
        other = fast(word)
        end = time.monotonic()
        times[0] += middle - start
        times[1] += end - middle
        if value != other:
            raise ValueError("Different candidate tuples")
        tested.add(word)
        return other

    def first(word):
        x = fast.first_lemma(word)
        if x != standard.first_lemma(word):
            raise ValueError("Different first lemma")
        return x

    def instrument(lang, path):
        return wrapper if lang == 'ru' else lookup(lang, path)

    wrapper.first_lemma = first
    cfg = read(result / 'conditions.json')['settings'] if result else read(Path("profiles/final.json"))
    with TemporaryDirectory() as tmp, patch('transforms.lookup', instrument):
        output = Path(tmp)
        prepare(samples, output, cfg, progress=lambda *a, **k: None)
        files = list((output / 'transformations').glob("*.json"))
        if result:
            for dest in files:
                if filehash(dest) != filehash(result / 'transformations' / dest.name):
                    raise ValueError("Different production transformation")
        if not tested or len(files) != len(samples):
            raise ValueError("Invalid check coverage")
    print("Exact lexical verification", len(tested), "distinct inputs,", len(files),
          "transformations. Lookup seconds", times, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--result', type=Path)
    args = parser.parse_args()
    check(args.dataset, args.result)
