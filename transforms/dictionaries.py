"""Provision immutable lexical resources in the checkout's private runtime."""
import argparse
from functools import lru_cache
from pathlib import Path
import tempfile
import urllib.request

from pipeline.io import filehash

ROOT = Path(__file__).resolve().parents[1] / ".runtime" / "lexicons"
FILES = {
    "en": ("corpora/wordnet.zip",
           "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip",
           "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"),
    "ru": ("ruwordnet.db", "https://github.com/avidale/python-ruwordnet/releases/download/0.0.4/ruwordnet-2021.db",
           "584892becc590ab287aa5eb407204962f8ccb58283482fbbbe9e1a75b6d1bd53"),
}


def checked(lang, download=False):
    name, url, expected = FILES[lang]
    path = ROOT / name
    if path.is_file() and filehash(path) == expected:
        return path
    if not download:
        raise ValueError(f"Проверьте словарь {lang}: python -m transforms.dictionaries --download")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as out:
        tmp = Path(out.name)
    try:
        urllib.request.urlretrieve(url, tmp)
        if filehash(tmp) != expected:
            raise ValueError(f"Отпечаток скачанного словаря {lang} отличается от эталона")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


"""Read the same RuWordNet relations in one pass into memory."""
from collections import defaultdict, namedtuple
import sqlite3

Sense = namedtuple("Sense", ["id", "lemma"])
Synset = namedtuple("Synset", ["id", "senses"])


class IndexedRuWordNet:
    def __init__(self, path):
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        self.index = defaultdict(list)
        by_id = {}
        try:
            rows = db.execute("SELECT a.id, a.lemma, b.id FROM sense a JOIN synset b ON a.synset_id=b.id")
            for sid, lemma, group in rows:
                synset = by_id.setdefault(group, Synset(group, []))
                synset.senses.append(Sense(sid, lemma))
                self.index[lemma].append(synset)
        finally:
            db.close()

    def get_synsets(self, lemma):
        return self.index.get(lemma.upper().strip(), ())


def lookup(lang, path):
    if lang == "en":
        import nltk
        from nltk.corpus.reader import WordNetCorpusReader
        from nltk.data import ZipFilePathPointer
        # Construct the reader from these bytes even if the user has another NLTK_DATA.
        nltk.data.path.insert(0, str(ROOT))
        reader = WordNetCorpusReader(ZipFilePathPointer(str(path), "wordnet/"), None)
        def words(word):
            return (lemma.name() for syn in reader.synsets(word) for lemma in syn.lemmas())
        def first(word):
            synsets = reader.synsets(word)
            return synsets[0].lemmas()[0].name() if synsets else None
    else:
        reader = IndexedRuWordNet(path)
        def words(word):
            return (sense.lemma for syn in reader.get_synsets(word) for sense in syn.senses)
        def first(word):
            synsets = sorted(reader.get_synsets(word), key=lambda s: str(s.id))
            if not synsets:
                return None
            senses = sorted(synsets[0].senses, key=lambda s: str(s.id))
            return senses[0].lemma if senses else None
    @lru_cache(maxsize=65536)
    def candidates(word):
        return tuple(sorted({v.replace("_", " ").strip() for v in words(word)
                             if v and v.casefold().strip().replace("_", " ") != word.casefold()}))
    candidates.first_lemma = lru_cache(maxsize=65536)(first)
    return candidates


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for language in FILES:
        print(language, checked(language, args.download))
