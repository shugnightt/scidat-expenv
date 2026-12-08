"""Pinned, language-specific WordNet resources for corpus perturbations."""
import argparse
from collections import defaultdict
from functools import lru_cache
import io
from pathlib import Path
import tempfile
import urllib.request
from zipfile import ZipFile

from pipeline.io import filehash
from transforms.dictionaries import FILES, ROOT, checked, lookup


OMW_SHA256 = "3b941e664852f3297b6040236626065796a2aaf7d7f9eec8779a3beaa1096c2d"
OMW_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/omw-1.4.zip"
OMW = ROOT / "corpora" / "omw-1.4.zip"
# Select a specific lexicon when a language has more than one resource.
OMW_LANGS = {
    "ar": ("arb", "arb"), "bg": ("bul", "bul"), "ca": ("mcr", "cat"),
    "es": ("mcr", "spa"), "eu": ("mcr", "eus"), "gl": ("mcr", "glg"),
    "id": ("msa", "ind"), "it": ("ita", "ita"), "pt": ("por", "por"),
    "zh": ("cow", "cmn"), "nl": ("nld", "nld"), "he": ("heb", "heb"),
    "ja": ("jpn", "jpn"), "no": ("nor", "nob"), "nb": ("nor", "nob"),
    "nn": ("nor", "nno"),
}


def verify_omw(download=False):
    if OMW.is_file() and filehash(OMW) == OMW_SHA256:
        return OMW
    if not download:
        raise ValueError("Missing or corrupt OMW 1.4. Run python -m research_reproduction.lexicons --download")
    OMW.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=OMW.parent, prefix=".omw-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        urllib.request.urlretrieve(OMW_URL, temporary)
        if filehash(temporary) != OMW_SHA256:
            raise ValueError("OMW 1.4 archive checksum mismatch")
        temporary.replace(OMW)
    finally:
        temporary.unlink(missing_ok=True)
    return OMW


def read_synsets(lines, iso3):
    """OMW v1 tab format: use same-language lemmas belonging to the same synset."""
    senses = defaultdict(set)
    members = defaultdict(set)
    for line in lines:
        fields = line.rstrip("\r\n").split("\t")
        if len(fields) != 3 or fields[1] != iso3 + ":lemma":
            continue
        synset, _, raw = fields
        lemma = raw.strip().replace("_", " ")
        if lemma:
            senses[lemma.casefold()].add(synset)
            members[synset].add(lemma)
    if not members:
        raise ValueError(f"No {iso3} lemmas in WordNet file")

    @lru_cache(maxsize=16384)
    def candidates(word):
        key = word.casefold()
        return tuple(sorted({lemma for s in senses.get(key, ()) for lemma in members[s]
                             if lemma.casefold() != key}))
    return candidates


def open_lexicon(language, additional, omw_path=None):
    """Return lookup and resource identity; distinguish unsupported from an installation error."""
    if language in FILES:
        _, url, checksum = FILES[language]
        path = ROOT / FILES[language][0]
        if language == "en" and not path.exists():
            import nltk
            for base in nltk.data.path:
                cached = Path(base) / FILES["en"][0]
                if cached.is_file() and filehash(cached) == checksum:
                    return lookup(language, cached), {"source": url, "sha256": checksum}
        return lookup(language, checked(language)), {"source": url, "sha256": checksum}
    if language in OMW_LANGS:
        directory, code = OMW_LANGS[language]
        member = f"omw-1.4/{directory}/wn-data-{code}.tab"
        with ZipFile(omw_path or verify_omw()) as archive, archive.open(member) as binary:
            with io.TextIOWrapper(binary, encoding="utf-8-sig") as lines:
                word_lookup = read_synsets(lines, code)
        return word_lookup, {"source": OMW_URL, "revision": "1.4", "sha256": OMW_SHA256, "member": member}
    if language in additional:
        spec = additional[language]
        for field in ("file", "source", "revision", "sha256", "iso3"):
            if not isinstance(spec.get(field), str) or not spec[field]:
                raise ValueError(f"Missing supplemental WordNet {language}.{field}")
        path = Path(spec["file"])
        if filehash(path) != spec["sha256"]:
            raise ValueError(f"Supplemental WordNet checksum mismatch for {language}")
        with path.open(encoding="utf-8-sig") as lines:
            word_lookup = read_synsets(lines, spec["iso3"])
        return word_lookup, {k: spec[k] for k in ("source", "revision", "sha256", "iso3")}
    return None, {"reason": f"no_verified_wordnet_for_language:{language}"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download missing pinned dictionaries")
    args = parser.parse_args()
    for lang in FILES:
        print(lang, checked(lang, args.download))
    print("OMW 1.4", verify_omw(args.download))
