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
