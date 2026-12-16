from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch
import zipfile

from pipeline.io import filehash, hexdigest, read, save
from research_protocol import fresh_input as fresh
from research_protocol import replay_input as replay


def example(i):
    payload = ("Synthetic " + str(i) + " " + "x" * i).encode()
    doc = dict(source_id=str(i), duplicate_group=str(i), source_file=f"{i}.txt",
               path=f"texts/{i}.txt", lang="ru" if i % 2 else "en",
               sha256=hexdigest(payload), source_sha256=hexdigest(payload), chars=len(payload),
               bytes=len(payload), words=3, elibID=str(i), is_test=False)
    return doc, payload


def dataset(folder, i):
    doc, payload = example(i)
    (folder / "texts").mkdir(parents=True)
    (folder / doc["path"]).write_bytes(payload)
    save(folder / "manifest.json", dict(schema_version=1, dataset_id="synthetic", documents=[doc]))
    return filehash(folder / "manifest.json")


def prior_intakes(station, server):
    history = [dataset(station / "datasets" / "old", 1)]
    dataset(server / "vault/iter002-science400-v2/result/input", 1)
    dataset(server / "datasets/study60-continuation-v1", 2)
    dataset(server / "datasets/study260-replication-v1", 3)
    older = station / ".runtime/day15"
    older.mkdir(parents=True)
    i = 4
    for name, panels in replay.REPLAY.prior:
        docs, roles, receipts = [], {}, {}
        previous = i - 3
        with zipfile.ZipFile(older / (name + ".zip"), "w") as z:
            for panel in panels:
                doc, payload = example(i)
                docs.append(doc)
                roles[str(i)] = dict(h=doc["sha256"])
                receipts[panel] = dict(manifest_sha256=dataset(server / "datasets" / panel, i))
                z.writestr(name + "/" + doc["path"], payload)
                i += 1
            data = fresh.serialize(dict(dataset_id=name, count=len(docs), documents=docs,
                                        selection=dict(history=sorted(history), historical_groups=previous,
                                                       protected_groups=1)))
            z.writestr(name + "/manifest.json", data)
        history.append(hexdigest(data))
        save(server / "checks" / (name + ".json"),
             dict(roles=roles, panels=receipts, panel_sha256=hexdigest(data)))


def private_modules():
    # No local corpus or private Python package is used, even on an input station.
    pool, selection, release, prep = map(ModuleType, ("selection.pool", "selection",
                                                     "selection.release", "preprocessing"))
    selection.release = release
    rows = []
    for i in [1, 4, 5, 6, 7, 8, *range(10, 90)]:
        doc, _ = example(i)
        rows.append(dict(file=doc["source_file"], duplicate_group=str(i), sha256=doc["sha256"],
                         meta_elibID=str(i), meta_is_test="1" if i == 8 else "0",
                         audit_is_test="0", audit_exact_cross_split="0", lang=doc["lang"],
                         normalized_length=doc["chars"], length=doc["chars"], meta_SRSTI="",
                         meta_year="", lang_score="1", is_imrad_article="0"))
    pool.load_pool = lambda path: (dict(scan_id="test", policy_version=1, catalog_sha256="test"), rows)
    pool.verified_bytes = lambda path, row: example(int(row["duplicate_group"]))[1]
    release.candidates = lambda data, seed: {lg: [[r] for r in data if r["lang"] == lg]
                                             for lg in ("ru", "en")}
    release.PACKAGE_GUIDE = release.TEXT_GUIDE = "Synthetic"
    release.__file__ = __file__
    prep.normalize = lambda payload: (payload.decode(), {})
    prep.identity = lambda: "synthetic"
    return {m.__name__: m for m in (pool, selection, release, prep)}


class ReplayInput(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.station = Path(tmp.name).resolve() / "local"
        self.server = self.station.parent / "server"
        self.archive = self.station / ".runtime/day16" / replay.ARCHIVE
        prior_intakes(self.station, self.server)

    def pack(self):
        with patch.dict(sys.modules, private_modules()), redirect_stdout(StringIO()):
            replay.pack(self.station, self.archive)
        return filehash(self.archive)

    def test_isolated_admission_and_replay(self):
        self.assertEqual(replay.REPLAY.seed, 2026121601)
        self.assertEqual(replay.REPLAY.expected, {"ru": 40, "en": 40})
        self.assertEqual([k for k, _ in replay.REPLAY.prior],
                         [fresh.ORIGINAL.name, fresh.REFRESH.name, fresh.EXEMPLARS.name])
        digest = self.pack()
        for _ in range(2):
            with redirect_stdout(StringIO()):
                replay.admit(self.server, self.archive, digest)
        roles = replay.verify(self.server)
        self.assertEqual(set(roles), set(map(str, range(10, 90))))
        self.assertEqual(Counter(r["role"] for r in roles.values()),
                         dict(train=60, validation=10, internal_test=10))
        path = self.server / "checks" / (replay.REPLAY.name + ".json")
        altered = read(path)
        altered["roles"]["10"]["role"] = "invalid"
        save(path, altered)
        with self.assertRaisesRegex(ValueError, "receipt"):
            replay.verify(self.server)

    def test_history_and_transport(self):
        digest = self.pack()
        with self.assertRaisesRegex(ValueError, "Transport"):
            replay.admit(self.server, self.archive, "0" * 64)
        path = self.server / "checks" / (fresh.EXEMPLARS.name + ".json")
        save(path, dict(read(path), panel_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "Prior package"):
            replay.admit(self.server, self.archive, digest)
        self.assertFalse((self.server / "datasets" / replay.PANEL).exists())

    def test_protect_destination_and_reject_history_drift(self):
        with self.assertRaisesRegex(ValueError, "private destination"):
            replay.pack(self.station, self.station / replay.ARCHIVE)
        dataset(self.station / "datasets" / "changed", 100)
        with self.assertRaisesRegex(ValueError, "allocation"):
            self.pack()
        self.assertFalse(self.archive.exists())

    def test_reject_swapped_quintiles_and_damage(self):
        digest = self.pack()
        with redirect_stdout(StringIO()):
            replay.admit(self.server, self.archive, digest)
        panel = self.server / "datasets" / replay.PANEL
        docs = read(panel / "manifest.json")["documents"]
        rows = sorted(docs, key=lambda d: (d["lang"], d["quintile"]))
        rows[0]["quintile"], rows[8]["quintile"] = 2, 1
        with self.assertRaisesRegex(ValueError, "length stratum"):
            replay.allocation(rows)
        (panel / rows[0]["path"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            replay.verify(self.server)


if __name__ == "__main__":
    unittest.main()
