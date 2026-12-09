import csv
import math
import tempfile
import unittest
from pathlib import Path

from pipeline.comparison import compare
from pipeline.io import canonical, filehash, hexdigest, read, save, table


def parent(path, *, named):
    settings = dict(analysis={"bins": 12, "pseudocount": .5, "shuffle_epsilon": 1e-10},
                    generation={}, measurement={"revision": path.name}, transforms={})
    save(path / "conditions.json", dict(run_id=path.name, synthetic=True, implementation={}, settings=settings))
    cohort, docs, members, measurements = [], [], [], []
    for i, lang in enumerate(("ru", "ru", "en", "en")):
        sid = "doc" + str(i)
        hashes = {o: hexdigest(canonical([sid, o])) for o in ("human", "generated")}
        cohort.append(dict(source_id=sid, lang=lang, status="ok", source_chars=100, generated_chars=110,
                           source_sha256=hashes["human"], article_sha256=hashes["generated"]))
        members.append(dict(source_id=sid, lang=lang, status="ok", quintile=3, reason=""))
        for origin, sha in hashes.items():
            shift = .2 if origin == "human" else .4
            doc = dict(source_id=sid, origin=origin, lang=lang, phd=None, mle=1.5, tts=3.,
                       perturbation=shift, shuffle=.12 * (1+i) if origin == "human" else .24,
                       status="ok", text_sha256=sha, measurement_signature=hexdigest(path.name.encode()))
            docs.append(doc)
            row = doc.copy()
            if named:
                main = dict(encoder="full", lexical_operator="perturbed", sentence_operator="shuffled",
                            perturbation=shift, shuffle=doc["shuffle"], reasons=[])
                control = dict(main, encoder="standard", perturbation=shift if origin == "human" else .1)
                if i == 0 and origin == "generated":
                    control.update(perturbation=None, reasons=["perturbation:zero_norm"])
                row["shift_profiles"] = {"main": main, "standard_512": control}
            measurements.append(row)
    save(path / "measurements.json", measurements)
    save(path / "cohort.json", cohort)
    save(path / "tables/summary.json", [{"scope": "ALL", "n_pairs": 4}])
    table(path / "tables/documents.csv", docs[0], docs)
    table(path / "tables/memberships.csv", members[0], members)


class FrozenProfileComparison(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.base = Path(area.name)
        self.left, self.right = self.base / "old", self.base / "new"
        parent(self.left, named=False)
        parent(self.right, named=True)

    def test_historical_and_named_observations(self):
        dest = self.base / "control"
        compare(self.left, self.right, dest, frozen_methods=True)
        result = read(dest / "comparison.json")
        parents = result["parents"]
        self.assertEqual(parents[0]["shift_observations"]["format"], "legacy_main_measurements")
        self.assertEqual(parents[1]["inputs"]["measurements.json"], filehash(self.right / "measurements.json"))
        results = {(r["control"], r["side"], r["profile"], r["metric"], r["scope"]): r
                   for r in result["profile_summary"]}

        def standard(side, profile, metric="perturbation", scope="ALL"):
            return results["standard_512", side, profile, metric, scope]

        absent = standard("left", "standard_512")
        self.assertEqual((absent["status"], absent["n_pairs"], absent["delta_shift"]), ("not_measured", 0, None))
        for side in ("left", "right"):
            self.assertEqual(standard(side, "main")["n_pairs"], 2)
            self.assertAlmostEqual(standard(side, "main")["delta_shift"], -math.log(2))
        self.assertAlmostEqual(standard("right", "standard_512")["delta_shift"], math.log(2))
        for scope in ("RU", "EN"):
            self.assertEqual(standard("right", "standard_512", scope=scope)["n_pairs"], 1)
            self.assertEqual(standard("right", "standard_512", scope=scope)["reason"], "fewer_than_two_pairs")
        row = standard("right", "standard_512", metric="shuffle")
        self.assertEqual(row["n_pairs"], 4)
        schedules = read(dest / "profile-alignments.json")
        schedule = schedules["standard_512/right/standard_512/ALL"]
        self.assertEqual(row["index_kl"], schedule["value"])
        self.assertEqual(len(schedule["alignments"]), 128)
        with (dest / "profile-memberships.csv").open(newline="", encoding="utf-8") as file:
            ledger = [m for m in csv.DictReader(file) if m["control"] == "standard_512" and m["metric"] == "perturbation"]
        self.assertEqual(sum(m["status"] == "excluded" for m in ledger), 2)
        self.assertTrue(any("generated: perturbation:zero_norm" in m["reason"] for m in ledger))
        self.assertTrue(any(m["reason"] == "language_balance" for m in ledger))
        with (dest / "profile-summary.csv").open(newline="", encoding="utf-8") as file:
            self.assertEqual(len(list(csv.DictReader(file))), len(results))
        self.assertIn("profile-memberships.csv", (dest / "report.html").read_text(encoding="utf-8"))
        self.assertEqual(results["operator_full", "right", "operator_full", "shuffle", "ALL"]["status"], "not_measured")

    def test_two_named_archives_use_intersection_and_check_raw_identity(self):
        parent(self.left, named=True)
        path = self.left / "measurements.json"
        rows = read(path)
        next(r for r in rows if r["source_id"] == "doc2" and r["origin"] == "human")[
            "shift_profiles"]["standard_512"]["perturbation"] = None
        save(path, rows)
        dest = self.base / "two_named"
        compare(self.left, self.right, dest, frozen_methods=True)
        common = [r for r in read(dest / "comparison.json")["profile_summary"]
                  if r["control"] == "standard_512" and r["scope"] == "ALL" and r["metric"] == "perturbation"]
        self.assertEqual(len(common), 4)
        self.assertTrue(all(r["n_pairs"] == 2 and r["status"] == "ok" for r in common))
        rows[0]["text_sha256"] = "0"*64
        save(path, rows)
        with self.assertRaisesRegex(ValueError, "document table disagree"):
            compare(self.left, self.right, self.base / "conflict", frozen_methods=True)
        self.assertFalse((self.base / "conflict").exists())
