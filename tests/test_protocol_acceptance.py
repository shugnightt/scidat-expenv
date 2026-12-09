import csv
import tempfile
import unittest
from pathlib import Path

from pipeline.comparison import compare
from pipeline.io import canonical, hexdigest, read, save, table
from transforms.sat import assets_for, confirmed_ends


class FinalProtocolTests(unittest.TestCase):
    def test_v2_checker_rejects_resealed_generation_settings(self):
        from generation.protocol import PAIR_PATH, settings
        from generation.records import digest, write_record
        from generation.verify_v2 import CONFIG_SHA256, verify
        pair, cfg = read(PAIR_PATH), settings({})
        self.assertEqual(digest(cfg), CONFIG_SHA256)
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp)
            for changed in ({"seed": 41}, {"concurrency": 19}, {"article_max_completion_tokens": 32767}):
                with self.subTest(changed=changed):
                    write_record(result / "generation/snapshot.json", dict(
                        pair=pair, pair_sha256=digest(pair), config={**cfg, **changed}, synthetic=False))
                    with self.assertRaisesRegex(ValueError, "generation settings"):
                        verify(result)

    def test_strict_probability_boundary_and_whitespace(self):
        self.assertEqual(confirmed_ends("A. B.  ", [0,.25,0,0,.26,.4,0], .25), [5])
        self.assertEqual(confirmed_ends("A", [.25], .25), [])
        with self.assertRaises(ValueError):
            confirmed_ends("AA", [.9], .25)
        self.assertNotEqual(assets_for("sat-12l-sm"), assets_for("sat-3l-sm"))
        with self.assertRaises(ValueError):
            assets_for("unregistered")

    def test_frozen_method_control_verifies_both_article_hashes(self):
        cfg = {"bins":12, "pseudocount":.5, "shuffle_epsilon":1e-10}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("left", "right"):
                where = root/name
                members, cohort, observations = [], [], []
                for sid, lang in (("x","ru"),("y","en")):
                    hashes = {o:hexdigest(canonical([sid,o])) for o in ("human","generated")}
                    cohort.append(dict(source_id=sid,lang=lang,status="ok",source_chars=100,
                                       generated_chars=110,source_sha256=hashes["human"],article_sha256=hashes["generated"]))
                    members.append(dict(source_id=sid,lang=lang,status="ok",quintile=3,reason=""))
                    for origin, sha in hashes.items():
                        observations.append(dict(source_id=sid,origin=origin,lang=lang,phd=None,mle=1.5,tts=3.,
                                                 perturbation=.17,shuffle=.2,status="ok",text_sha256=sha,
                                                 measurement_signature=hexdigest(name.encode())))
                save(where/"conditions.json",dict(run_id=name,synthetic=True,implementation={},
                     settings=dict(analysis=cfg,generation={},measurement={"revision":name},transforms={})))
                save(where/"cohort.json",cohort)
                save(where/"tables/summary.json",[{"scope":"ALL","n_pairs":2}])
                table(where/"tables/documents.csv",observations[0],observations)
                table(where/"tables/memberships.csv",members[0],members)
            a,b = root/"left",root/"right"
            with self.assertRaisesRegex(ValueError,"methods differ"):
                compare(a,b,root/"normal")
            compare(a,b,root/"control",frozen_methods=True)
            audit = read(root/"control/comparison.json")
            self.assertEqual(audit["operation"],"frozen_method_control")
            self.assertEqual(audit["summary"][0]["phd_generated_defined"],0)
            cohort = read(b/"cohort.json")
            cohort[0]["article_sha256"] = "0"*64
            save(b/"cohort.json",cohort)
            with (b/"tables/documents.csv").open(newline="",encoding="utf-8") as file:
                docs = list(csv.DictReader(file))
            next(r for r in docs if r["source_id"]=="x" and r["origin"]=="generated")["text_sha256"] = "0"*64
            table(b/"tables/documents.csv",docs[0],docs)
            with self.assertRaisesRegex(ValueError, "both article hashes"):
                compare(a,b,root/"mismatch",frozen_methods=True)
