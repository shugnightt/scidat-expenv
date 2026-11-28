import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from hashlib import sha256

import numpy as np

from .analysis import analyze, balance, length_strata, summarize
from .comparison import compare
from .io import read, save, table


class SummaryTests(unittest.TestCase):
    cfg = {"bins": 2, "pseudocount": 0.5, "shuffle_epsilon": 1.0}

    def test_divergences_from_saved_histogram(self):
        ids = ["a","b","c"]
        members = [{"source_id":i,"lang":lang,"status":"ok"} for i,lang in zip(ids,["en","ru","en"])]
        pairs = {}
        for origin, tts, shuf, pert in [("human",[1,1,1],[1,2,2],1), ("generated",[1,2,2],[2,1,1],2)]:
            for i,t,s in zip(ids,tts,shuf):
                pairs[i,origin] = dict(phd=t,mle=t,tts=t,shuffle=s,perturbation=pert)
        row,hist = summarize("ALL",members,pairs,self.cfg)
        p, q = np.array([.875,.125]), np.array([.375,.625])
        def kl(a,b):
            return sum(x*math.log(x/y) for x,y in zip(a,b))
        self.assertEqual([v["human_count"] for v in hist],[3,0])
        self.assertEqual([v["generated_count"] for v in hist],[1,2])
        self.assertEqual(row["n_pairs_en"],2)
        self.assertAlmostEqual(row["kltts"],abs(kl(p,q)-kl(q,p)))
        self.assertAlmostEqual(row["kl_sum"],kl(p,q)+kl(q,p))
        self.assertAlmostEqual(row["jsd"],(kl(p,(p+q)/2)+kl(q,(p+q)/2))/2)
        self.assertAlmostEqual(row["klshuffle"],kl(np.array([2,3,3])/8,np.array([3,2,2])/7))
        self.assertAlmostEqual(row["delta_shift"],-math.log(2))
        single,_ = summarize("RU",members,pairs,self.cfg)
        self.assertIsNone(single["jsd"])
        self.assertEqual(single["reason"],"fewer_than_two_pairs")

    def test_exclusions_and_empty_scopes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"cohort.json").write_text(json.dumps([{"source_id":"ru1","lang":"ru","status":"excluded",
                "source_chars":60,"generated_chars":0,"reason":"length_filter"}]),encoding="utf-8")
            (root/"measurements.json").write_text("[]", encoding="utf-8")
            rows = analyze(root,{"analysis":self.cfg})
            self.assertTrue(all(r["jsd"] is None for r in rows))
            self.assertEqual(rows[0]["n_excluded"],1)
            with (root/"tables"/"memberships.csv").open(encoding="utf-8",newline="") as file:
                self.assertEqual(next(csv.DictReader(file))["reason"],"length_filter")
            member = json.loads((root/"cohort.json").read_text("utf-8"))[0]
            member.update(status="ok",reason=None)
            (root/"cohort.json").write_text(json.dumps([member]),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Missing measurement"):
                analyze(root,{"analysis":self.cfg})

    def test_balance_uses_frozen_quintiles_and_is_symmetric(self):
        source = {str(i): {"source_id": str(i), "lang": "ru" if i < 3 else "en", "source_chars": i+5}
                  for i in range(5)}
        manifest = {"selection": {"strata": [
            {"lang": "ru", "selected": ["0", "1"], "quintile": 2},
            {"lang": "ru", "selected": ["2"], "quintile": 4},
            {"lang": "en", "selected": ["3"], "quintile": 2},
            {"lang": "en", "selected": ["4"], "quintile": 4}]}}
        strata, kind = length_strata(source, manifest)
        self.assertEqual(kind, "input_manifest")
        original = [{**r, "quintile": strata[sid], "status": "ok", "reason": None,
                     "rank_sha256": sha256(("scidat.balance.v1:42:" + sid).encode()).hexdigest()}
                    for sid, r in source.items()]
        expected = max(original[:2], key=lambda m: m["rank_sha256"])["source_id"]
        for swap in (False, True):
            members = [dict(m) for m in reversed(original)]
            if swap:
                for m in members:
                    m["lang"] = {"en": "ru", "ru": "en"}[m["lang"]]
            balance(members)
            self.assertEqual([m["source_id"] for m in members if m["reason"] == "language_balance"], [expected])
        no_peer = [dict(original[0])]
        balance(no_peer)
        self.assertEqual(no_peer[0]["reason"], "no_eligible_other_language")
        partial = {"selection": {"strata": manifest["selection"]["strata"][:1]}}
        with self.assertRaisesRegex(ValueError, "Incomplete length strata"):
            length_strata(source, partial)

    def test_comparison_shared_edges_and_frozen_source_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for which, adjustment in (("a", 0), ("b", 2)):
                path = root / which
                members, docs, cohort = [], [], []
                for i, lang in enumerate(("ru", "en", "ru", "en", "ru", "en")):
                    sid = str(i)
                    original_hash = sha256((sid + (which if i == 0 else "")).encode()).hexdigest()
                    generated_hash = sha256((sid + which + "generation").encode()).hexdigest()
                    cohort.append(dict(source_id=sid, lang=lang, status="ok", source_chars=100+i,
                                       generated_chars=110+i, source_sha256=original_hash, article_sha256=generated_hash))
                    members.append(dict(source_id=sid, lang=lang, status="ok", reason=""))
                    for origin in ("human", "generated"):
                        tts = (1.+i) if origin == "human" else (1.5+i+adjustment)
                        docs.append(dict(source_id=sid, origin=origin, lang=lang, phd=3., mle=4.,
                                         tts=tts, perturbation=.1, shuffle=.05, status="ok",
                                         text_sha256=original_hash if origin=="human" else generated_hash,
                                         measurement_signature="f"*64))
                save(path/"cohort.json",cohort)
                save(path/"conditions.json",dict(run_id=which, synthetic=True, implementation={},
                     settings=dict(analysis=self.cfg, generation={}, measurement={}, transforms={})))
                table(path/"tables/memberships.csv",members[0],members)
                table(path/"tables/documents.csv",docs[0],docs)
            output = root / "comparison"
            res = compare(root/"a",root/"b",output)
            self.assertEqual(res["n_pairs"],4)
            rows = read(output/"comparison.json")["summary"]
            self.assertEqual([r["n_pairs"] for r in rows], [4,4,2,2,2,2])
            with (output/"histogram.csv").open(encoding="utf-8") as stream:
                hist = list(csv.DictReader(stream))
            edges = lambda run: [(x["scope"],x["left"],x["right"]) for x in hist if x["run_id"] == run]
            self.assertEqual(edges("a"),edges("b"))
            with (output/"memberships.csv").open(encoding="utf-8") as stream:
                decisions = list(csv.DictReader(stream))
            self.assertEqual(decisions[0]["reason"],"source_identity_mismatch")
            self.assertEqual(sum(d["reason"]=="language_balance" for d in decisions),1)
            with self.assertRaisesRegex(ValueError,"new destination"):
                compare(root/"a",root/"b",output)
            condition = read(root/"b/conditions.json")
            condition["settings"]["transforms"]["seed"] = 67
            save(root/"b/conditions.json",condition)
            with self.assertRaisesRegex(ValueError,"methods differ"):
                compare(root/"a",root/"b",root/"bad")
            self.assertFalse((root/"bad").exists())
