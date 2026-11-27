import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .analysis import analyze, summarize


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
