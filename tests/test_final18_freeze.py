from unittest import TestCase
from collections import Counter
from research_protocol import final18_freeze as f


class IndependentIntake(TestCase):
    def setUp(self):
        self.order = [dict(block="b", lang="en", role="train" if i < 7 else "test", quintile=1,
                           h=f"h{i}", source_id=str(i), group=str(i), publication=f"paper{i}")
                      for i in range(8)]
        self.rows = {str(i):dict(d, valid=True, missing=[], reading="pass", g=f"g{i}",
                                 norm_h=f"h{i}", norm_g=f"g{i}", delivery=None,
                                 values={"intentionally": "not read"}) for i,d in enumerate(self.order)}
        self.rows["0"].update(delivery="failed", valid=False, reading=None, g=None)
        self.rows["1"].update(reading="hold", evidence="a")
        self.rows["2"].update(valid=False, missing=["mle"])
        self.rows["4"].update(norm_g="g3")
        self.rows["5"].update(norm_g="h7")
        self.quotas = {("en", 1, "train"): 1, ("en", 1, "test"): 2}

    def test_exact_order_both_sides_and_role_shortage(self):
        chosen, loss, gaps = f.choose(self.order, self.rows, self.quotas)
        self.assertEqual(chosen, ["3","7"])
        self.assertEqual(gaps, {"en/1/train":0, "en/1/test":1})
        self.assertEqual(Counter(d["result"] for d in loss),
                         dict(delivery=1, hold=1, measurement=1, duplicate=2, selected=2, surplus=1))
        for d in self.rows.values():
            d["values"] = None
        self.assertEqual(f.choose(self.order, self.rows, self.quotas)[0], chosen)

    def test_unknown_evidence_not_admissible(self):
        rec = dict(evidence="b", status="pass", reason="No actual issue", basis="Example", protocol="review")
        with self.assertRaises(ValueError):
            f.apply_dispositions(self.rows, {"1": rec})
        f.apply_dispositions(self.rows, {"1": dict(rec, evidence="a")})
        self.assertEqual(f.choose(self.order, self.rows, self.quotas)[0], ["1","7"])

    def test_duplicate_sources_always_fail(self):
        self.rows["0"].update(norm_h="h2")
        with self.assertRaises(ValueError):
            f.choose(self.order, self.rows, self.quotas)
