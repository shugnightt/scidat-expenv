import json
import unittest

from pipeline.io import read
from research_protocol.writer_review import paired, with_vote, SCHEMA


class WriterReviewTest(unittest.TestCase):
    def answer(self, flip, finish="stop"):
        schema = read(SCHEMA)["schema"]
        data = dict(topic="same", purpose="compatible", evidence_gap="A_only")
        rec = dict(key="x", request="y", state="received",
                   response=dict(meta=dict(finish_reason=finish), raw=json.dumps(data)))
        return with_vote(dict(key="x", signature="y", flip=flip, error="bad_schema"), rec, schema)

    def test_vote_only(self):
        h_first = self.answer(False)
        g_first = self.answer(True)
        self.assertTrue(h_first["gap_h"] and g_first["gap_g"])
        self.assertFalse(h_first["gap_g"] or g_first["gap_h"])
        self.assertFalse(h_first.get("parsed") or h_first.get("strict"))
        self.assertIn("quote_a", g_first["missing"])

    def test_incomplete(self):
        self.assertNotIn("vote", self.answer(True,"length"))

    def test_embedded_missing(self):
        filled = [{"x":self.answer(False)}, {"x":self.answer(True)}]
        empty = [{}, {}]
        result = paired(["x","y"], empty, filled, filled)
        self.assertEqual(result["strict"]["n"], 0)
        self.assertEqual(result["vote"]["n"], 1)
        self.assertEqual(result["vote"]["scores"]["gap_g"]["counts"], [[0,1,0],[0,1,0]])
        self.assertEqual(result["vote"]["scores"]["together"]["bounds_second_minus_first"], [-0.5,0.5])
