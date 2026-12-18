"""Editorial safeguards only. No documents, no network and no generation."""
import json
import unittest

from research_protocol import final18_reader as r


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.data=dict(language="en",SOURCE="Short available source.",COMMISSION="Full commission.",
                       RAW="**New trial** had 50 people.",removed_ranges=[[0,2,"bold"],[11,13,"bold"]],
                       PUBLISHED="New trial had 50 people.")
        self.record=dict(flags=[],random_control=False)
        self.good=dict(verdict="pass",code="ok",quote="",basis="",reason="Complete discussion.",checks=["ok"]*6)
        self.bad=dict(self.good,verdict="reject",code="results",quote="had 50 people",checks=["ok"]*4+["fail","ok"])

    def parsed(self,content,finish="stop"):
        return r.parse(dict(meta={"finish_reason":finish},raw=json.dumps(content)),self.data)

    def test_sent_in_full(self):
        cfg,wire=r.config()
        self.assertEqual(cfg["timeout_seconds"],60)
        self.assertEqual(cfg["retry_max_seconds"],60)
        for turn in (1,2,3):
            msg=r.request(wire,self.data,turn)
            self.assertEqual(json.loads(msg["messages"][-1]["content"]),self.data)
            self.assertEqual(msg["reasoning_effort"],"low")
        self.assertNotEqual(r.request(wire,self.data,1),r.request(wire,self.data,2))

    def test_unsupported(self):
        for ans in (self.parsed(dict(self.bad,quote="never stated")),
                    self.parsed(self.good,"length"),self.parsed(dict(self.good,checks=[])),
                    self.parsed(dict(self.good,checks=["ok"]*5+["check"]))):
            self.assertEqual(ans["verdict"],"invalid")
            self.assertEqual(r.decide([ans]*3,self.record),"hold")
        bad=self.parsed(dict(self.bad,basis="imaginary source"))
        self.assertTrue(bad["unverified_basis"])
        self.assertEqual(r.decide([bad]*3,self.record),"hold")

    def test_review_routing(self):
        good=self.parsed(self.good)
        bad=self.parsed(self.bad)
        self.assertEqual(r.decide([good],self.record),"pass")
        self.assertEqual(r.decide([good],dict(self.record,random_control=True)),"ask")
        self.assertEqual(r.decide([good],dict(self.record,flags=["copy10"])),"ask")
        self.assertEqual(r.decide([bad],self.record),"ask")
        self.assertEqual(r.decide([bad,bad],self.record),"reject")
        self.assertEqual(r.decide([bad,good],self.record),"ask")
        self.assertEqual(r.decide([bad,good,good],self.record),"hold")
        self.assertEqual(r.decide([bad,good,bad],self.record),"hold")
        self.assertEqual(r.decide([good,good],self.record),"pass")

    def test_prior_receipt_not_duplicated(self):
        self.assertNotEqual(r.keyname("a","12",1),r.keyname("a","12",2))
        self.assertNotEqual(r.keyname("b","12",1),r.keyname("a","12",1))


if __name__=="__main__":
    unittest.main()
