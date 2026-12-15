import unittest

from pipeline.io import hexdigest
from research_protocol.dash_fit import mapped, options


class FitTest(unittest.TestCase):
    def row(self,text,label):
        return dict(text=text,tokens=[1],length=1,sha=hexdigest(text.encode()),
                    source_id="case",lang="en",group="group",label=label)

    def test_symmetric_map(self):
        rows = [self.row("left–right, — − 1-2 :",i) for i in [0,1]]
        out = mapped(rows)
        self.assertEqual([r["text"] for r in out],["left-right, - − 1-2 :"]*2)
        for old,new in zip(rows,out,strict=True):
            self.assertNotIn("tokens",new)
            self.assertNotIn("length",new)
            self.assertIn("—",old["text"])
            self.assertEqual(old["sha"],new["sha"])
            self.assertNotEqual(new["sha"],new["input_sha"])

    def test_hash_and_noop(self):
        r = self.row("Words - x - y",0)
        self.assertEqual(mapped([r])[0]["input_sha"],r["sha"])
        with self.assertRaises(ValueError):
            mapped([dict(r,text=r["text"]+" ")])

    def test_design_guard(self):
        c = dict(model="model", epochs=5, lr=5e-5, batch=4, warmup_steps=50, weight_decay=.01,
                 accumulation=1, fp32=True, width=510, updates=640, eval_batch=12,
                 criterion="first highest validation AUROC on prefix", primary_cut=0,
                 inference="length-weighted logit difference over every non-overlapping block")
        self.assertEqual(options(c,"base").learning_rate,5e-5)
        for k in ("width","updates","eval_batch","weight_decay","epochs"):
            with self.assertRaises(ValueError):
                options(dict(c,**{k:0}),"base")
