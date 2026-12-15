from pathlib import Path
import tempfile
import unittest

from pipeline.io import save,read
from research_protocol.claim_cards import (
    agreement, assign, blocks, complete, packet, parse, proposition,
    response, summarize,
)


class TestNumericalClaims(unittest.TestCase):
    def test_strata_complete_and_separate(self):
        docs = {str(i):dict(lang="ru",quintile=i+1) for i in range(3)}
        arms = {k:{i:("H","reference ２０１６") for i in docs} for k in ("v","w","z")}
        arms["z"]["2"] = ("H","no number")
        strata,key = assign(docs,arms)
        self.assertEqual(len(key),6)
        self.assertEqual(strata["ru3"],dict(n=1,common=1,eligible=0))
        for p in "ABC":
            self.assertEqual({v["sid"] for k,v in key.items() if k.startswith(p)},{"0","1"})
        for i in ("0","1"):
            self.assertEqual({v["name"] for v in key.values() if v["sid"]==i},set(arms))
        self.assertEqual(assign(docs,dict(reversed(list(arms.items())))),(strata,key))
        self.assertEqual(proposition("X ２０１６ end")["passage"],"X ⟦2016⟧ end")
        chosen = proposition("r"*601+"99"+"a"*600)
        self.assertEqual(chosen["start"],81)
        self.assertEqual(chosen["end"],1123)
        text = "sample 42 "*150+"\n\n\n"+"z"*700
        self.assertEqual("".join(blocks(text)),text)

    def test_lock_and_gate(self):
        plan = dict(cards={p+"01":dict(G=["use"],S=["brief"],H=["original"]) for p in "ABC"})
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            save(root/"private.json",plan)
            packet(root,plan,"G",True)
            with self.assertRaises((FileNotFoundError,ValueError)):
                complete(root,plan,"G",True)
            self.assertFalse((root/"G-sealed.json").exists())
            for phase,label in zip("GSH","OMF",strict=True):
                packet(root,plan,phase,True)
                for p in "ABC":
                    for n in "12":
                        response(root,plan,phase,p+n,p+"01 "+label+" 1 quantitative")
                states = complete(root,plan,phase,True)
            self.assertEqual(summarize(list(states.values()))["lower"],3)
            with self.assertRaises(ValueError):
                response(root,plan,"H","A2","A01 P 1 changed")
            with self.assertRaises(ValueError):
                parse("A01 P - none",plan,"S","A1",{"A01":{"label":"O"}})
            with self.assertRaises(ValueError):
                parse("A01 F 2 none",plan,"S","A1",{"A01":{"label":"O"}})
            with self.assertRaises(ValueError):
                parse("A01 M 1 none",plan,"S","A1",{"A01":{"label":"N"}})
            path = root/"G-A1.json"
            data = read(path)
            data["response"] += " "
            save(path,data)
            with self.assertRaises(ValueError):
                complete(root,plan,"H")

    def test_agreement_and_bounds(self):
        self.assertEqual(agreement(["ab","ba","?a"])["kappa"],-1)
        self.assertIsNone(agreement(["aa"])["kappa"])
        def one(a,b):
            return {"1":dict(zip("GSH",a,strict=True)), "2":dict(zip("GSH",b,strict=True))}
        s = summarize([one("OMF","QCM"),one("DFF","???"),one("???","OMP"),one("QPP","OMU")])
        self.assertEqual((s["joint"],s["lower"],s["upper"]),(2,1,2))
        self.assertEqual(s["factual"],{"MC-FM":1,"PM-PU":1})
