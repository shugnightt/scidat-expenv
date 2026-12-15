from collections import Counter
import json
import unittest

from pipeline.io import hexdigest, read
from research_protocol.discovery_reading import arm_counts, cases, on_common, orders, SCHEMA


def roster():
    return {f"{l}-{q}-{i}":dict(lang=l, quintile=q,
            sha256=hexdigest(f"{l}-{q}-{i}".encode()))
            for l in ("ru","en") for q in range(1,6) for i in range(12)}


def obs(flip, v):
    return dict(vote=True, flip=flip, together=v, same=v, gap_g=not v, gap_h=False, gap_unclear=False)


class DiscoveryReading(unittest.TestCase):
    def test_orders_ignore_missing_articles(self):
        docs = roster()
        flip = orders(docs)
        self.assertEqual(flip,orders(dict(reversed(list(docs.items())))))
        self.assertEqual(Counter((docs[i]["lang"],docs[i]["quintile"]) for i in flip),
                         {(l,q):6 for l in ("ru","en") for q in range(1,6)})
        docs.pop(next(iter(docs)))
        with self.assertRaises(ValueError):
            orders(docs)

    def test_full_messages(self):
        docs = roster()
        sid = "ru-1-0"
        article = 'вид "новый" \n ... à ' * 5000
        args = (docs,{sid:(sid,article)}, {},read(SCHEMA))
        first,reverse = list(cases("m",*args))
        self.assertEqual(first[2],reverse[2][::-1])
        for a,b in zip((first,reverse),cases("n",*args),strict=True):
            self.assertNotEqual(a[0],b[0])
            self.assertEqual(a[1]["flip"],b[1]["flip"])
            self.assertEqual(a[2],(article,sid) if a[1]["flip"] else (sid,article))
            body = json.loads(a[3]["messages"][-1]["content"])
            self.assertEqual(body,dict(A=a[2][0],B=a[2][1]))
        with self.assertRaises(ValueError):
            list(cases("m",docs,{sid:("wrong",article)}, {},read(SCHEMA)))

    def test_three_arm_intersection(self):
        a,b = obs(False,True),obs(True,False)
        pair = [{"x":b,"y":a},{"x":a,"y":b}]
        fewer = [{"x":a},{"x":b}]
        ids = ["x","y","z"]
        together = on_common(ids,dict(a=pair,b=pair,c=fewer),"vote")
        self.assertEqual(together["ids"],["x"])
        self.assertEqual(together["counts"]["a"]["same"],[0,1,0])
        self.assertEqual(arm_counts(ids,pair,"vote")["cells"]["same"],[0,0,2,0])
        self.assertEqual(arm_counts(ids,pair,"strict")["n"],0)
        with self.assertRaises(ValueError):
            arm_counts(ids,[pair[0],pair[0]],"vote")
