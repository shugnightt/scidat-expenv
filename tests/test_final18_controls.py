from unittest import TestCase
from unittest.mock import patch
from research_protocol import final18_controls as c


def doc(index,part="test",origin="human",group="parent"):
    body="Record number "+str(index)
    return c.documents("demo","en",part,origin,index,body,group)


class Controls(TestCase):
    def test_priority_and_conflicts(self):
        earlier=doc(1)
        later=doc(2,"train")
        duplicate=doc(3,"train",group="different")
        duplicate["norm"]=earlier["norm"]
        mislabel=doc(4,"train","generated",group="third")
        mislabel["norm"]=doc(5)["norm"]
        pool=[[later],[mislabel],[earlier],[duplicate],[doc(5,group="last")]]
        with patch.dict(c.READERS,{"demo":lambda _:pool}):
            meta,cnt,out=c._scan("demo",set())
        self.assertEqual(out["en","human"],[[earlier]])
        self.assertEqual(out["en","generated"],[])
        self.assertEqual(sum(v for k,v in cnt.items() if k.startswith("conflict")),2)

    def test_paired_progress(self):
        h,g,g2,h2,g3=doc(1),doc(2,origin="generated"),doc(3,origin="generated"),doc(4,group="p2"),doc(5,origin="generated",group="p2")
        docs=[h,g,g2,h2,g3]
        with patch.object(c,"TARGET",1):
            self.assertEqual(c.collect(docs,True)[1],[h,g])
            h["value"]={"usable":True}
            g["value"]={"usable":False}
            self.assertEqual(c.collect(docs,True)[1],[g2])
            g2["value"]={"usable":True}
            group,pending=c.collect(docs,True)
            self.assertEqual((group["en","human"],group["en","generated"],pending),([h],[g2],[]))
            h["value"]={"usable":False}
            self.assertEqual(c.collect(docs,True)[1],[h2,g3])

    def test_no_language_or_label_imputation(self):
        with self.assertRaises(ValueError):
            c.human_or_machine(-1)
        with self.assertRaises(ValueError):
            c.human_or_machine(True)
        d=doc(7)
        self.assertEqual(d["priority"][0],0)
        self.assertEqual(doc(7,"validation")["priority"][0],1)
        self.assertEqual(doc(7,"train")["priority"][0],2)
