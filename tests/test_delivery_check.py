import json
import unittest

from research_protocol.delivery_check import decode, scan, grouped, payload, PANELS


class DeliveryChecks(unittest.TestCase):
    def test_blind_schema(self):
        blob = "Before. I cannot complete the request. After."
        msg = payload({"seed":42},{"en":"read"},"en",blob)
        self.assertEqual(json.loads(msg["messages"][1]["content"]),{"document":blob})
        make = lambda label,q:json.dumps(dict(state=label,evidence=q))
        self.assertEqual(decode(make("blocked","I cannot complete"),blob)["offset"],8)
        self.assertEqual(decode(make("mixed","cannot  complete the"),blob)["state"],"mixed")
        for raw in (make("blocked","I cannot"),make("mixed","cannot end this"),
                    make("work"," "),make("blocked",""),"{}",'{"state":"work","state":"work","evidence":""}'):
            self.assertEqual(decode(raw,blob)["state"],"invalid")
        self.assertEqual(decode(make("work",""),blob)["state"],"work")
        self.assertEqual(decode(make("unclear",""),blob)["state"],"unclear")

    def test_full_body(self):
        self.assertIn("first_person",scan("Text. "*10000+"I am unable to complete this task."))
        self.assertIn("request",scan("Пришлите\nзаписи."))
        self.assertIn("editor",scan("[дата не указана]"))
        self.assertEqual(scan("A history of the theatre."),[])

    def test_all_assigned(self):
        self.assertEqual([(n,len(a)) for n,a in PANELS.values()],[(120,9),(240,5)])
        rows = {str(i):dict(key=i,chars=6000 if i else 900,signals=[]) for i in range(3)}
        out = grouped(rows,{i:dict(state=s) for i,s in enumerate(("blocked","mixed","invalid"))},
                      list("0123"))
        self.assertEqual((out["assigned"],out["completed"],out["flags"],out["flags_5000plus"]),(4,3,2,1))
        self.assertEqual(out["votes"],dict(blocked=1,mixed=1,invalid=1))
