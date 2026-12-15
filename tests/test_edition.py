from collections import Counter
import copy
import unittest
from unittest.mock import patch

from pipeline.io import hexdigest
from research_protocol import draft_render as dr
from research_protocol.assignment import proposal as original
from research_protocol.edition import PARENT, REPEAT, proposal, valid_writer


class Edition(unittest.TestCase):
    def test_exact_conditions(self):
        pair = proposal()
        dr.validate_pair(pair)
        source = original("writer-repeat")
        source["id"] = "scidat-"+PARENT
        self.assertTrue(valid_writer(pair,source))
        broken = copy.deepcopy(pair)
        broken["article"]["ru"]["text"] = broken["article"]["ru"]["text"].replace("{first}","{second}")
        self.assertFalse(valid_writer(broken,source))
        with self.assertRaises(ValueError):
            dr.validate_pair(broken)

    def test_counterbalance(self):
        rows = {str(i):dict(lang=("en","ru")[i%2]) for i in range(120)}
        orders = dr.orders(rows)
        self.assertEqual(orders,dr.orders(dict(reversed(list(rows.items())))))
        self.assertEqual(set(Counter((r["lang"],orders[i]) for i,r in rows.items()).values()),{30})
        rows.pop("30")
        with self.assertRaises(ValueError):
            dr.orders(rows)

    def test_assignment_then_both_drafts_no_original(self):
        pair = proposal()
        for lang in ("ru","en"):
            sid = lang+"-7"
            src = dict(lang=lang,text="Private source text.",source_id=sid)
            summary = "Writer's brief"
            ctrl = {sid:dict(lang=lang,source=hexdigest(src["text"].encode()))}
            drafts = {(sid,PARENT):"a_{text}",(sid,REPEAT):"b_{first}"}
            for rev in (0,1):
                with patch.object(dr,"current",return_value=(ctrl,{sid:rev},None,drafts)):
                    payload = dr.messages_for(pair["article"],"article",src,summary)
                    content = payload[-1]["content"]
                    self.assertTrue(content.startswith(summary))
                    self.assertNotIn(src["text"],content)
                    self.assertEqual(content.index("a_{text}")>content.index("b_{first}"),bool(rev))
                    self.assertEqual(content.count("a_{text}"),1)
                    self.assertEqual(content.count("b_{first}"),1)
                    self.assertTrue(content.endswith(pair["delivery"][lang]))
                    with self.assertRaises(ValueError):
                        dr.messages_for(pair["article"],"article",dict(src,text="Altered."),summary)
            first = dr.messages_for(pair["summary"],"summary",src,None)
            self.assertTrue(first[-1]["content"].endswith(src["text"]))
