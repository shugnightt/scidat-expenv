import unittest

from research_protocol.trace_chains import eligible, choose
from research_protocol.trace_measure import check


def group():
    h = dict(label="human",data_type="article",text="H " * 100,prompt_type=None,idx=1)
    d = dict(h,label="ai",text="Draft",prompt_type="delete",prompt="a"+h["text"],idx=2)
    u = dict(d,text="Revised",prompt="c"+d["text"],prompt_type="update",idx=3)
    return [h,d,u]


class ChainTests(unittest.TestCase):
    def test_literal_both_steps_and_unique_parent(self):
        h,d,u = group()
        self.assertEqual(list(eligible([u,h,d])),[(h,d,u)])
        for rows in ([h,u],[h,d,u,h],[h,d,u,d],[h,d,dict(u,prompt="draft")],
                     [h,dict(d,prompt="different"),u],[h,d,dict(u,data_type="review")]):
            self.assertEqual(list(eligible(rows)),[])

    def test_multiple_updates_same_topic_and_cross_draw_exclusion(self):
        h,d,u = group()
        groups = {"x":[h,d,u],"y":[u,h,d,dict(u,idx=4)],"z":[h,d,u]}
        counts,picked = choose(groups,"en","article",({"x"},set()),set(),192)
        self.assertEqual(counts["linked"],4)
        self.assertEqual(counts["in_registry"],1)
        self.assertEqual(counts["available_topics"],2)
        self.assertEqual(counts["duplicate"],1)
        self.assertEqual(len(picked),1)
        self.assertEqual(choose({k:list(reversed(v)) for k,v in reversed(list(groups.items()))},
                                "en","article",({"x"},set()),set(),192)[1],picked)

    def test_short_document_is_counted_without_an_invented_tts(self):
        meta = dict(key="k",lang="en",origin="generated",text_sha256="hash")
        row = dict(meta,source_id="k",measurement_signature="sig",tts=None,
                   token_coverage=dict(input_sha256="hash",n_tokens=90,tokens_covered=90),
                   window_coverage=dict(n_tokens=90,width=100,stride=32,n_windows=0,covered=0,n_valid=0))
        check(row,meta,"windows","sig")
        with self.assertRaises(ValueError):
            check(dict(row,tts=0),meta,"windows","sig")
        with self.assertRaises(ValueError):
            check(row,dict(meta,key="m"),"windows","sig")
