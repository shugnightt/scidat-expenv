from unittest import TestCase
from research_protocol.final18_explain import decompose
from research_protocol.assessment import statistics


class Components(TestCase):
    def test_equal_frequency_of_zeros_does_not_cancel(self):
        rows=[]
        for lang in ("ru","en"):
            for side in ("human","generated"):
                for i in range(24):
                    s=0. if i<4 else .005
                    rows.append(dict(lang=lang,origin=side,source_id=str(i),tts=7.+i*.02,
                        perturbation=.01,shuffle=s,change=dict(n_sent=2 if not s else 6,
                            unchanged=not s,moved=0 if not s else 4,n=100,available=20,
                            actual=14,target=70,lex_same=False)))
        point=statistics(rows)
        v=decompose(rows,point)
        z=v["shuffle_components"]
        self.assertGreater(point["kl_shuffle"],1)
        self.assertAlmostEqual(sum(z[k] for k in ("only_g","only_h","neither","both")),point["kl_shuffle"])
        self.assertAlmostEqual(sum(z["by_lang"].values()),point["kl_shuffle"])
        self.assertAlmostEqual(v["no_identity_sensitivity"]["value"],0.)
        self.assertLess(v["epsilon"]["1e-06"],point["kl_shuffle"])
        self.assertEqual(v["no_identity_sensitivity"]["n"],40)
