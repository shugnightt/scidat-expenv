import math
import unittest
from unittest.mock import patch

from research_protocol.trace_outcomes import ROLES, early, joint, reuse, shared_draws


def sample():
    return [[dict(source_id=f"u{i}-{role}",pair_id=f"t{i}",origin="human" if k==0 else "generated",
                  role=role,lang="en",scenario="delete",tts=6.01+.123*i+.023*k, tokens=130,
                  reasons=[],perturbation=(1+i)*[.01,.04,.02][k],shuffle=.07+.038*(i+1)/(k+1))
             for k,role in enumerate(ROLES)] for i in range(8)]


class Outcomes(unittest.TestCase):
    def test_exact_ratio_and_missing(self):
        data = sample()
        data[4][1]["perturbation"] = None
        r = early(data)["delete"]
        self.assertEqual((r["assigned"],r["n"]),(8,7))
        self.assertAlmostEqual(r["abs_gain"],math.log(2.))
        for interval in (r["change"],r["gain"]):
            self.assertEqual(interval["n"],5000)
            for x in interval["q"]:
                self.assertAlmostEqual(x,math.log(2.))

    def test_positions(self):
        x = tuple("abcdefghij")
        self.assertEqual(reuse(x,x*2),dict(longest=10,share10=1.))
        self.assertEqual(reuse(x,x[:9])["share10"],0.)

    @patch("research_protocol.trace_outcomes.REPEATS",50)
    def test_whole_topic(self):
        data = sample()
        data[4][2].update(tts=None,reasons=["tts:too_short"])
        r,draws = joint(data)
        self.assertEqual(r["missing"],{"t4":{"revision":["tts:too_short"]}})
        self.assertEqual((r["assigned"],r["common"]),(8,7))
        self.assertTrue((draws["counts"]==shared_draws(7)).all())
        self.assertEqual(r["changes"]["adaptive"]["improves"][1],50)
        for label in ROLES[1:]:
            self.assertEqual(r["arms"][label]["native"]["n"],[7,7])
        self.assertEqual(r["arms"]["draft"]["counts"][0],r["arms"]["revision"]["counts"][0])
