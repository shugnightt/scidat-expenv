import unittest

import numpy as np
from research_protocol.segment_remeasurement import analyze,decompose


def group(source):
    return [dict(pair_id=str(i),source_id=f"{source}.{label}.{i}",lang="en",ordinal=0,
                 text_sha256=f"{label}.{i}",origin=label,tokens=120,windows=2,
                 tts=6.01+.083*i+.13*(label=="generated")+.017*source,
                 perturbation=.02+.001*i+.005*source,shuffle=.07+.02*i+.009*source)
            for label in ("human","generated") for i in range(5+int(label=="human"))]


class Remeasured(unittest.TestCase):
    def test_controlled_zero_and_strict_win(self):
        matrix = [[[t,d,k,w,d,1,1] for t,d,k,w in line]
                  for line in ([(4,3,7,5),(2,2,6,9)],[(1,6,9,3),(1,5,4,0)])]
        result = decompose(matrix)[0]
        self.assertEqual(result["joint"],1)
        self.assertEqual(result["official"][:3],[3,-2,3])
        self.assertEqual(result["h"][:3],[2,-3,0])
        self.assertEqual(result["g"][:3],[1,1,3])

    def test_actual_scores_and_h_check(self):
        samples = [group(0),group(1)]
        out = analyze(samples,np.linspace(6,7,13))
        self.assertEqual(out["h"][1]["same_id"],0)
        self.assertEqual(out["cells"][0][1]["n_index"],5)
        self.assertAlmostEqual(out["h"][1]["tts"]["mean"],.017)
        samples[0][0]["text_sha256"]="different"
        with self.assertRaises((ValueError,RuntimeError)):
            analyze(samples,np.linspace(6,7,13))
