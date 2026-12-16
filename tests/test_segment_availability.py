import unittest

import numpy as np
from research_protocol.assessment import statistics
from research_protocol.independent_primary import scalar
from research_protocol.paired_grid import verify_group
from research_protocol.segment_remeasurement import analyze


class Available(unittest.TestCase):
    def test_strict_primary_and_partial_diagnostic(self):
        parents=[dict(source_id=str(i),lang="en",quintile=1) for i in range(6)]
        rows=[dict(source_id=o+str(i),origin=o,lang="en",text_sha256=o+str(i),
                   pair_id=str(i),ordinal=0,measurement_signature="t",quintile=1,
                   windows=2,tokens=123,tts=6+.1*i,perturbation=.01*(1+i),shuffle=.02*(1+i))
              for o in ("human","generated") for i in range(6)]
        rows[-1].update(perturbation=None,reason="perturbation:no_eligible_dictionary_positions")
        with self.assertRaises(ValueError):
            verify_group([rows],parents,"segments","t")
        with self.assertRaises(ValueError):
            scalar(rows)
        with self.assertRaises(ValueError):
            verify_group([rows],parents,"whole","t",available_delta=True)
        verify_group([rows],parents,"segments","t",available_delta=True)
        point=statistics(rows)
        self.assertEqual(point["valid_delta"],[6,5])
        self.assertEqual(point["valid_shuffle"],[6,6])
        self.assertEqual(point["valid_tts"],[6,6])
        check=scalar(rows,available_delta=True)
        for key in ("kl_shuffle","delta","kl_tts","wasserstein"):
            self.assertAlmostEqual(check[key],point[key])
        self.assertAlmostEqual(point["delta"],np.log(.035/.03))
        result=analyze([rows,rows],np.linspace(6,7,13),available_delta=True)
        self.assertEqual(result["contrasts"][0]["joint"],0)
        for change in (dict(reason="other"),dict(shuffle=None),dict(tts=None),dict(origin="human")):
            with self.assertRaises(ValueError):
                verify_group([rows[:-1]+[dict(rows[-1],**change)]],parents,"segments","t",available_delta=True)
