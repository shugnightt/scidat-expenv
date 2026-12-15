import unittest

from pipeline.report import metric_section
from research_protocol.assessment import reconcile_full, statistics


class ScopeAuditTest(unittest.TestCase):
    def pairs(self,n):
        return [dict(lang="en",source_id=str(j),origin=k,tts=6+j+offset,
                     perturbation=.3-offset,shuffle=.2+j*.02+offset)
                for j in range(n) for k,offset in (("human",0.),("generated",.1))]

    def test_single_pair_and_empty(self):
        for n in (0,1):
            values = statistics(self.pairs(n))
            ref = dict(n_pairs=n,reason="fewer_than_two_pairs" if n else "no_eligible_pairs",
                       kltts=None,delta_shift=None,klshuffle_index=None,kl_h_to_g=None,
                       kl_g_to_h=None,wasserstein_tts=None)
            if n:
                self.assertIsNotNone(values["kl_tts"])
            reconcile_full(values,ref)
            self.assertEqual(values["reason"],ref["reason"])
            self.assertEqual(values["n"],[n,n])
            for k in ("kl_tts","delta","kl_shuffle","forward","reverse","jsd","wasserstein","small_alpha"):
                self.assertIsNone(values[k])
            with self.assertRaises(ValueError):
                reconcile_full(values,dict(ref,klshuffle_index=0.))

    def test_checked_values_and_missing(self):
        c = statistics(self.pairs(3))
        ref = dict(n_pairs=3,kltts=c["kl_tts"],delta_shift=c["delta"],klshuffle_index=c["kl_shuffle"],
                   kl_h_to_g=c["forward"],kl_g_to_h=c["reverse"],wasserstein_tts=c["wasserstein"])
        reconcile_full(c,ref)
        for k in ("kltts","delta_shift","klshuffle_index","kl_h_to_g","kl_g_to_h","wasserstein_tts"):
            for wrong in (ref[k]+.01,None):
                with self.assertRaises(ValueError):
                    reconcile_full(c,dict(ref,**{k:wrong}))

    def test_labels_and_historical_null(self):
        section = metric_section([dict(scope="ALL",klshuffle=.11112,klshuffle_index=.22223,
                                       wasserstein_tts=.33334),
                                  dict(scope="EN",klshuffle_reason="zero_observed_shuffle_mass",
                                       klshuffle_index_reason="zero_raw_shuffle_mass")])
        self.assertIn("W₁ TTS",section)
        self.assertLess(section.index("KL_shuffle · индексная"),section.index("KL_shuffle · парная"))
        self.assertLess(section.index("0.22223"),section.index("0.11112"))
        self.assertIn("0.33334",section)
        self.assertEqual(section.count("Сумма сдвигов перестановки равна нулю"),1)
