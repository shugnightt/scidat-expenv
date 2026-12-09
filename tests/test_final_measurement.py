import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from measurement.encoders import document_embedding, encoder
from measurement.engine import configuration, measure
from measurement.bootstrap import bootstrap_index, draws_for, make_schedule, ORIGINS
from measurement.statistics import index_shuffle
from pipeline.dose_report import dose_report
from pipeline.io import read, save, table
from measurement.geometry import cosine_shift, Distances, mle, phd
from measurement.profiles import metric_profiles
from transforms import shuffle
from transforms.dose import calibration, verify_calibration
from transforms.lexical import inventory, public_substitute, substitute_available, word_spans


class FinalMeasurement(unittest.TestCase):
    def test_dose_report_preserves_denominators_and_null_panel(self):
        m = {"source_id":"A","lang":"en","quintile":2,"status":"ok","source_chars":12,"generated_chars":14}
        trace = {"A":2,"N":3,"k":1,"A_over_N":2/3,"k_over_N":1/3,"k_over_A":.5}
        encoder = {"original":{"n_tokens":7,"tokens_covered":7,"truncated_tokens":0},
                   "perturbed":{"input_sha256":"a"*64}}
        pairs = {("A",o):{"text_sha256":"b"*64,"perturbation_trace":trace,"shift_profiles":{
                 "main":{"perturbation":0,"e5_coverage":encoder,"reasons":[]}}} for o in ORIGINS}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            table(path/"profile-memberships.csv",("profile","source_id","metric","status"),
                  [{"profile":"main","source_id":"A","metric":"perturbation","status":"ok"}])
            save(path/"profile-summary.json",[])
            dose_report(path,[m],pairs,{"measurement":{"shift_profiles":["main"]}})
            result = read(path/"dose-analysis.json")
            self.assertEqual(result["calibration"]["status"],"not_calibrated")
            for group in result["groups"]:
                self.assertEqual(group["mean_shift"],0)
                self.assertEqual(group["average_dose"],1/3)
                self.assertEqual(group["token_coverage"],1)
            self.assertTrue((path/"dose-report.html").is_file())

    def test_partial_mle_keeps_each_k(self):
        cfg = configuration({})
        result = mle(Distances(np.arange(16.)[:,None],cfg),cfg)
        ten,fifteen,twenty = result["by_k"]
        self.assertGreater(ten["value"],0)
        self.assertGreater(fifteen["value"],0)
        self.assertEqual(twenty,{"k":20,"value":None,"reason":"insufficient_mle_neighbours"})
        self.assertIsNone(result["value"])

    def test_stratified_repeats_and_preordered_kl_match_direct_sort(self):
        docs = {o:[{"source_id":str(i),"lang": "ru" if i%2 else "en",
                    "shuffle": 0. if i%3==0 else .03*(i+j+1)} for i in range(8-j)]
                for j,o in enumerate(ORIGINS)}
        counts = {"human":np.array([3,1,1,0,1,2,1,2]),"generated":np.array([1,0,2,2,1,3,1])}
        schedules = {o:make_schedule(docs[o],counts[o]+1,o,128) for o in ORIGINS}
        values = bootstrap_index(schedules,counts)
        expanded = [{**r,"origin":o,"occurrence":occ} for o in ORIGINS
                    for r,n in zip(docs[o],counts[o],strict=True) for occ in range(n)]
        reference = index_shuffle(expanded)
        self.assertAlmostEqual(values, reference["value"], places=12)
        zero = {o:np.zeros_like(n) for o,n in counts.items()}
        self.assertIsNone(bootstrap_index(schedules,zero))
        pairs = [{"lang":d["lang"],"quintile":1+(i%3)} for i,d in enumerate(docs["human"])]
        draws = draws_for(pairs,17,71203)
        for p in pairs:
            same = [i for i,q in enumerate(pairs) if p==q]
            np.testing.assert_array_equal(draws[:,same].sum(axis=1),np.full(17,len(same)))

    def test_exact_unicode_coordinates_and_eligible_dose(self):
        source = "«Ёлка»,\tе\u0308лка  x_y 123  H2O  rock’n’roll co‐op MixED.\r\n"
        spans = list(word_spans(source))
        self.assertEqual([source[a:b] for a,b in spans], ["Ёлка","е\u0308лка","rock’n’roll","co‐op","MixED"])
        lookup = lambda word: (word, "ДВА_СЛОВА") if word == "ёлка" else (word,)
        positions, available = inventory(source, lookup)
        changed, trace = substitute_available(source, positions, available, 1, random.Random(42))
        self.assertEqual(changed, "«Два слова»,\tдва слова  x_y 123  H2O  rock’n’roll co‐op MixED.\r\n")
        self.assertEqual((trace["N"],trace["A"],trace["selected"],trace["k"]), (5,2,2,2))
        for density, count in ((400, 2), (500, None), (1, None)):
            args = (source, positions, available, 0.7)
            changed, trace = substitute_available(*args, random.Random(3), density=density)
            self.assertEqual(changed is None, count is None)
            self.assertEqual((changed, trace), substitute_available(*args, random.Random(3), density=density))
        _, empty = substitute_available("", [], {}, .7, random.Random(1))
        self.assertIsNone(empty["k_over_A"])
        self.assertIsNone(empty["A_over_N"])
        self.assertEqual(empty["reason"], "no_eligible_dictionary_positions")

    def test_literal_first_lemma_keeps_underscore_and_empty_lookup(self):
        first = {"Bank": "depository_financial_institution", "river": "river"}.get
        out, trace = public_substitute("  Bank,\tBank  river\r\n", 1, random.Random(42), first)
        self.assertEqual(out, "Bank, depository_financial_institution river")
        self.assertEqual(trace["k"], 1)
        self.assertTrue(public_substitute(" river\n", 1, random.Random(42), first)[1]["whitespace_only"])
        self.assertTrue(public_substitute("river", 1, random.Random(42), first)[1]["identity_transform"])

    def test_calibration_integer_grid_and_tamper(self):
        panel = [{"lang": l, "origin": o, "source_id": l, "text_sha256": "a"*64,
                  "N": n, "A": a} for l in ("ru", "en")
                 for o,n,a in (("human",200,40), ("generated",100,20))]
        record = calibration(panel, True)
        self.assertEqual(verify_calibration(record, True), 202)
        with self.assertRaises(ValueError):
            verify_calibration({**record, "D": 201}, True)
        zero = calibration([{**r, "A": 0} for r in panel], True)
        self.assertIsNone(zero["D"])

    def test_shuffle_identities_and_cosine(self):
        for text, spans in (("", []), ("One.", [(0,4)])):
            self.assertIsNone(shuffle(text, spans, .7, random.Random(0))[0])
        self.assertEqual(shuffle("A B",[(0,1),(2,3)],.7,random.Random(1))[0], "A B")
        self.assertEqual(shuffle("X X X",[(0,1),(2,3),(4,5)],.7,random.Random(1))[0], "X X X")
        self.assertEqual([cosine_shift([1,0], v) for v in ([1,0],[0,1],[-1,0],[0,0])], [0,1,2,None])

    def test_prefix_content_excludes_tail(self):
        text = " ".join(["base"]*510 + ["tail"])
        with encoder("text", configuration({}), True) as model:
            baseline, prefix = document_embedding(model, text, "prefix_content")
            full, coverage = document_embedding(model,text,"full")
            changed = text[:-4] + "other"
            tail, _ = document_embedding(model, changed, "full")
            same, _ = document_embedding(model, changed, "prefix_content")
            np.testing.assert_array_equal(baseline, same)
            self.assertEqual((prefix["tokens_covered"],prefix["truncated_tokens"]), (510,1))
            self.assertEqual(coverage["tokens_covered"],511)
            self.assertGreater(cosine_shift(full,tail),0)

    def test_independent_metric_selection_and_threshold_signature(self):
        source = "The trees by the river. They grow slowly every year. Birds live here."
        sample = {"source_id":"A","lang":"en","origin":"human","text":source}
        with tempfile.TemporaryDirectory() as temp, patch("measurement.engine.topology", side_effect=AssertionError):
            row, = measure([sample],Path(temp),{},progress=lambda *a,**kw:None,synthetic=True,metrics=["delta_shift"])
            self.assertNotIn("shuffle", row)
            self.assertIsNotNone(row["perturbation"])
            self.assertEqual(row["shift_profiles"]["main"]["perturbation"],row["perturbation"])
            self.assertEqual(row["shift_profiles"]["fixed_density"]["reasons"],
                             ["perturbation:no_frozen_achievable_density"])
            self.assertNotIn("fits",row)
            a,b = (row["shift_profiles"][name]["e5_coverage"] for name in ("main","standard_512"))
            self.assertEqual(a["perturbed"]["input_sha256"], b["perturbed"]["input_sha256"])
        baseline = metric_profiles({}, True)
        changed = metric_profiles({"analysis":{"pseudocount":1.e-6}},True)
        self.assertNotEqual(baseline["kl_tts"]["sha256"],changed["kl_tts"]["sha256"])
        self.assertEqual(baseline["delta_shift"],changed["delta_shift"])
        self.assertNotEqual(baseline["kl_shuffle"],metric_profiles({"transforms":{"sat_model":"sat-3l-sm"}},True)["kl_shuffle"])

    def test_global_tail_and_nonphysical_slope(self):
        class ScalingCloud:
            points = np.arange(120)
            limit = 1000000
            dense = None
            device = "cpu"
            def mst_energy(self, indices, alpha):
                return len(indices) ** self.power
        cloud = ScalingCloud()
        cloud.power = .9999
        self.assertGreater(phd(cloud,configuration({}),42)["value"],9990)
        cloud.power = 1.01
        fit = phd(cloud,configuration({}),42)
        self.assertIsNone(fit["value"])
        self.assertEqual(fit["reason"], "phd_slope_outside_domain")

    @unittest.skipUnless(os.environ.get("SCIDAT_TEST_STANDARD_E5")=="1","requires pinned E5+ST runtime")
    def test_direct_sentence_transformer_on_prefix_boundary(self):
        cfg = configuration({"device":"cpu"})
        if os.environ.get("SCIDAT_TEST_MODEL_CACHE"):
            cfg["model_cache"] = os.environ["SCIDAT_TEST_MODEL_CACHE"]
        with encoder("standard",cfg,False) as model:
            for n in (509,510,511):
                text = " ".join(["the"]*n)
                result, meta = document_embedding(model,text,"standard")
                direct = model.model.encode([text],show_progress_bar=False)[0]
                np.testing.assert_allclose(result,direct,rtol=1.e-6,atol=1.e-7)
                self.assertEqual((meta["n_tokens"],meta["tokens_covered"]),(n,min(n,510)))
                self.assertEqual(meta["truncated_tokens"],max(0,n-510))


if __name__ == "__main__":
    unittest.main()
