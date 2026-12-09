import csv
import tempfile
import unittest
from pathlib import Path

from pipeline.io import canonical, filehash, hexdigest, read, save
from measurement.statistics import index_shuffle, tts_histogram
from research_reproduction import benchmark, experiment, export
from research_reproduction.data_a import _semeval_languages
from research_reproduction.report import build_report
from research_reproduction.fetch_sources import Fetcher
from research_reproduction.sampling import catalog, select
from research_reproduction.smoke import fixture
from research_reproduction.targets import calibration, compare_target, freeze, verify_targets
from research_reproduction.bootstrap import cluster_draws, track_intervals
from research_reproduction.sensitivity import sensitivity


class FinalBenchmarkTest(unittest.TestCase):
    def test_published_groups_and_unpaired_bootstrap(self):
        docs = [dict(id=str(i), source_id=f"track/{i}", lang="en", origin=o, shuffle=(i+1)/9,
                     perturbation=(7-i)/9, tts=i+1, **({"topic_id":i%2} if i<4 else {}))
                for i,o in enumerate(["human","human","generated","generated","human","generated"])]
        counts, groups = cluster_draws(docs,32,71203)
        self.assertListEqual(counts[:,0].tolist(),counts[:,2].tolist())
        self.assertListEqual(counts[:,1].tolist(),counts[:,3].tolist())
        self.assertEqual(len(groups),3)
        result = track_intervals(docs,list(range(1,14)),12,1e-10,repeats=8,alignments=4)
        self.assertEqual(result["metrics"]["kl_shuffle"]["n_defined"],8)
        self.assertEqual(result["metrics"]["delta_shift"]["n_missing"],0)
        self.assertTrue(result["group_limitation"])
    def test_histograms_and_alignment(self):
        histogram = tts_histogram([1,1,1,2],[1,2,2,2],edges=list(range(1,14)))
        self.assertEqual(histogram["counts_h"][:2],[3,1])
        self.assertEqual(histogram["counts_g"][:2],[1,3])
        for profile in histogram["profiles"]:
            self.assertAlmostEqual(profile["value"],0)
            self.assertGreater(profile["sum"],0)
            self.assertGreater(profile["jsd"],0)
        edge = tts_histogram([7],[7])
        self.assertEqual((edge["edges"][0],edge["edges"][-1]),(7,8))
        differing = tts_histogram([1,1,2],[1,3])
        self.assertEqual(len(differing["one_sided_empty"]),2)
        self.assertNotEqual(*(r["value"] for r in differing["profiles"]))
        rows = [dict(lang="ru" if i%2 else "en",origin=origin,source_id=f"{origin}{i}",
                     shuffle=.5/(i+1) if origin=="human" else (i+1)/10)
                for origin in ("human","generated") for i in range(8)]
        result = index_shuffle(rows)
        self.assertEqual(result,index_shuffle(reversed(rows)))
        self.assertEqual(len(result["alignments"]),128)
        self.assertLess(result["low"],result["high"])
        self.assertIsNone(index_shuffle([{**r,"shuffle":0 if r["origin"]=="human" else 1} for r in rows])["value"])
        self.assertEqual(index_shuffle(rows[:2])["reason"],"no_shared_language_with_both_classes")
        repeated = [*rows,{**rows[0],"occurrence":1},{**rows[8],"occurrence":1}]
        self.assertEqual(index_shuffle(repeated)["n_h"],9)

    def test_language_scope_and_deduplication(self):
        def records(lang,label,n):
            return [dict(id=str((lang,label,i)),language=lang,label=label,text=str((lang,label,i)),split="test")
                    for i in range(n)]
        cfg = {"seed":42,"per_class":4,"split":"test","selection":"official-ru-en-v2"}
        with tempfile.TemporaryDirectory() as tmp:
            data = [r for l in ("en","ru","es") for c in ("human","machine") for r in records(l,c,6)]
            shuffled, stats, issues = select(reversed(data),"test",cfg,tmp)
            self.assertEqual(stats["selection_scope"],"full_bilingual")
            self.assertEqual(stats["sample"]["by_language"],{"en":4,"ru":4})
            self.assertEqual(shuffled, select(data,"test",cfg,tmp)[0])
            self.assertFalse(issues)
            data = records("en","human",6)+records("en","machine",4)+records("ru","machine",6)
            docs,stats,_ = select(data,"test",cfg,tmp)
            self.assertEqual(stats["selection_scope"],"full_monolingual")
            self.assertEqual({r["language"] for r in docs},{"en"})
            docs,stats,issues = select([*data,{**data[7],"id":"also-human","label":"human"},
                                        {**data[6],"id":"duplicate"}],"test",cfg,tmp)
            self.assertEqual(stats["exclusions"]["conflicting_text_groups"],1)
            self.assertEqual(stats["selection_scope"],"supplementary")
            self.assertEqual(len(docs),6)
            self.assertTrue(issues)
            self.assertFalse(any(row["text"]==data[7]["text"] for row in docs))
            self.assertEqual(select(records("es","human",4),"spanish",cfg,tmp)[0],[])

    def test_registered_source_metadata(self):
        self.assertEqual(len(catalog()),20)
        self.assertEqual(sum(bool(m["historical_release"]) for m in catalog().values()),14)
        with tempfile.TemporaryDirectory() as tmp:
            fetcher = Fetcher(Path(tmp))
            sha = hexdigest(b"original")
            def download(path):
                path.write_bytes(b"original")
            revision, urls = fetcher.web_files("outfox",catalog()["outfox"])
            self.assertTrue(all(revision in u for u in urls.values()))
            cached = fetcher.cached("fixture:official",download,sha)
            cached.write_bytes(b"corrupt")
            self.assertEqual(filehash(fetcher.cached("fixture:official",download,sha)),sha)
            self.assertEqual(len(list(fetcher.cache.glob("*.damaged-*"))),1)
        gold = [{"id":1,"text":"exact","label":0}]
        extra = [{"text":"exact","label":0,"domain":"outfox"}]
        self.assertEqual(list(_semeval_languages(gold,extra))[0]["language"],"en")
        for metadata in ([],[{**extra[0],"label":1}],[{**extra[0],"text":"other"}]):
            with self.assertRaises(ValueError):
                list(_semeval_languages(gold,metadata))

    def test_independent_metric_medians_and_profile_rejection(self):
        from measurement.profiles import metric_profiles
        profiles = metric_profiles({})
        def track(k,defined,delta,shuffle):
            coverage = {c:{"defined":defined,"selected":500} for c in ("human","machine")}
            return {"metrics":{"kl_tts":k,"delta_shift_abs":abs(delta) if delta is not None else None,
                               "kl_shuffle":shuffle,"index_shuffle":{"n_h":500,"n_g":500}},
                    "statistics":{"selection_scope":"full_monolingual"}, "coverage":{m:{"by_class":coverage} for m in profiles},
                    "observation_sha256":dict.fromkeys(profiles,"signature")}
        datasets = dict.fromkeys(catalog(),{})
        datasets.update(gpt2=track(0,400,-.4,.1),hc3=track(.2,399,None,.7))
        summary = {"mode":"research","backend":"live","datasets":datasets,"profiles":profiles,
                   "calibration_profiles":profiles}
        derived = calibration(summary)
        self.assertEqual(derived["kl_tts"]["value"],0)
        self.assertEqual(derived["kl_tts"]["without_coverage_cut"]["median"],.1)
        self.assertEqual(derived["delta_shift"]["value"],.4)
        self.assertAlmostEqual(derived["kl_shuffle"]["value"],.4)
        self.assertEqual(derived["kl_shuffle"]["common_shift_tracks"]["median"],.1)
        self.assertTrue(derived["kl_tts"]["preliminary"])
        obj = {"type":"scidat-benchmark-targets","schema":1,"mode":"research","backend":"live",
               "benchmark_id":"synthetic-target-validation","registry_size":len(datasets),
               **dict.fromkeys(("benchmark_archive_sha256","benchmark_receipt_sha256","input_manifest_sha256","summary_sha256"),"a"*64),
               "tracks_requested":list(datasets),"metrics":derived}
        obj["sha256"] = hexdigest(canonical(obj))
        self.assertEqual(compare_target(obj,"delta_shift",-.4,profiles["delta_shift"]["sha256"])["status"],"passed")
        self.assertEqual(compare_target(obj,"kl_shuffle",0,"paired-signed-elsewhere")["status"],"incomparable")
        self.assertEqual(compare_target(None,"kl_shuffle",0,"any")["status"],"threshold_unavailable")
        self.assertEqual(calibration({**summary,"datasets":{"gpt2":datasets["gpt2"]}})["kl_tts"]["reason"],"partial_registry")
        obj["metrics"]["delta_shift"]["value"]=0
        with self.assertRaises(ValueError):
            verify_targets(obj)

    def test_shared_smoke_archive_and_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root/"shared-smoke"
            run.mkdir()
            slug = "llmtrace-ru"
            cfg = experiment.initialize(run,experiment.PACKAGE/"protocol.json",[slug],"smoke","synthetic")
            fixture(root/"raw",slug)
            experiment.prepare(run,cfg,root/"raw",[slug])
            experiment.measure(run,cfg,[slug],["kl_tts","delta_shift","kl_shuffle","mle"])
            summary = experiment.summarize(run,cfg)
            entry = summary["datasets"][slug]
            self.assertEqual(entry["status"],"measured")
            self.assertEqual(entry["metrics"]["index_shuffle"]["n_h"],2)
            self.assertEqual(len(entry["metrics"]["tts_histogram"]["profiles"]),2)
            self.assertIsNotNone(entry["metrics"]["mle_human"]["mean"])
            self.assertIn("public_512",entry["shift_profiles"])
            html = build_report(run)
            profile_csv = html.parent/"independent-results.csv"
            with profile_csv.open(encoding="utf-8",newline="") as stream:
                row = next(r for r in csv.DictReader(stream) if r["scope"]=="ALL" and r["dataset"]==slug and
                           r["profile"]=="main" and r["metric"]=="delta_shift")
            self.assertEqual(float(row["value"]),entry["metrics"]["delta_shift"])
            self.assertIn(format(float(row["value"]),".7g"),html.read_text("utf-8"))
            # Resume the same frozen subset; no epochs, inference or membership changes.
            experiment.measure(run,cfg,[slug],["delta_shift"])
            self.assertEqual(experiment.summarize(run,cfg),summary)
            archive, receipt = root/"final.zip",root/"final.receipt.json"
            export.build(run,archive,0)
            self.assertEqual(read(receipt)["sha256"],filehash(archive))
            target = freeze(archive,receipt,root/"targets.json")
            self.assertTrue(all(r["reason"]=="technical_fixture" and r["value"] is None for r in target["metrics"].values()))
            small = sensitivity(archive,receipt,n=1,repeats=2)
            self.assertEqual(small["mode"],"smoke")
            self.assertEqual(len(small["turns"]),2)
            save(receipt,{**read(receipt),"size":0})
            with self.assertRaises(ValueError):
                freeze(archive,receipt,root/"other.json")
