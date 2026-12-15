"""End-to-end offline CLI acceptance. All mutable data lives in temporary workspaces."""
import base64
import bisect
import csv
import hashlib
import json
import math
import os
from html.parser import HTMLParser
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
RUN = "cli-technical-check"
SETTINGS = {"measurement": {"tts_width": 32, "tts_stride": 12, "phd_min_points": 6,
                            "phd_scales": 5, "phd_repeats": 3, "phd_alpha": 2.0, "mle_k": [4],
                            "tts_phd_min_points": 6, "tts_workers": 1}}
SENTENCES = {
    "en": [
        "The first instrument recorded the changing angle during the quiet interval.",
        "Measurements from the northern station were grouped by temperature and date.",
        "One observer timed the return signal while a second observer read the scale.",
        "Variability was largest after a long pause between successive observations.",
        "The fitted slope changed when the final observation was omitted.",
        "Under moderate illumination each reference mark remained visible in the photograph.",
        "The corresponding residuals describe departures from the provisional calibration.",
        "Several independent estimates supported the same ordering of the samples.",
    ],
    "ru": [
        "На первой станции измеряли угол наклона поверхности в течение пробного периода.",
        "Оператор сравнивал положение стрелки с отметками новой калибровочной шкалы.",
        "Наблюдения из южного сектора распределили по времени регистрации и температуре.",
        "После длительного перерыва амплитуда возвратного сигнала заметно уменьшилась.",
        "Исключение последнего отсчёта изменило оценку наклона линии.",
        "При умеренном освещении границы образца отчётливо видны на контрольном снимке.",
        "Остатки позволяют сравнить качество двух независимых способов калибровки.",
        "Итоговая последовательность образцов сохранилась во всех повторных измерениях.",
    ],
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def dataset(path, *, changed=False, long_text=False):
    (path / "texts").mkdir(parents=True)
    rows = []
    for lang, base in SENTENCES.items():
        for index in range(2):
            sid = f"{lang}-{index}"
            shifted = base if index == 0 else list(reversed(base))
            text = " ".join(shifted) + (" Trial " if lang == "en" else " Опыт ") + str(index + 1) + "."
            if long_text:
                # Exercise full Unicode slices above 5000 without inflating the synthetic token cloud.
                text += "\r\n" + ("z" if lang == "en" else "ё") * 5000 + "."
            if changed and sid == "ru-0":
                text += " Дополнительное измерение."
            raw = text.encode("utf-8")
            filename = sid + ".txt"
            (path / "texts" / filename).write_bytes(raw)
            rows.append({"source_id": sid, "source_file": filename, "duplicate_group": sid, "lang": lang,
                         "path": "texts/" + filename, "chars": len(text), "bytes": len(raw), "words": len(text.split()),
                         "sha256": sha(raw), "source_bytes": len(raw), "source_chars": len(text), "source_sha256": sha(raw)})
    manifest = {"schema_version": 1, "dataset_id": "cli-fixture", "count": len(rows),
                "languages": {"ru": 2, "en": 2}, "documents": rows,
                "pool": {"scan_id": "fixture", "policy_version": "fixture", "catalog_sha256": sha(b"fixture")},
                "normalization": {"mode": "fixture"}, "selection": {"mode": "balanced", "requested_count": 4}}
    (path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


class HTMLTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = []
        self.cell = None
        self.in_metrics = False
        self.targets = set()
        self.links = []
        self.current_link = None
        self.images = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.targets.add(attrs["id"])
        if tag == "a" and "href" in attrs:
            self.current_link = attrs["href"]
            self.links.append(attrs["href"])
        if tag == "img" and "src" in attrs:
            self.images.append((self.current_link, attrs["src"]))
        if tag == "table":
            self.in_metrics = attrs.get("id") == "metrics"
        if not self.in_metrics:
            return
        if tag == "tr":
            self.row = []
        elif tag == "td" or tag == "th" and attrs.get("scope") == "row":
            self.cell = ""

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag == "a":
            self.current_link = None
        if not self.in_metrics:
            return
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(self.cell.strip())
            self.cell = None
        elif tag == "tr" and self.row:
            self.rows.append(self.row)
        elif tag == "table":
            self.in_metrics = False


class PipelineTest(unittest.TestCase):
    def assert_report_files(self, folder, summary):
        page = HTMLTable()
        page.feed((folder / "report.html").read_text(encoding="utf-8"))
        page.close()
        self.assertIn("metrics", page.targets)
        urls = [urlsplit(url) for url in page.links]
        for url in urls:
            if url.scheme in ("http", "https", "data"):
                continue
            self.assertFalse(url.scheme or url.netloc, url.geturl())
            if url.path:
                ref = Path(unquote(url.path))
                self.assertFalse(ref.is_absolute(), url.path)
                self.assertTrue((folder / ref).is_file(), f"Broken link in {folder}: {url.path}")
            elif url.fragment:
                self.assertIn(unquote(url.fragment), page.targets)

        charts = ("tts-distributions.svg", "phd-distributions.svg", "mle-distributions.svg",
                  "semantic-shifts.svg", "document-lengths.svg")
        linked_names = {Path(unquote(url.path)).name for url in urls if not url.scheme}
        self.assertCountEqual([href for href, _ in page.images], charts)
        for chart, source in page.images:
            header, payload = source.split(",", 1)
            self.assertEqual(header, "data:image/svg+xml;base64")
            svg = (folder / chart).read_bytes()
            self.assertIn(b"<svg", svg)
            self.assertEqual(base64.b64decode(payload, validate=True), svg, chart)
        json_name, csv_name = "target-comparison.json", "target-comparison.csv"
        self.assertTrue({json_name, csv_name}.issubset(linked_names))
        targets = read(folder / json_name)
        observed = next(row for row in summary if row["scope"] == "ALL")
        metrics = {"kltts", "delta_shift", "klshuffle_index"}
        projected = {r["metric"]: r for r in csv_rows(folder / csv_name)}
        self.assertEqual({r["metric"] for r in targets["rows"]}, metrics)
        self.assertEqual(set(projected), metrics)
        for row in targets["rows"]:
            key = row["metric"]
            value = observed[key]
            self.assertEqual(row["scope"], "ALL")
            self.assertEqual(row["observed"], value)
            self.assertEqual(row["compared"], abs(value) if key == "delta_shift" else value)
            self.assertIsNone(row["limit"])
            self.assertIsNone(row["gap"])
            self.assertIsNone(row["pass"])
            self.assertEqual(row["status"], "threshold_unavailable")
            self.assertEqual(projected[key]["gap"], "")
            self.assertEqual(len(row["profile_sha256"]), 64)
        return page

    def cli(self, *args, success=True, profile=True):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MPLCONFIGDIR": str(self.temp / "mpl"),
               "PYTHONIOENCODING": "utf-8", "SCIDAT_PROFILE": "1" if profile else "0"}
        env.pop("LLM_API_KEY", None)
        proc = subprocess.run([sys.executable, str(ROOT / "run.py"), *map(str, args)], cwd=self.temp,
                              capture_output=True, encoding="utf-8", errors="replace", timeout=180, env=env)
        if success:
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        else:
            self.assertNotEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        return proc

    def start(self, package, *, success=True):
        return self.cli("start", "--dataset", package, "--run", RUN, "--workspace", self.server,
                        "--config", self.config, "--synthetic", "--foreground", success=success)

    def test_resume_after_worker_stops_between_generation_and_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.temp = Path(tmp)
            self.server = self.temp / "workspace"
            package = self.temp / "package"
            self.config = self.temp / "config.json"
            self.config.write_text(json.dumps(SETTINGS), encoding="utf-8")
            dataset(package)
            marker = self.temp / "entered-measurement"
            # Stop only this test's worker, at a known boundary after its real writes.
            probe = (
                "import sys,time; from pathlib import Path; "
                "sys.path.insert(0, sys.argv.pop(1)); marker=Path(sys.argv.pop(1)); "
                "import run, pipeline.iteration as it; "
                "it.measure=lambda *a,**kw: (marker.touch(), time.sleep(90)); "
                "raise SystemExit(run.main())"
            )
            env = {**os.environ, "SCIDAT_PROFILE":"1", "PYTHONDONTWRITEBYTECODE":"1",
                   "MPLCONFIGDIR": str(self.temp / "mpl")}
            cmd = [sys.executable, "-B", "-c", probe, str(ROOT), str(marker), "start",
                   "--workspace", str(self.server), "--run", RUN, "--dataset", str(package),
                   "--config", str(self.config), "--synthetic", "--foreground"]
            with subprocess.Popen(cmd, cwd=self.temp, env=env) as worker:
                try:
                    deadline = time.monotonic() + 45
                    while not marker.exists() and worker.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.1)
                    self.assertTrue(marker.exists(), "Worker did not reach the checkpoint")
                finally:
                    if worker.poll() is None:
                        worker.terminate()
                    worker.wait(timeout=20)
            run_dir = self.server / "runs" / RUN
            generation = run_dir / "result/generation"
            before = {p: sha(p.read_bytes()) for p in generation.rglob("attempt-*.json")}
            self.assertEqual(len(before), 8)
            self.start(package)
            self.assertEqual(before, {p: sha(p.read_bytes()) for p in generation.rglob("attempt-*.json")})
            self.assertEqual(read(run_dir / "receipt.json")["session_count"], 2)
            sessions = read(run_dir / "result/profiling/summary.json")["sessions"]
            self.assertTrue(any(s["status"] == "interrupted" and s["unfinished"] for s in sessions))

    def assert_machine_results(self, result):
        measurements = read(result / "measurements.json")
        self.assertEqual(len(measurements), 8)
        self.assertEqual({m["source_id"] for m in measurements}, {"en-0", "en-1", "ru-0", "ru-1"})
        self.assertEqual({m["origin"] for m in measurements}, {"human", "generated"})
        values = {}
        for row in measurements:
            windows = row["windows"]
            self.assertGreater(len(windows), 1)
            self.assertEqual(windows[0]["start"], 0)
            self.assertEqual(windows[-1]["end"], row["window_coverage"]["n_tokens"])
            for previous, current in zip(windows, windows[1:]):
                self.assertLessEqual(current["start"], previous["end"])
            valid = all(w["value"] is not None for w in windows)
            if valid:
                mean = statistics.fmean(w["value"] for w in windows)
                self.assertAlmostEqual(row["tts"], mean)
                values[row["source_id"], row["origin"]] = mean
            else:
                self.assertIsNone(row["tts"])

        summary = read(result / "tables/summary.json")
        summary_csv = csv_rows(result / "tables/summary.csv")
        self.assertEqual([r["scope"] for r in summary], [r["scope"] for r in summary_csv])
        self.assertEqual({r["scope"] for r in summary}, {"ALL", "RU", "EN"})
        hist = csv_rows(result / "tables/histogram.csv")
        members = csv_rows(result / "tables/memberships.csv")
        persisted_windows = csv_rows(result / "tables/windows.csv")
        self.assertEqual(len(persisted_windows), sum(len(r["windows"]) for r in measurements))
        window_lookup = {(r["source_id"], r["origin"], int(r["window_index"])): r for r in persisted_windows}
        for document in measurements:
            for index, window in enumerate(document["windows"]):
                saved = window_lookup[document["source_id"], document["origin"], index]
                self.assertEqual((int(saved["start"]), int(saved["end"])), (window["start"], window["end"]))
                if window["value"] is not None:
                    self.assertAlmostEqual(float(saved["value"]), window["value"])
                else:
                    self.assertEqual(saved["value"], "")
        table = self.assert_report_files(result, summary)
        expected_html = []
        for row, csv_row in zip(summary, summary_csv):
            scope = row["scope"]
            bins = [h for h in hist if h["scope"] == scope]
            kept = [m["source_id"] for m in members if m["status"] == "ok"
                    and (scope == "ALL" or m["lang"].upper() == scope)]
            self.assertEqual(len(kept), row["n_pairs"])
            self.assertGreaterEqual(row["n_pairs"], 2, f"Fixture needs two valid pairs for {scope}")
            edges = [float(h["left"]) for h in bins] + [float(bins[-1]["right"])]
            probabilities = {}
            for origin in ("human", "generated"):
                counts = [0] * len(bins)
                for sid in kept:
                    mean = values[sid, origin]
                    self.assertLessEqual(edges[0], mean + 1e-11)
                    self.assertLessEqual(mean, edges[-1] + 1e-11)
                    index = max(0, min(len(counts) - 1, bisect.bisect_right(edges, mean) - 1))
                    counts[index] += 1
                self.assertEqual(counts, [int(h[origin + "_count"]) for h in bins])
                alpha = row["pseudocount"]
                probs = [(n + alpha) / (len(kept) + len(counts)*alpha) for n in counts]
                for p, h in zip(probs, bins):
                    self.assertAlmostEqual(p, float(h[origin + "_probability"]))
                probabilities[origin] = probs
            def kl(p, q):
                return math.fsum(x * math.log(x/y) for x, y in zip(p, q))
            p, q = probabilities["human"], probabilities["generated"]
            forward, reverse = kl(p, q), kl(q, p)
            midpoint = [(x+y)/2 for x, y in zip(p, q)]
            self.assertAlmostEqual(row["kl_h_to_g"], forward)
            self.assertAlmostEqual(row["kl_g_to_h"], reverse)
            self.assertAlmostEqual(row["kltts"], abs(forward - reverse))
            self.assertAlmostEqual(row["kl_sum"], forward + reverse)
            self.assertAlmostEqual(row["jsd"], (kl(p, midpoint) + kl(q, midpoint))/2)
            self.assertLessEqual(row["jsd"], math.log(2) + 1e-12)
            self.assertGreaterEqual(row["jsd"], -1e-12)
            cols = ("scope", "n_pairs", "kltts", "kl_h_to_g", "kl_g_to_h", "wasserstein_tts",
                    "kl_sum", "jsd", "delta_shift", "klshuffle_index", "klshuffle")
            expected_html.append(["—" if row[k] is None else format(row[k], ".5g") if isinstance(row[k], float)
                                  else str(row[k]) for k in cols])
            for key in cols[2:]:
                if row[key] is not None:
                    self.assertAlmostEqual(float(csv_row[key]), row[key])
        self.assertEqual(table.rows, expected_html)
        self.assertGreater(len(values), 0)

    def test_full_iteration_import_resume_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.temp = Path(tmp)
            self.server = self.temp / "server workspace"
            local = self.temp / "analysis workspace"
            package = self.temp / "input package"
            self.config = self.temp / "pilot.json"
            self.config.write_text(json.dumps(SETTINGS), encoding="utf-8")
            dataset(package, long_text=True)
            self.start(package)
            archive = self.server / "exports" / (RUN + ".zip")
            self.assertTrue(archive.is_file())
            status = self.cli("status", "--run", RUN, "--workspace", self.server)
            self.assertEqual(json.loads(status.stdout)["status"], "complete")
            self.cli("import", archive, "--workspace", local)
            result = local / "runs" / RUN / "result"
            self.assert_machine_results(result)
            self.assertTrue((result / "profiling/summary.csv").is_file())
            self.assertTrue(next((result / "profiling").glob("session-*.jsonl")).is_file())
            # The derived reader view may be regenerated without changing the imported evidence.
            manifest_path = result.parent / "archive-manifest.json"
            original_manifest = manifest_path.read_bytes()
            original_receipt = (result.parent / "receipt.json").read_bytes()
            original_archive = sha(archive.read_bytes())
            self.cli("report", "--run", RUN, "--workspace", local)
            self.assert_report_files(result.parent / "report", read(result / "tables/summary.json"))
            self.assertEqual(manifest_path.read_bytes(), original_manifest)
            self.assertEqual((result.parent / "receipt.json").read_bytes(), original_receipt)
            self.assertEqual(sha(archive.read_bytes()), original_archive)
            self.assertEqual(
                {p.relative_to(result).as_posix(): sha(p.read_bytes()) for p in result.rglob("*") if p.is_file()},
                {r["path"]: r["sha256"] for r in json.loads(original_manifest)["files"]},
            )
            # Both variant commands run on the imported corpus with no generator credentials.
            common = ("--parent", RUN, "--workspace", local, "--foreground")
            bins = self.temp / "bins.json"
            bins.write_text('{"analysis":{"bins":6}}')
            self.cli("reaggregate", "--run", "six-bins", "--config", bins, *common)
            derived = local / "runs/six-bins/result"
            self.assertEqual(read(derived / "conditions.json")["parent_run_id"], RUN)
            self.assertEqual(sha((derived / "measurements.json").read_bytes()),
                             sha((result / "measurements.json").read_bytes()))
            self.assertTrue(all(r["bins"] == 6 for r in read(derived / "tables/summary.json")))
            self.cli("remeasure", "--run", "reuse-all", *common)
            remeasured = local / "runs/reuse-all/result"
            self.assertEqual(read(remeasured / "measurements.json"), read(result / "measurements.json"))
            self.assertEqual(read(remeasured / "generation/snapshot.json"), read(result / "generation/snapshot.json"))
            parent_zip = local / "exports/reuse-all.zip"
            cuts = self.cli("segment", "--parent", parent_zip, "--segmentation-id", "long-fixture",
                            "--workspace", local, "--synthetic")
            receipt = json.loads(cuts.stdout)
            self.assertGreater(receipt["segments"], 0)
            self.assertEqual(receipt["boundary"], "verified_segments_ready")
            delivery = local / "exports/segments/long-fixture"
            audit = self.cli("verify-segments", "--parent", parent_zip, "--release", delivery)
            self.assertEqual(json.loads(audit.stdout), receipt)
            with zipfile.ZipFile(delivery / "segments.zip") as bundle:
                passport = json.loads(bundle.read("passport.json"))
                self.assertEqual(passport["parameters"]["segmenter"]["profile"], "test-punctuation-boundaries-v1")
                self.assertEqual(passport["parent"]["run_id"], "reuse-all")
            comparison = self.temp / "compared"
            self.cli("compare", "--left", RUN, "--right", "reuse-all", "--workspace", local, "--output", comparison)
            self.assertTrue((comparison / "summary.csv").is_file())
            self.cli("start", "--run", "without-profile", "--dataset", package, "--workspace", self.server,
                     "--config", self.config, "--synthetic", "--foreground", profile=False)
            quiet = self.server / "runs/without-profile/result"
            self.assertEqual(read(quiet / "measurements.json"), read(result / "measurements.json"))
            self.assertEqual(read(quiet / "tables/summary.json"), read(result / "tables/summary.json"))
            self.start(package)
            self.assertEqual(sha(archive.read_bytes()), original_archive)
            self.cli("import", archive, "--workspace", local)

            changed = self.temp / "changed package"
            dataset(changed, changed=True)
            self.start(changed, success=False)
            self.config.write_text(json.dumps({"measurement": {**SETTINGS["measurement"], "tts_stride": 13}}),
                                   encoding="utf-8")
            self.start(package, success=False)
            self.assertEqual(sha(archive.read_bytes()), original_archive)

            # Keep a valid ZIP container and size; change only one report byte.
            damaged = self.temp / "changed.zip"
            with zipfile.ZipFile(archive) as original, zipfile.ZipFile(damaged, "w", zipfile.ZIP_DEFLATED) as bad:
                for info in original.infolist():
                    data = original.read(info.filename)
                    if info.filename == "report.html":
                        data = b"X" + data[1:]
                    bad.writestr(info.filename, data)
            fresh = self.temp / "fresh workspace"
            self.cli("import", damaged, "--workspace", fresh, success=False)
            self.assertFalse((fresh / "runs" / RUN).exists())


if __name__ == "__main__":
    unittest.main()
