"""Stage original public test releases for the research adapters."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pipeline.io import filehash, hexdigest, lock, save

from .sampling import catalog, native_records


HF_FILES = {
    "llmtrace-en": "test.jsonl",
    "llmtrace-ru": "test.jsonl",
    "mage": "test.csv",
    "autex23-eng": "data/test/subtask_1/en/test.tsv",
    "autex23-esp": "data/test/subtask_1/es/test.tsv",
    "iberautex": "data/subtask_1/test.tsv",
}
GPT2_URL = "https://openaipublic.blob.core.windows.net/gpt-2/output-dataset/v1"
GPT2_FILES = ("webtext", "small-117M", "medium-345M", "large-762M", "xl-1542M")
GITHUB_FILES = {
    "tweepfake": {"test.csv": "data/splits/test.csv"},
    "outfox": {
        "chatgpt/test/test_humans.pkl": "data/common/test/test_humans.pkl",
        "chatgpt/test/test_lms.pkl": "data/chatgpt/test/test_lms.pkl",
        "text_davinci_003/test/test_lms.pkl": "data/text_davinci_003/test/test_lms.pkl",
        "flan_t5_xxl/test/test_lms.pkl": "data/flan_t5_xxl/test/test_lms.pkl",
    },
}
# File IDs in the official publishers' release folders documented in DATA_A/B.md.
DRIVE_FILES = {
    "hc3": {"en_test.csv": "1R3i7i_LAKm9DYNjAmyncPdekgMtur02C"},
    "mgt1-mono": {"test_set_en_with_label.jsonl": "1zd6Q0kGIk5CcDMIKKGktnSSZ7Zh0iiPt"},
    "mgt1-multi": {"test_set_multilingual_with_label.jsonl": "1pV5L3OEmGsQqWHQ_XPvvkoZeCV10L3Jt"},
    "semeval24-mono": {"subtaskA_monolingual.jsonl": "1-TN7sfSK1BuYHXlqxHHfwjEIE0JfarPk"},
    "semeval24-multi": {"subtaskA_multilingual.jsonl": "1ed-n8CeqlFPk73jFLbn2JX7RAa2CiKpw",
                        "additional_information/subtaskA_multilingual.jsonl":"1TNYs7w-oIYCNn3jmMYfhJt0-zYQoCz80"},
}
EXPECTED_TEST = {"gpt2": 25000, "outfox": 2000, "autex23-eng": 21832,
                 "autex23-esp": 20129, "mgt1-mono": 73941, "mgt1-multi": 151425}
UNRESOLVED = {
    "ghostbuster": "The survey's test document IDs have not been established.",
    "mgtbench": "Separate model splits do not establish the survey's combined test.",
    "m4": "The survey's English test composition has not been established.",
    "ruatd": "The official public and private test texts require authenticated H/M labels by ID.",
    "dagpap22": "The official competition test requires authenticated real/fake labels by ID.",
    "pan24": "Restricted main test. Supply gold sides and a verifiable occurrence-to-source map to evaluate the smaller independent subset (272 distinct human sources reported).",
}
PREFERRED_ORDER = ("llmtrace-en", "llmtrace-ru", "gpt2", "mage", "outfox", "tweepfake",
                   "autex23-eng", "autex23-esp", "iberautex", "hc3", "semeval24-mono",
                   "semeval24-multi", "mgt1-mono", "mgt1-multi", *UNRESOLVED)


def _http_download(url, path):
    request = Request(url, headers={"User-Agent": "SciDat research reproduction", "Accept-Encoding": "identity"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=60) as response, path.open("wb") as stream:
                if response.headers.get_content_type() in {"text/html", "application/xhtml+xml"}:
                    raise ValueError(f"Received an HTML page in place of {url}")
                shutil.copyfileobj(response, stream)
                length = response.headers.get("Content-Length")
                if length is not None and stream.tell() != int(length):
                    raise OSError(f"Incomplete transfer from {url}")
            return
        except HTTPError as exc:
            if exc.code not in {408, 429, 500, 502, 503, 504} or attempt == 2:
                raise OSError(f"HTTP {exc.code} for {url}: {exc.reason}") from exc
        except (URLError, OSError):
            if attempt == 2:
                raise
        sleep(2 ** attempt)


class Fetcher:
    def __init__(self, root):
        self.root = root
        self.cache = root / ".fetch-cache"
        self.cache.mkdir(exist_ok=True)
        self.download_locks = defaultdict(Lock)
        self.specs = catalog()

    def cached(self, url, download):
        path = self.cache / hexdigest(url.encode())
        with self.download_locks[url]:
            if not path.is_file():
                with TemporaryDirectory(dir=self.cache, prefix=".pending-") as temporary:
                    target = Path(temporary) / "download"
                    download(target)
                    if not target.is_file() or target.stat().st_size == 0:
                        raise OSError(f"Empty or absent download from {url}")
                    with target.open("rb") as stream:
                        if stream.read(70).startswith(b"version https://git-lfs.github.com/spec/"):
                            raise ValueError(f"Received a Git LFS pointer in place of {url}")
                    target.replace(path)
        return path

    def drive(self, file_id):
        if find_spec("gdown") is None:
            raise RuntimeError("Official Google Drive sources require optional gdown==6.1.0")
        url = f"https://drive.google.com/file/d/{file_id}/view"

        def download(target):
            result = subprocess.run([sys.executable, "-B", "-m", "gdown", "--quiet", "--no-cookies",
                                     "-O", str(target), file_id], capture_output=True, text=True, timeout=900)
            if result.returncode:
                raise OSError(f"Google Drive file {file_id}: {result.stderr.strip()}")

        return self.cached(url, download), url

    def web_files(self, slug, spec):
        revision = spec["revision"]
        if slug in HF_FILES:
            name = HF_FILES[slug]
            return revision, {name: f"{spec['source']}/resolve/{revision}/{name}"}
        if slug == "gpt2":
            names = [f"{model}.test.jsonl" for model in GPT2_FILES]
            return revision, {name: f"{GPT2_URL}/{name}" for name in names}
        repo = spec["source"].removeprefix("https://github.com/")
        result = subprocess.run(["git", "ls-remote", spec["source"], "HEAD"], capture_output=True,
                                check=True, text=True, timeout=45,
                                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        revision = result.stdout.split("\t", 1)[0].strip()
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError(f"Could not resolve a Git revision for {repo}")
        host = f"https://raw.githubusercontent.com/{repo}/{revision}"
        return revision, {local: f"{host}/{source}" for local, source in GITHUB_FILES[slug].items()}

    def download_files(self, slug, spec):
        if slug in DRIVE_FILES:
            return spec["revision"], {name: self.drive(file_id) for name, file_id in DRIVE_FILES[slug].items()}
        revision, urls = self.web_files(slug, spec)
        files = {name: (self.cached(url, lambda path: _http_download(url, path)), url)
                 for name, url in urls.items()}
        return revision, files

    def stage(self, slug):
        destination = self.root / slug
        if destination.exists():
            if (destination / "source.json").is_file():
                return {"status": "existing", "path": str(destination)}
            return {"status": "blocked", "reason": f"Existing directory needs source.json: {destination}"}
        if slug in UNRESOLVED:
            return {"status": "unresolved", "reason": UNRESOLVED[slug]}

        spec = self.specs[slug]
        revision, files = self.download_files(slug, spec)
        with TemporaryDirectory(dir=self.root, prefix=f".{slug}-") as temporary:
            staged = Path(temporary) / slug
            manifest = {"dataset": slug, "format": "native", "source_url": spec["source"], "revision": revision,
                        "scope": "Official test partition for this track only", "complete_corpus": False,
                        "split_evidence": f"Original test files from the publisher. {spec['protocol']}",
                        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                        "download_urls": {}, "expected_file_sha256": {}}
            if slug in EXPECTED_TEST:
                manifest["expected_split_counts"] = {"test": EXPECTED_TEST[slug]}
            for name, (cached, url) in files.items():
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(cached, target)
                except OSError:
                    shutil.copyfile(cached, target)
                manifest["download_urls"][name] = url
                manifest["expected_file_sha256"][name] = filehash(target)
                if slug == "semeval24-multi":
                    expected = {"subtaskA_multilingual.jsonl":"525d0d1e30b231356677ff7a4cf1a742189af7b35a5aebe01372cf153f3aad82",
                                "additional_information/subtaskA_multilingual.jsonl":"d5ec6de82ddb7e5235e5e3237674c603cc65f333d97e79c4ad71210eaee61fa3"}
                    if manifest["expected_file_sha256"][name] != expected[name]:
                        raise ValueError(f"SemEval multilingual release identity changed for {name}")
            with closing(native_records(slug, staged)) as records:
                first = next(records, None)
            if first is None or first["split"] != "test":
                raise ValueError(f"No recognized native test records for {slug}")
            save(staged / "source.json", manifest)
            if destination.exists():
                return {"status": "blocked", "reason": f"Destination appeared during staging: {destination}"}
            staged.rename(destination)
        return {"status": "staged", "path": str(destination), "revision": revision}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("reproduction-data"))
    parser.add_argument("--dataset", choices=PREFERRED_ORDER, action="append",
                        help="repeat to limit acquisition to specific corpus tracks")
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    args = parser.parse_args(argv)
    root = args.data_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    selected = tuple(dict.fromkeys(args.dataset or PREFERRED_ORDER))
    results = {}
    with lock(root / ".fetch.lock"), ThreadPoolExecutor(max_workers=args.workers) as pool:
        fetcher = Fetcher(root)
        futures = {pool.submit(fetcher.stage, slug): slug for slug in selected}
        for future in as_completed(futures):
            slug = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            results[slug] = result
            print(json.dumps({"dataset": slug, **result}, ensure_ascii=False), flush=True)
            save(root / "acquisition-status.json", {"requested": selected, "datasets": results})
    return 2 if any(row["status"] not in {"staged", "existing"} for row in results.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
