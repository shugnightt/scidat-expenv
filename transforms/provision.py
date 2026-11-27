"""Install and fingerprint the two isolated DeepPavlov inference runtimes on Linux."""
import argparse
from contextlib import contextmanager
import ctypes.util
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
DEFAULT_RUNTIME = HERE.parent / ".runtime" / "sbd"
DREAM = "645a38443fc4175f6336957dd99da76a93397ed0"
RUBERT = "645946ce91842a52eaacb2705c77e59194145ffa"
DREAM_URL = f"https://raw.githubusercontent.com/DeepPavlov/dream/{DREAM}/annotators/"
HF_URL = f"https://huggingface.co/DeepPavlov/rubert-base-cased-conversational/resolve/{RUBERT}/"
FILES = "https://files.deeppavlov.ai/"
# Relative target, release URL, exact byte count, upstream identity.
# git: SHA1(blob header + bytes), sha256: HF LFS digest, etag: HTTP release validator.
RESOURCES = [
    ("en/config.json", DREAM_URL + "SentSeg/config.json", 466, "git:a73354b7f9712c53536e1d154c2b1e25a82a87cb"),
    ("en/helper.py", DREAM_URL + "SentSeg/helper.py", 2223, "git:01fe16f6b63b73490709c31d2264a69af074130f"),
    ("en/sentsegmodel.py", DREAM_URL + "SentSeg/sentsegmodel.py", 20804, "git:305d5d490997186beb7e0a3e5800a16e6e736d80"),
    ("en/dict.pkl", DREAM_URL + "SentSeg/dict.pkl", 1023616, "git:e0d864e84f177bebc78435dab61b7583c68aef04"),
    ("en/model.index", DREAM_URL + "SentSeg/model.index", 4008, "git:3dbbfd5127d12df5e65ffae09939d2f2506c5e67"),
    ("en/model.meta", FILES + "alexaprize_data/sentseg/model.meta", 16499663, "etag:5fbcf873-fbc3cf"),
    ("en/model.data-00000-of-00001", FILES + "alexaprize_data/sentseg/model.data-00000-of-00001", 436524920, "etag:5fbcf88d-1a04d778"),
    ("downloads/elmo2.tar.gz", FILES + "alexaprize_data/sentseg/elmo2.tar.gz", 347142230, "etag:5db03b70-14b0f856"),
    ("ru/sentseg_ru_bert_torch.json", DREAM_URL + "sentseg_ru/sentseg_ru_bert_torch.json", 3441, "git:750730757c2d496a732edf6725558ff5fc2c3b40"),
    ("downloads/sentseg_ru.tar.gz", FILES + "deeppavlov_data/sentseg_ru_bert_torch_v0.tar.gz", 1545117371, "etag:62343564-5c189ebb"),
    ("ru/rubert/config.json", HF_URL + "config.json", 642, "git:059b127faf4cce975eee0321b69253a56697cb79"),
    ("ru/rubert/special_tokens_map.json", HF_URL + "special_tokens_map.json", 112, "git:e7b0375001f109a6b8873d756ad4f7bbb15fbaa5"),
    ("ru/rubert/tokenizer_config.json", HF_URL + "tokenizer_config.json", 24, "git:57f1746bbcd1842e6a2a4d8c948d309e8d09ecde"),
    ("ru/rubert/vocab.txt", HF_URL + "vocab.txt", 1404983, "git:a95740b522bdec894c9038f8dfb4e405c9e7910d"),
    ("ru/rubert/pytorch_model.bin", HF_URL + "pytorch_model.bin", 714355318, "sha256:a299b6726dbe7d7e082124e1260d1c7c94e8a2a3552712f66c141b25d4ba2fac"),
]
RU_MODEL_MD5 = {"tag.dict": "74727baa62ea7945ab5d2c8c56b6fe17",
                "model.pth.tar": "54fdacdd9d4fde3b01d6faa563efd2e9"}


def fingerprint(path, algorithm="sha256", prefix=b""):
    value = hashlib.new(algorithm, prefix)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b""):
            value.update(chunk)
    return value.hexdigest()


def save_json(path, data):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def download(target, url, size, pin, previous):
    kind, expected = pin.split(":", 1)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and previous and target.stat().st_size == size and fingerprint(target) == previous:
        return previous
    partial = target.with_name(target.name + ".part")
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == size:
            break
        headers = {"Accept-Encoding": "identity", "User-Agent": "scidat-expenv-model-provision/1"}
        if 0 < offset < size:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urlopen(Request(url, headers=headers), timeout=120) as response:
                if kind == "etag" and response.headers.get("ETag", "").strip('"') != expected:
                    raise ValueError(f"Changed upstream ETag: {url}")
                append = response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError(f"Unexpected partial response: {url}")
                with partial.open("ab" if append else "wb") as out:
                    shutil.copyfileobj(response, out, 2 ** 20)
        except (URLError, TimeoutError, ConnectionError) as exc:
            if attempt == 3:
                raise RuntimeError(f"Download interrupted; rerun to resume {target.name}") from exc
            continue
    if not partial.exists() or partial.stat().st_size != size:
        raise ValueError(f"Incomplete download of {target.name}; rerun to resume")
    sha = fingerprint(partial)
    if ((previous and sha != previous) or (kind == "sha256" and sha != expected)
            or (kind == "git" and fingerprint(partial, "sha1", f"blob {size}\0".encode()) != expected)):
        raise ValueError(f"Checksum mismatch: {target.name}")
    partial.replace(target)
    return sha


def extract(archive, target, prefix=None):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        root = Path(tmp)
        folder = root / "unpacked"
        folder.mkdir()
        with tarfile.open(archive, "r|gz") as tar:
            for item in tar:
                path = PurePosixPath(item.name)
                if path.is_absolute() or ".." in path.parts or "\\" in item.name:
                    raise ValueError(f"Unsafe path in {archive.name}")
                dest = folder.joinpath(*path.parts)
                if item.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif item.isfile():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(item) as src, dest.open("xb") as out:
                        shutil.copyfileobj(src, out, 2 ** 20)
                else:
                    raise ValueError(f"Unsupported archive entry: {item.name}")
        publish = folder / prefix if prefix else folder
        if prefix:
            for name, digest in RU_MODEL_MD5.items():
                if fingerprint(publish / name, "md5") != digest:
                    raise ValueError(f"Published RU checkpoint MD5 differs: {name}")
        elif not (publish / "tfhub_module.pb").is_file():
            raise ValueError("ELMo TF-Hub archive has no module descriptor")
        publish.rename(target)


def location(root, name):
    return root / name if name.startswith("downloads/") else root / "assets" / name


def installed_assets(root):
    return {p.relative_to(root).as_posix(): fingerprint(p) for p in sorted((root / "assets").rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def output(cmd):
    return subprocess.check_output([str(x) for x in cmd], text=True).strip()


def versions(prefix):
    python = prefix / "bin/python"
    packages = json.loads(output([python, "-m", "pip", "list", "--format=json", "--disable-pip-version-check"]))
    return {"python": output([python, "-c", "import platform; print(platform.python_version())"]),
            "packages": sorted(p["name"] + "==" + p["version"] for p in packages),
            "conda_packages": sorted(p.stem for p in (prefix / "conda-meta").glob("*.json"))}


def verify_install(runtime):
    root = Path(runtime).resolve()
    lock = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (lock.get("schema_version") != 1 or lock["dream_commit"] != DREAM or lock["rubert_revision"] != RUBERT
            or lock["worker_sha256"] != fingerprint(HERE / "worker.py")
            or lock["provision_sha256"] != fingerprint(Path(__file__))
            or lock["assets"] != installed_assets(root)):
        raise ValueError("SentSeg installation differs from its recorded models or worker configuration")
    devices = {}
    for lang in ("ru", "en"):
        if versions(root / lang) != lock["environments"][lang]:
            raise ValueError(f"SentSeg installed environment differs: {lang}")
        devices[lang] = backend_info(root / lang, lang)
    if devices["en"]["device"] != lock["en_device"]:
        raise ValueError(f"TensorFlow cannot use the configured EN device: {devices['en']}")
    require_russian_gpu(devices["ru"])
    return {**lock, "devices": devices}


def ensure_env(root, lang, manager, py37, gpu, pinned):
    prefix = root / lang
    python = prefix / "bin/python"
    if not python.exists():
        if manager:
            if pinned and pinned["conda_packages"]:
                conda_specs = ["=".join(item.rsplit("-", 2)) for item in pinned["conda_packages"]]
            else:
                conda_specs = ["python=3.7.17", "pip"]
                if lang == "en" and gpu:
                    conda_specs.extend(["cudatoolkit=10.0.130", "cudnn=7.6.5.32"])
            subprocess.run([manager, "create", "-y", "-p", str(prefix), "-c", "conda-forge", *conda_specs], check=True)
        elif py37:
            subprocess.run([py37, "-m", "venv", str(prefix)], check=True)
        else:
            raise RuntimeError("Install micromamba/conda or provide --python37 /path/to/python3.7")
    if output([python, "-c", "import sys; print('%s.%s'%sys.version_info[:2])"]) != "3.7":
        raise ValueError("Dream runtimes require CPython 3.7")
    pip = [str(python), "-m", "pip", "--disable-pip-version-check"]
    subprocess.run(pip + ["install", "pip==23.3.2", "setuptools==59.8.0", "wheel==0.38.4"], check=True)
    if lang == "ru":
        requirements = ["deeppavlov==0.17.2", "transformers==4.6.0", "torch==1.13.1",
                        "pytorch-crf==0.7.2", "cryptography==3.4.8", "protobuf==3.20.3",
                        "python-dateutil==2.8.2"]
    else:
        framework = "tensorflow-gpu" if gpu else "tensorflow"
        other_framework = "tensorflow" if gpu else "tensorflow-gpu"
        existing = subprocess.run(pip + ["show", other_framework], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if existing.returncode == 0:
            # These distributions own the same import tree. Handle a changed
            # device selection after an interrupted installation in this prefix.
            subprocess.run(pip + ["uninstall", "-y", other_framework, framework], check=True)
        requirements = [framework + "==1.14.0", "tensorflow-hub==0.4.0", "nltk==3.2.5", "numpy==1.15.4",
                        "protobuf==3.20.3", "h5py==2.10.0", "gast==0.2.2", "grpcio==1.48.2", "Werkzeug==1.0.1"]
    if pinned:
        requirements = pinned["packages"]
    subprocess.run(pip + ["install", *requirements], check=True)
    subprocess.run(pip + ["check"], check=True)
    result = versions(prefix)
    if pinned and result != pinned:
        raise ValueError(f"Package, Python or conda build drift: {lang}")
    return result


def worker_env(prefix):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    env["LD_LIBRARY_PATH"] = str(prefix / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    return env


def backend_info(prefix, lang):
    if lang == "ru":
        code = ("import json, torch; gpu=torch.cuda.is_available(); "
                "print(json.dumps(dict(framework=torch.__version__, device='gpu' if gpu else 'cpu', "
                "name=torch.cuda.get_device_name(0) if gpu else None, cuda=torch.version.cuda)))")
    else:
        code = ("import json, tensorflow as tf; from tensorflow.python.client import device_lib; "
                "gpus=[d for d in device_lib.list_local_devices() if d.device_type=='GPU']; "
                "print(json.dumps(dict(framework=tf.__version__, device='gpu' if gpus else 'cpu', "
                "name=gpus[0].physical_device_desc if gpus else None)))")
    info = subprocess.check_output([str(prefix / "bin/python"), "-c", code], text=True, env=worker_env(prefix))
    return json.loads(info)


def require_russian_gpu(info):
    # The main server interpreter can see CUDA that is incompatible with the
    # old tagger environment. Detect the mismatch before paying for generation.
    code = ("import importlib.util; import sys; "
            "sys.exit(0 if importlib.util.find_spec('torch') and __import__('torch').cuda.is_available() else 1)")
    if info["device"] == "cpu" and subprocess.run([sys.executable, "-c", code]).returncode == 0:
        raise RuntimeError("Main PyTorch sees CUDA but the Russian SentSeg PyTorch cannot use it")


def smoke(root, lang, gpu):
    prefix = root / lang
    env = worker_env(prefix)
    info = backend_info(prefix, lang)
    if lang == "en" and gpu != (info["device"] == "gpu"):
        raise RuntimeError(f"Requested TensorFlow device differs from observed device: {info}")
    if lang == "ru":
        require_russian_gpu(info)
    cmd = [str(prefix / "bin/python")]
    words = ["Первый", "пример", "следующий", "пример"] if lang == "ru" else ["first", "sample", "next", "sample"]
    request = json.dumps({"tokens": words}) + "\n"
    reply = subprocess.run(cmd + [str(HERE / "worker.py"), lang, str(root / "assets" / lang)],
                           input=request, stdout=subprocess.PIPE, text=True, env=env, check=True)
    if len(json.loads(reply.stdout)["tags"]) != len(words):
        raise RuntimeError(f"SentSeg smoke test lost tokens: {lang}")
    return info


@contextmanager
def exclusive(root):
    import fcntl
    with (root / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def provision(args):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("Use the Linux x86_64 server for this provisioner")
    root = args.runtime.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root):
        previous = json.loads(args.lock.read_text(encoding="utf-8")) if args.lock else {}
        final = root / "manifest.json"
        if final.exists():
            verified = verify_install(root)
            if previous and any(verified.get(k) != v for k, v in previous.items() if k != "devices"):
                raise ValueError("Specified lock and verified installation disagree")
            if args.en_device != "auto" and args.en_device != verified["en_device"]:
                raise ValueError(f"Existing installation uses EN {verified['en_device']}")
            return
        manager = None if args.python37 else (shutil.which("micromamba") or shutil.which("conda"))
        py37 = args.python37 or shutil.which("python3.7")
        cuda10 = ctypes.util.find_library("cudnn") == "libcudnn.so.7" and ctypes.util.find_library("cudart") == "libcudart.so.10.0"
        gpu = args.en_device == "gpu" or (args.en_device == "auto" and bool(shutil.which("nvidia-smi")) and bool(manager or cuda10))
        if previous:
            gpu = previous["en_device"] == "gpu"
        manifest = {"schema_version": 1, "dream_commit": DREAM, "rubert_revision": RUBERT,
                    "worker_sha256": fingerprint(HERE / "worker.py"), "provision_sha256": fingerprint(Path(__file__)),
                    "en_device": "gpu" if gpu else "cpu", "environments": {}, "devices": {}}
        partial = root / "downloads.lock.json"
        saved = json.loads(partial.read_text()) if partial.exists() else {}
        for name, url, size, pin in RESOURCES:
            expected = previous.get("resources", {}).get(name, saved.get(name, {})).get("sha256")
            sha = download(location(root, name), url, size, pin, expected)
            saved[name] = {"url": url, "bytes": size, "publisher_identity": pin, "sha256": sha}
            save_json(partial, saved)
        manifest["resources"] = saved
        extract(root / "downloads/elmo2.tar.gz", root / "assets/en/elmo2")
        extract(root / "downloads/sentseg_ru.tar.gz", root / "assets/ru/sentseg_ru_bert_torch_v0", "sentseg_ru_bert_torch_v0")
        for lang in ("ru", "en"):
            pinned = previous.get("environments", {}).get(lang)
            manifest["environments"][lang] = ensure_env(root, lang, manager, py37, gpu, pinned)
            manifest["devices"][lang] = smoke(root, lang, gpu)
        manifest["assets"] = installed_assets(root)
        if previous and {k: v for k, v in previous.items() if k != "devices"} != {k: v for k, v in manifest.items() if k != "devices"}:
            raise ValueError("New installation differs from supplied reference manifest")
        save_json(final, manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    cli.add_argument("--python37", help="Existing Linux Python 3.7 with venv (takes precedence over conda)")
    cli.add_argument("--en-device", choices=("auto", "gpu", "cpu"), default="auto")
    cli.add_argument("--lock", type=Path, help="Verified manifest.json from a previous server installation")
    provision(cli.parse_args())
