#!/usr/bin/env bash
# One-time installation in the persistent Linux JupyterHub checkout.
set -euo pipefail
cd -- "$(dirname -- "$0")"
runtime="$PWD/.runtime"
export HF_HOME="$runtime/huggingface" HF_HUB_CACHE="$runtime/huggingface/hub"
export XDG_CACHE_HOME="$runtime/cache" PIP_CACHE_DIR="$runtime/cache/pip"
export TORCH_HOME="$runtime/torch" NLTK_DATA="$runtime/lexicons"
export MPLCONFIGDIR="$runtime/matplotlib" TMPDIR="$runtime/tmp"
export HF_HUB_DISABLE_TELEMETRY=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export USE_TF=0 USE_FLAX=0
mkdir -p "$TMPDIR"
server_python="${SCIDAT_PYTHON:-python3.12}"
"$server_python" -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m transforms.dictionaries --download
.venv/bin/python -m measurement.prefetch
.venv/bin/python -m transforms.provision --download
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -m transforms.provision --smoke-test --device cuda
.venv/bin/python - <<'PY'
from measurement.encoders import encoder, encode
from measurement.engine import configuration
from transforms.dictionaries import checked, lookup

for lang, word in (("ru", "вода"), ("en", "water")):
    candidates = lookup(lang, checked(lang))(word)
    print(f"Dictionary {lang}: {len(candidates)} candidates for {word!r}")

cfg = configuration({"measurement": {"device": "cuda", "offline_models": True}})
for role in ("token", "text"):
    with encoder(role, cfg, False) as model:
        _, _, coverage = encode(model, "Контроль измерений. Reference measurement.", pool=role == "text")
        if coverage["tokens_covered"] == 0 or coverage["tokens_covered"] != coverage["n_tokens"]:
            raise RuntimeError(f"Incomplete {role} encoder coverage")
        print(f"Offline {role} encoder ready on {model.device}, coverage {coverage['n_tokens']}")
PY
.venv/bin/python - <<'PY'
from importlib.metadata import distribution
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pipeline.io import write_bytes

# Only SciDat's active runtime dependency closure. Capture site packages at their effective versions.
files = [Path("requirements.txt")]
pending = []
while files:
    source = files.pop()
    for line in source.read_text().splitlines():
        line = line.partition("#")[0].strip()
        if line.startswith("-r "):
            files.append(source.parent / line[3:].strip())
        elif line and not line.startswith("-"):
            pending.append(Requirement(line))
versions = {}
evaluated = set()
while pending:
    req = pending.pop()
    name = canonicalize_name(req.name)
    installed = distribution(name)
    if req.specifier and not req.specifier.contains(installed.version, prereleases=True):
        raise RuntimeError(f"Dependency mismatch: {req} but found {installed.version}")
    versions[name] = installed.version
    for extra in {""} | req.extras:
        if (name, extra) in evaluated:
            continue
        evaluated.add((name, extra))
        for declaration in installed.requires or []:
            child = Requirement(declaration)
            if child.marker is None or child.marker.evaluate({"extra": extra}):
                pending.append(child)
pins = "".join(f"{name}=={v}\n" for name, v in sorted(versions.items()))
write_bytes(Path(".runtime/server-requirements.lock"), pins.encode())
print(f"Recorded {len(versions)} validated runtime package versions in .runtime/server-requirements.lock")
PY
