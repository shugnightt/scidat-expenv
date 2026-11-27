#!/usr/bin/env bash
# One-time bootstrap in the Linux JupyterHub checkout.
set -euo pipefail
cd -- "$(dirname -- "$0")"
server_python="${SCIDAT_PYTHON:-python3.12}"
"$server_python" -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m transforms.dictionaries --download
.venv/bin/python -m measurement.prefetch
.venv/bin/python transforms/provision.py "$@"
