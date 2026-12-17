#!/bin/bash
# Run once, on a machine with internet access for pip (on a cluster: usually the login node).
# The jobs then only need the repository, the venv and, for most of them, a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "venv ready at $(pwd)/.venv"
