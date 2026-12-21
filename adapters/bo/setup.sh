#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
venv="$HOME/.local/share/bo-public/venv"
python3 -c 'import sys; assert sys.version_info >= (3,11), "Python 3.11+ required"'
python3 -m venv "$venv"
"$venv/bin/python" -m pip install -r requirements.txt
"$venv/bin/python" check.py --offline
