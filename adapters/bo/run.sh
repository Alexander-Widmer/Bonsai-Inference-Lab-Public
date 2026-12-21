#!/usr/bin/env bash
set -euo pipefail
umask 077
unset CONTROL_PLANE_API_KEY
cd -- "$(dirname -- "$0")"
exec "$HOME/.local/share/bo-public/venv/bin/python" -I server.py
