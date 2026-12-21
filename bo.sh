#!/usr/bin/env bash
# Public entry point. Keep stdout clean for MCP stdio.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/adapters/bo"
usage() {
    cat <<'HELP'
Usage: bash bo.sh COMMAND
  setup       Install dependencies and run the offline MCP test
  configure   Save a local model alias, port and key file path
  test        Run the offline test without contacting your model
  check       Send one synthetic prompt to the configured runtime
  run         Start the MCP server on stdin/stdout
  tunnel init|doctor|run    Manage the optional private tunnel
HELP
}
case "${1:-help}" in
    help|-h|--help) usage; exit 0 ;;
    setup) exec bash setup.sh ;;
esac
python="$HOME/.local/share/bo-public/venv/bin/python"
[[ -x "$python" ]] || { echo 'Run bash bo.sh setup first.' >&2; exit 1; }
case "$1" in
    configure) exec "$python" -I configure.py ;;
    test) exec "$python" -I check.py --offline ;;
    check) exec "$python" -I check.py ;;
    run) exec bash run.sh ;;
    tunnel) exec bash tunnel.sh "${2:-}" ;;
    *) usage >&2; exit 2 ;;
esac
