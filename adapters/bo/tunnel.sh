#!/usr/bin/env bash
set -euo pipefail
set +x
umask 077
cd -- "$(dirname -- "$0")"
[[ "$PWD" =~ ^/[a-zA-Z0-9_./-]+$ ]] || { echo 'Use a simple Linux path without spaces.' >&2; exit 1; }
command -v tunnel-client >/dev/null || { echo 'Install the official tunnel-client first.' >&2; exit 1; }
profile="${BO_TUNNEL_PROFILE:-bo-public}"
[[ "$profile" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid profile name.' >&2; exit 2; }
case "${1:-}" in
  init)
    read -r -p 'Your tunnel ID: ' id
    [[ "$id" =~ ^tunnel_[a-zA-Z0-9_-]+$ ]] || exit 1
    args=(init --sample sample_mcp_stdio_local --profile "$profile" --tunnel-id "$id" --mcp-command "/bin/bash $PWD/run.sh")
    ;;
  doctor|run) args=("$1" --profile "$profile") ;;
  *) echo 'Usage: bash tunnel.sh init|doctor|run' >&2; exit 2 ;;
esac
read -rs -p 'Tunnel runtime key: ' CONTROL_PLANE_API_KEY
echo >&2
[[ -n "$CONTROL_PLANE_API_KEY" ]] || exit 1
export CONTROL_PLANE_API_KEY
exec tunnel-client "${args[@]}"
