#!/usr/bin/env bash
# Keep the original command as a compatibility entry point.
set -euo pipefail
exec bash "$(dirname "$0")/package_v2.sh" "$@"
