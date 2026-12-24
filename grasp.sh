#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source scripts/runtime.sh
exec .venv/bin/python -m vision_grasp.main "$@"
