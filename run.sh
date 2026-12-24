#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
source scripts/runtime.sh
log=approach
for option in "$@"; do
    if [[ "$option" == --direct ]]; then log=direct; fi
done
.venv/bin/python check/demo.py "$@" | tee "logs/$log.log"
