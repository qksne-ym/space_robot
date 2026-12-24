#!/bin/bash
# Run both ends locally. The example estimator exits after the image stream stops.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-vision_grasp/results/latest_live_v2}"
source scripts/runtime.sh
mkdir -p "$out"
.venv/bin/python -m vision_grasp.perception.image_stream --idle-s 6 --record "$out/sent.jsonl" --snapshot "$out/frame.npz" >"$out/vision.log" 2>&1 &
vision_pid=$!
code=0
./grasp_v2.sh --mode zmq --publish tcp://127.0.0.1:5560 --extended --out "$out" || code=$?
wait "$vision_pid"
tail -4 "$out/vision.log"
exit "$code"
