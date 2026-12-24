#!/usr/bin/env bash
# The default audit reads archived results and does not need a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    ''|--full) ;;
    -h|--help) echo '用法  ./scripts/verify.sh [--full]    --full 还运行包括图像闭环在内的两套回归测试。'; exit 0 ;;
    *) echo "未知参数 $1" >&2; exit 2 ;;
esac
source scripts/runtime.sh
py=.venv/bin/python
"$py" -m pip check
"$py" -m vision_grasp.evaluation.verify
"$py" -m vision_grasp.evaluation.verify_v2 \
    --live vision_grasp/results/v2/live --replay vision_grasp/results/v2/replay
if [[ "${1:-}" == --full ]]; then
    export FULL_GRASP_TESTS=1
    "$py" -m unittest discover -s vision_grasp/tests -v
    "$py" -m unittest discover -s staged_vision/tests -v
fi
