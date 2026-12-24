#!/usr/bin/env bash
# Export tracked project and pinned model files, excluding local installations and runs.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ ! -f space-robot/satellite_dual_arm.xml || "$(git submodule status space-robot)" != ' '* ]]; then
    echo '请先运行 git submodule update --init --recursive 恢复仓库指定的仿真场景。' >&2
    exit 1
fi
archive="$PWD/space_robot_grasp_v2.tar.gz"
git ls-files --recurse-submodules -z | tar --null --verbatim-files-from --no-recursion \
  --transform='flags=r;s|^|space_robot_check/|' -czf "$archive" -T -
sha256sum "$archive"
