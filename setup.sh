#!/usr/bin/env bash
# Idempotent, project-local install. No sudo or global Python packages.
set -euo pipefail
cd "$(dirname "$0")"
requirements=(-r requirements.txt)
for arg in "$@"; do
    case "$arg" in
        --with-docs) requirements+=(-r vision_grasp/tools/requirements-book.txt) ;;
        --help|-h)
            echo '用法  [PYTHON=python3.12] [JOBS=4] ./setup.sh [--with-docs]'
            echo '安装运行依赖并构建 C++ 接口。--with-docs 另装离线手册生成工具。'
            exit 0 ;;
        *) echo "未知参数 $arg，可用 ./setup.sh --help 查看用法。" >&2; exit 2 ;;
    esac
done
for tool in cmake g++ make; do
    command -v "$tool" >/dev/null || { echo "缺少 $tool，请先安装 build-essential 和 cmake。" >&2; exit 1; }
done

scene=space-robot/satellite_dual_arm.xml
if [[ -e .git ]]; then
    command -v git >/dev/null || { echo '请先安装 git。' >&2; exit 1; }
    if [[ ! -e space-robot/.git ]]; then
        git submodule update --init --recursive -- space-robot
    fi
    expected=$(git ls-files --stage -- space-robot | awk '$1 == "160000" {print $2}')
    if [[ "$(git -C space-robot rev-parse HEAD)" != "$expected" ]]; then
        echo "场景版本与仓库不符，请保存子模块内的改动后运行 git submodule update --init --recursive。" >&2
        exit 1
    fi
fi
[[ -f "$scene" ]] || { echo "缺少 $scene。请用 git clone --recurse-submodules 获取工程或解压完整工程包。" >&2; exit 1; }

py=.venv/bin/python
python_bin=${PYTHON:-python3}
if [[ -x "$py" ]]; then
    python_bin="$py"
fi
"$python_bin" -c 'import sys
if not (3, 11) <= sys.version_info[:2] <= (3, 12):
    sys.exit("需要 Python 3.11 或 3.12。如已有旧版 .venv，请移走后运行 PYTHON=python3.12 ./setup.sh。")
print("Python", sys.version.split()[0])'
if [[ ! -x "$py" ]]; then
    "$python_bin" -m venv .venv || { echo '请安装与该 Python 版本匹配的 venv 模块。' >&2; exit 1; }
fi
"$py" -c 'import sys
if sys.prefix == sys.base_prefix:
    sys.exit("未检测到有效的 .venv 虚拟环境。")'
"$py" -m pip install --disable-pip-version-check "${requirements[@]}"
"$py" -m pip check
bash scripts/native.sh
mkdir -p build
echo '正在编译 C++ 动力学接口，详细记录见 build/build.log。'
if ! bash check/build.sh >build/build.log 2>&1; then
    tail -n 50 build/build.log >&2
    exit 1
fi
OPENBLAS_NUM_THREADS=1 "$py" -B - <<'PY'
import ctypes
import cv2, imageio_ffmpeg, mujoco, numpy, zmq
from vision_grasp.evaluation.render import font
from vision_grasp.sim.camera import load_model
ctypes.CDLL("./build/libmnplt_check.so")
font(18)
model = load_model()
print(f"MuJoCo {mujoco.__version__}, NumPy {numpy.__version__}, OpenCV {cv2.__version__}")
print(f"场景加载成功，速度自由度 {model.nv}，执行器 {model.nu}。")
PY
echo '安装完成。运行 ./staged_vision/run.sh 测试图像抓取，或运行 ./grasp_v2.sh 测试模拟位姿输入。'
