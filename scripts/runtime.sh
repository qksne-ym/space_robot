# Shared by launchers after they change into the repository root.
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ ! -x .venv/bin/python || ! -f space-robot/satellite_dual_arm.xml ]]; then
    echo '缺少虚拟环境或仿真子模块，请先在项目根目录运行 ./setup.sh。' >&2
    exit 1
fi
if [[ ! -f build/libmnplt_check.so ]]; then
    bash check/build.sh
fi
