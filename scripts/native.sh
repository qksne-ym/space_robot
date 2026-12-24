#!/usr/bin/env bash
# Use distribution packages when installed. On Linux amd64, extract verified
# Jammy packages locally if the development headers or runtime assets are absent.
set -euo pipefail
cd "$(dirname "$0")/.."

install_local() {
    local name=$1 digest path file mirror tmp
    if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
        echo "缺少 $name。本地依赖包仅支持 Linux x86_64，请使用系统包管理器安装。" >&2
        exit 1
    fi
    for tool in curl dpkg-deb sha256sum; do
        command -v "$tool" >/dev/null || { echo "缺少 $tool，请先安装 curl、dpkg 和 coreutils。" >&2; exit 1; }
    done
    read -r digest path < <(awk -v name="$name" 'index($2, "/" name "_") {print $1, $2}' scripts/ubuntu-jammy.sha256)
    mkdir -p deps/packages
    file="deps/packages/${path##*/}"
    if ! printf '%s  %s\n' "$digest" "$file" | sha256sum --check --status 2>/dev/null; then
        tmp="$(mktemp deps/packages/download.XXXXXX)"
        echo "获取并校验 ${path##*/}"
        for mirror in "${UBUNTU_MIRROR:-https://archive.ubuntu.com/ubuntu}" https://repo.huaweicloud.com/ubuntu; do
            if curl --proto '=https' -fsSL --connect-timeout 10 --max-time 90 \
                "${mirror%/}/$path" -o "$tmp" &&
                printf '%s  %s\n' "$digest" "$tmp" | sha256sum --check --status; then
                mv "$tmp" "$file"
                break
            fi
        done
        if [[ -e "$tmp" ]]; then
            unlink "$tmp"
            echo "下载或 SHA-256 校验失败。请检查 UBUNTU_MIRROR 或手动安装 $name。" >&2
            exit 1
        fi
    fi
    dpkg-deb -x "$file" deps
}

if [[ ! -f /usr/include/eigen3/Eigen/Core && ! -f deps/usr/include/eigen3/Eigen/Core ]]; then
    install_local libeigen3-dev
fi
lib=lib/x86_64-linux-gnu
if [[ ! -f /usr/include/tinyxml2.h || ! -e /usr/$lib/libtinyxml2.so ]]; then
    [[ -e deps/usr/$lib/libtinyxml2.so.9 ]] || install_local libtinyxml2-9
    [[ -e deps/usr/$lib/libtinyxml2.so && -f deps/usr/include/tinyxml2.h ]] || install_local libtinyxml2-dev
fi

# Keep the lookup paths used by the archived controller and video renderer.
if ! .venv/bin/python -c 'import ctypes; ctypes.CDLL("libEGL.so.1")' 2>/dev/null; then
    [[ -e deps/usr/$lib/libEGL.so.1 ]] || install_local libegl1
    mkdir -p "vision_grasp/sim/gl/usr/$lib"
    ln -sfnT "$PWD/deps/usr/$lib/libEGL.so.1" "vision_grasp/sim/gl/usr/$lib/libEGL.so.1"
fi
font=share/fonts/truetype/wqy/wqy-microhei.ttc
target="vision_grasp/evaluation/fonts/usr/$font"
mkdir -p "$(dirname "$target")"
if [[ -f "/usr/$font" ]]; then
    ln -sfnT "/usr/$font" "$target"
else
    [[ -f deps/usr/$font ]] || install_local fonts-wqy-microhei
    ln -sfnT "$PWD/deps/usr/$font" "$target"
fi
