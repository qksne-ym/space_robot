#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
lib="$PWD/deps/usr/lib/x86_64-linux-gnu"
mkdir -p logs
cmake -S mnplt_sim-main -B build -DUSE_ROS=OFF -DCMAKE_CXX_FLAGS="-fPIC -I\"$PWD/deps/usr/include\"" -DCMAKE_EXE_LINKER_FLAGS="-L\"$lib\" -Wl,-rpath,\"$lib\""
cmake --build build -j "${JOBS:-4}"
obj=build/CMakeFiles/mnplt_sim.dir/src
g++ -std=c++17 -O2 -fPIC -shared -I"$PWD/deps/usr/include" -Imnplt_sim-main/include \
    check/bridge.cpp "$obj"/dynamics/*.o "$obj"/wrapper/*.o -L"$lib" \
    -Wl,-rpath,"$lib" -Wl,--no-undefined -ltinyxml2 -o build/libmnplt_check.so
