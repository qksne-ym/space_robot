#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
lib="$PWD/deps/usr/lib/x86_64-linux-gnu"
obj=build/CMakeFiles/mnplt_sim.dir/src
flags=(-Ideps/usr/include -Imnplt_sim-main/include)
links=("$obj"/controller.cc.o "$obj"/dynamics/*.o "$obj"/wrapper/*.o -L"$lib" -Wl,-rpath,"$lib" -ltinyxml2)
g++ -std=c++17 -O2 "${flags[@]}" check/inertia.cpp "${links[@]}" -o build/check_inertia
build/check_inertia mnplt_sim-main/model/dual_arm_spacerobot/urdf/dual_arm_spacerobot.urdf > logs/inertia.csv
cat logs/inertia.csv
g++ -g -O1 -fno-omit-frame-pointer -fsanitize=address -fno-pie -no-pie "${flags[@]}" mnplt_sim-main/src/main.cc "${links[@]}" -o build/check_asan
mkdir -p logs/asan
(
  cd logs/asan
  ulimit -c 0
  timeout 0.5 ../../build/check_asan ../../mnplt_sim-main/model/SC_3DoF.urdf >/dev/null 2>../asan.log || true
)
grep 'SUMMARY: AddressSanitizer:' logs/asan.log || head -n 5 logs/asan.log
bash check/api.sh
