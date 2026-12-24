#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
g++ -std=c++17 -I"$PWD/deps/usr/include" -Imnplt_sim-main/include -c check/api.cpp -o build/api.o
obj=build/CMakeFiles/mnplt_sim.dir/src
lib="$PWD/deps/usr/lib/x86_64-linux-gnu"
if g++ build/api.o "$obj"/dynamics/*.o "$obj"/wrapper/*.o "$obj"/controller.cc.o -L"$lib" -ltinyxml2 -o build/api >logs/api.log 2>&1; then
  echo "All tested symbols linked."
else
  grep 'undefined reference' logs/api.log | cut -c1-122 || cat logs/api.log
fi
