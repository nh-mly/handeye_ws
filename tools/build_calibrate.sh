#!/usr/bin/env bash
# 构建 ArmGS calibrate（不依赖 Bazel）。
# 用法: tools/build_calibrate.sh [ARMGS_DIR] [OUT]
set -euo pipefail
ARMGS_DIR="${1:-$(cd "$(dirname "$0")/.." && pwd)/vendor/armgs}"
OUT="${2:-$(cd "$(dirname "$0")" && pwd)/armgs_calibrate}"
NF_DIR="${NF_DIR:-$(cd "$(dirname "$0")/.." && pwd)/.cache}"
mkdir -p "$NF_DIR/nanoflann"
if [ ! -f "$NF_DIR/nanoflann/nanoflann.hpp" ]; then
  echo "下载 nanoflann 1.7.1 ..."
  curl -sSL -o "$NF_DIR/nanoflann/nanoflann.hpp" \
    https://raw.githubusercontent.com/jlblancoc/nanoflann/v1.7.1/include/nanoflann.hpp
fi
g++ -std=c++20 -O2 \
  -I"$ARMGS_DIR/include" -I/usr/include/eigen3 -I"$NF_DIR" \
  "$ARMGS_DIR/apps/calibrate.cpp" \
  "$ARMGS_DIR/src/calibration_io.cpp" \
  "$ARMGS_DIR/src/hand_eye.cpp" \
  "$ARMGS_DIR/src/hand_eye_detail.cpp" \
  -o "$OUT"
echo "built $OUT"
