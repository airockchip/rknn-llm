#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Rockchip Electronics Co., Ltd.

set -euo pipefail

src=$(cd "$(dirname "$0")" && pwd)
build_type=${BUILD_TYPE:-Release}
arch=${TARGET_ARCH:-aarch64}
case "$arch" in
    aarch64) triple=aarch64-none-linux-gnu ;;
    armhf)   triple=arm-none-linux-gnueabihf ;;
    *) echo "TARGET_ARCH must be aarch64 or armhf" >&2; exit 1 ;;
esac

prefix=${CROSS_COMPILE:-$HOME/opts/gcc-arm-10.2-2020.11-x86_64-$triple/bin/$triple-}
build=${BUILD_DIR:-$src/build/Linux_${arch}_${build_type}}
install=${INSTALL_DIR:-$src/install/demo_Linux_${arch}}

cmake -S "$src" -B "$build" \
    -DCMAKE_SYSTEM_NAME=Linux \
    -DCMAKE_SYSTEM_PROCESSOR="$arch" \
    -DCMAKE_C_COMPILER="${prefix}gcc" \
    -DCMAKE_CXX_COMPILER="${prefix}g++" \
    -DCMAKE_BUILD_TYPE="$build_type" \
    -DCMAKE_INSTALL_PREFIX="$install" \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON "$@"
cmake --build "$build" --target install --parallel "${JOBS:-4}"
