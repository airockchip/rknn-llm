#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Rockchip Electronics Co., Ltd.

set -euo pipefail

src=$(cd "$(dirname "$0")" && pwd)
build_type=${BUILD_TYPE:-Release}
arch=${TARGET_ARCH:-arm64-v8a}
case "$arch" in
    arm64-v8a|armeabi-v7a) ;;
    *) echo "TARGET_ARCH must be arm64-v8a or armeabi-v7a" >&2; exit 1 ;;
esac

ndk=${ANDROID_NDK_HOME:-$HOME/opts/android-ndk-r21e}
build=${BUILD_DIR:-$src/build/Android_${arch}_${build_type}}
install=${INSTALL_DIR:-$src/install/demo_Android_${arch}}

cmake -S "$src" -B "$build" \
    -DCMAKE_SYSTEM_NAME=Android \
    -DCMAKE_ANDROID_NDK="$ndk" \
    -DCMAKE_ANDROID_ARCH_ABI="$arch" \
    -DCMAKE_SYSTEM_VERSION=23 \
    -DCMAKE_ANDROID_STL_TYPE=c++_static \
    -DCMAKE_BUILD_TYPE="$build_type" \
    -DCMAKE_INSTALL_PREFIX="$install" \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON "$@"
cmake --build "$build" --target install --parallel "${JOBS:-4}"
