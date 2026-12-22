#!/usr/bin/env bash
# Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
# Use and redistribution are subject to the LICENSE file in the repository root.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="rk3588"
ARCH="arm64-v8a"
BUILD_TYPE="Release"
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
CLEAN=0

# Keep Conda tools while discarding flags intended for the host architecture.
unset CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS

usage() {
  cat <<'EOF'
Usage:
  export ANDROID_NDK_ROOT=<ANDROID_NDK_ROOT>
  ./build-android.sh -t <TARGET_PLATFORM> -a <ABI> -b <TYPE> [options]

Environment:
  ANDROID_NDK_ROOT      Android NDK root. Required.
  RKLLM_RUNTIME_ROOT    Optional RKLLM SDK runtime directory (headers and libs).

Options:
  -t TARGET             rk3588, rk3576, rk3562 or rv1126b (default: rk3588)
  -a ABI                arm64-v8a, armeabi-v7a or all (default: arm64-v8a)
  -b TYPE               Debug, Release or RelWithDebInfo (default: Release)
  -j N                  parallel jobs
  -c                    remove selected build/install directories first
  -h                    show help
EOF
}

while getopts ":t:a:b:j:ch" opt; do
  case "$opt" in
    t) TARGET="$OPTARG" ;;
    a) ARCH="$OPTARG" ;;
    b) BUILD_TYPE="$OPTARG" ;;
    j) JOBS="$OPTARG" ;;
    c) CLEAN=1 ;;
    h) usage; exit 0 ;;
    :) echo "Missing value for -$OPTARG" >&2; usage; exit 2 ;;
    *) echo "Unknown option: -$OPTARG" >&2; usage; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
if [ "$#" -ne 0 ]; then
  echo "Unexpected argument: $1" >&2
  exit 2
fi
if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "-j must be a positive integer" >&2
  exit 2
fi

case "$TARGET" in
  rk3588|rk3576|rk3562|rv1126b) ;;
  *) echo "Unsupported target: $TARGET (supported: rk3588, rk3576, rk3562, rv1126b)" >&2; exit 2 ;;
esac
case "$BUILD_TYPE" in Debug|Release|RelWithDebInfo) ;; *) echo "Unsupported build type: $BUILD_TYPE" >&2; exit 2 ;; esac
case "$ARCH" in arm64-v8a|armeabi-v7a|all) ;; *) echo "Unsupported Android ABI: $ARCH" >&2; exit 2 ;; esac

if [ -z "${ANDROID_NDK_ROOT:-}" ]; then
  echo "ANDROID_NDK_ROOT is required." >&2
  usage
  exit 2
fi

TOOLCHAIN="$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake"
if [ ! -f "$TOOLCHAIN" ]; then
  echo "Android NDK toolchain not found: $TOOLCHAIN" >&2
  exit 1
fi

build_one() {
  local abi="$1"
  local build_dir="$ROOT/build/android-${abi}-${BUILD_TYPE}"
  local install_dir="$ROOT/install/android-${abi}"

  if [ "$CLEAN" -eq 1 ]; then
    rm -rf "$build_dir" "$install_dir"
  fi
  cmake -S "$ROOT" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
    -DANDROID_NDK="$ANDROID_NDK_ROOT" \
    -DANDROID_ABI="$abi" \
    -DANDROID_PLATFORM=android-26 \
    -DANDROID_STL=c++_static \
    -DCMAKE_C_FLAGS= \
    -DCMAKE_CXX_FLAGS= \
    -DCMAKE_EXE_LINKER_FLAGS= \
    -DCMAKE_INSTALL_PREFIX="$install_dir" \
    -DRK_SERVER_INCLUDE_ROOT="$ROOT/include" \
    -DRKLLM_RUNTIME_ROOT="${RKLLM_RUNTIME_ROOT:-$ROOT/../../rkllm-runtime}" \
    -DRK_TOKENIZER_ROOT="$ROOT/../3rdparty/tokenizer" \
    -DRK_TARGET_PLATFORM="$TARGET" \
    -DRK_ARCH="$abi" \
    -DRK_BUILD_TYPE="$BUILD_TYPE" \
    -DRK_INSTALL_SUBDIR="android-${abi}"
  cmake --build "$build_dir" --parallel "$JOBS"
  cmake --install "$build_dir"
  echo "Installed: $install_dir"
}

if [ "$ARCH" = "all" ]; then
  build_one arm64-v8a
  build_one armeabi-v7a
else
  build_one "$ARCH"
fi
