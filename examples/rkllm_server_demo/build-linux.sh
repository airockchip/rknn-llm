#!/usr/bin/env bash
# Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
# Use and redistribution are subject to the LICENSE file in the repository root.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="rk3588"
ARCH="aarch64"
BUILD_TYPE="Release"
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
CLEAN=0

# This script always supplies an explicit Linux cross compiler.  Conda
# environments may export native host flags (for example -march=nocona and
# -mtune=haswell), which are invalid for the selected target architecture.
# Keep the Conda environment available for tools such as CMake, but do not
# inherit its native compiler settings into the cross build.
unset CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS

usage() {
  cat <<'EOF'
Usage:
  export GCC_COMPILER=<GCC_COMPILER_PATH>
  ./build-linux.sh -t <TARGET_PLATFORM> -a <ARCH> -b <TYPE> [options]

Environment:
  GCC_COMPILER          C++ cross compiler path, or its bin directory.
                        Required when -a selects one architecture.
  GCC_COMPILER_AARCH64  Required by aarch64 when -a all is used.
  GCC_COMPILER_ARMHF    Required by armhf when -a all is used.
  RKLLM_RUNTIME_ROOT    Optional RKLLM SDK runtime directory (headers and libs).

Options:
  -t TARGET             rk3588, rk3576, rk3562 or rv1126b (default: rk3588)
  -a ARCH               aarch64, armhf or all (default: aarch64)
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
case "$ARCH" in aarch64|armhf|all) ;; *) echo "Unsupported architecture: $ARCH" >&2; exit 2 ;; esac

resolve_compilers() {
  local arch="$1"
  local supplied=""

  if [ "$ARCH" = "all" ]; then
    if [ "$arch" = "aarch64" ]; then
      supplied="${GCC_COMPILER_AARCH64:-}"
    else
      supplied="${GCC_COMPILER_ARMHF:-}"
    fi
  else
    supplied="${GCC_COMPILER:-}"
  fi

  if [ -z "$supplied" ]; then
    if [ "$ARCH" = "all" ]; then
      echo "Set GCC_COMPILER_${arch^^} for -a all." >&2
    else
      echo "GCC_COMPILER is required." >&2
    fi
    exit 2
  fi

  if [ -f "$supplied" ] && [ -x "$supplied" ]; then
    case "$(basename "$supplied")" in
      *-g++) CC_PATH="${supplied%g++}gcc"; CXX_PATH="$supplied" ;;
      *clang++) CC_PATH="${supplied%clang++}clang"; CXX_PATH="$supplied" ;;
      *) echo "GCC_COMPILER must be a C++ cross compiler or a bin directory." >&2; exit 2 ;;
    esac
  else
    local bindir="$supplied"
    if [ -d "$supplied/bin" ]; then
      bindir="$supplied/bin"
    fi
    local prefixes=()
    if [ "$arch" = "aarch64" ]; then
      prefixes=(aarch64-none-linux-gnu aarch64-linux-gnu)
    else
      prefixes=(arm-linux-gnueabihf arm-none-linux-gnueabihf)
    fi
    CC_PATH=""
    CXX_PATH=""
    for prefix in "${prefixes[@]}"; do
      if [ -x "$bindir/${prefix}-gcc" ] && [ -x "$bindir/${prefix}-g++" ]; then
        CC_PATH="$bindir/${prefix}-gcc"
        CXX_PATH="$bindir/${prefix}-g++"
        break
      fi
    done
  fi

  if [ ! -x "$CC_PATH" ] || [ ! -x "$CXX_PATH" ]; then
    echo "Cannot find matching C/C++ compilers for $arch at $supplied." >&2
    echo "Set GCC_COMPILER to the complete *-g++ path or its bin directory." >&2
    exit 1
  fi
  local machine
  machine="$("$CXX_PATH" -dumpmachine)"
  case "$arch:$machine" in
    aarch64:aarch64*-linux*|armhf:arm*-linux-gnueabihf*) ;;
    *) echo "Compiler target '$machine' does not match -a $arch." >&2; exit 2 ;;
  esac
}

build_one() {
  local arch="$1"
  local build_dir="$ROOT/build/linux-${arch}-${BUILD_TYPE}"
  local install_dir="$ROOT/install/linux-${arch}"

  resolve_compilers "$arch"
  if [ "$CLEAN" -eq 1 ]; then
    rm -rf "$build_dir" "$install_dir"
  fi

  cmake -S "$ROOT" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DCMAKE_SYSTEM_NAME=Linux \
    -DCMAKE_SYSTEM_PROCESSOR="$arch" \
    -DCMAKE_C_COMPILER="$CC_PATH" \
    -DCMAKE_CXX_COMPILER="$CXX_PATH" \
    -DCMAKE_C_FLAGS= \
    -DCMAKE_CXX_FLAGS= \
    -DCMAKE_EXE_LINKER_FLAGS= \
    -DCMAKE_INSTALL_PREFIX="$install_dir" \
    -DRK_SERVER_INCLUDE_ROOT="$ROOT/include" \
    -DRKLLM_RUNTIME_ROOT="${RKLLM_RUNTIME_ROOT:-$ROOT/../../rkllm-runtime}" \
    -DRK_TOKENIZER_ROOT="$ROOT/../3rdparty/tokenizer" \
    -DRK_TARGET_PLATFORM="$TARGET" \
    -DRK_ARCH="$arch" \
    -DRK_BUILD_TYPE="$BUILD_TYPE" \
    -DRK_INSTALL_SUBDIR="linux-${arch}"
  cmake --build "$build_dir" --parallel "$JOBS"
  cmake --install "$build_dir"
  echo "Installed: $install_dir"
}

if [ "$ARCH" = "all" ]; then
  build_one aarch64
  build_one armhf
else
  build_one "$ARCH"
fi
