#!/bin/bash
set -e

if [[ -z ${GCC_COMPILER_PREFIX:-} ]]; then
    ARM_TOOLCHAIN="$HOME/opts/gcc-arm-10.2-2020.11-x86_64-aarch64-none-linux-gnu/bin/aarch64-none-linux-gnu"
    if [[ -x "${ARM_TOOLCHAIN}-gcc" && -x "${ARM_TOOLCHAIN}-g++" ]]; then
        GCC_COMPILER_PREFIX=$ARM_TOOLCHAIN
    elif command -v aarch64-linux-gnu-gcc >/dev/null 2>&1 && command -v aarch64-linux-gnu-g++ >/dev/null 2>&1; then
        GCC_COMPILER_PREFIX=aarch64-linux-gnu
    elif command -v aarch64-none-linux-gnu-gcc >/dev/null 2>&1 && command -v aarch64-none-linux-gnu-g++ >/dev/null 2>&1; then
        GCC_COMPILER_PREFIX=aarch64-none-linux-gnu
    else
        echo "AArch64 GCC toolchain not found. Set GCC_COMPILER_PREFIX to the compiler path without -gcc or -g++." >&2
        exit 1
    fi
fi

C_COMPILER="${GCC_COMPILER_PREFIX}-gcc"
CXX_COMPILER="${GCC_COMPILER_PREFIX}-g++"
for compiler in "$C_COMPILER" "$CXX_COMPILER"; do
    if ! command -v "$compiler" >/dev/null 2>&1; then
        echo "Compiler not found: $compiler" >&2
        exit 1
    fi
done

rm -rf build
mkdir build && cd build

cmake .. -DCMAKE_C_COMPILER="$C_COMPILER" \
        -DCMAKE_CXX_COMPILER="$CXX_COMPILER" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_SYSTEM_NAME=Linux \
        -DCMAKE_SYSTEM_PROCESSOR=aarch64

make -j8
make install
