# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Rockchip Electronics Co., Ltd.

cmake_minimum_required(VERSION 3.13)
project(rkllm_demo)

set(RKLLM_RUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../rkllm-runtime" CACHE PATH "RKLLM runtime directory")
if(ANDROID)
    set(TARGET_LIB_ARCH "${CMAKE_ANDROID_ARCH_ABI}")
elseif(CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(TARGET_LIB_ARCH aarch64)
else()
    set(TARGET_LIB_ARCH armhf)
endif()
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/install/demo_${CMAKE_SYSTEM_NAME}_${TARGET_LIB_ARCH}")
endif()

set(RKLLM_API "${RKLLM_RUNTIME_ROOT}/${CMAKE_SYSTEM_NAME}/librkllm_api")
set(RKLLM_LIB_DIR "${RKLLM_API}/${TARGET_LIB_ARCH}")
add_executable(llm_demo src/llm_demo.cpp)
target_compile_features(llm_demo PRIVATE cxx_std_11)
target_include_directories(llm_demo PRIVATE "${RKLLM_API}/include")
target_link_libraries(llm_demo PRIVATE "${RKLLM_LIB_DIR}/librkllmrt.so")
if(ANDROID)
    # The Android runtime requires the OpenMP library for the same ABI.
    target_link_libraries(llm_demo PRIVATE log "${RKLLM_LIB_DIR}/libomp.so")
    install(FILES "${RKLLM_LIB_DIR}/libomp.so" DESTINATION lib)
endif()

install(TARGETS llm_demo DESTINATION .)
install(FILES "${RKLLM_LIB_DIR}/librkllmrt.so" DESTINATION lib)
