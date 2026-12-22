# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Rockchip Electronics Co., Ltd.

cmake_minimum_required(VERSION 3.15.1)

project(demo)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(RKLLM_RUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../rkllm-runtime" CACHE PATH "RKLLM runtime directory")
set(RKLLM_THIRD_PARTY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../3rdparty" CACHE PATH "Multimodal dependencies directory")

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

# OpenCV
if(ANDROID)
  set(OpenCV_DIR "${RKLLM_THIRD_PARTY_ROOT}/opencv/OpenCV-android-sdk/sdk/native/jni/abi-${TARGET_LIB_ARCH}")
else()
  add_link_options("-Wl,-Bsymbolic")
  set(OpenCV_DIR "${RKLLM_THIRD_PARTY_ROOT}/opencv/opencv-linux-${TARGET_LIB_ARCH}/share/OpenCV")
endif()
find_package(OpenCV REQUIRED)

# RKNN and RKLLM runtimes
set(RKNN_API "${RKLLM_THIRD_PARTY_ROOT}/rknn/${CMAKE_SYSTEM_NAME}/librknn_api")
set(LIBRKNNRT "${RKNN_API}/${TARGET_LIB_ARCH}/librknnrt.so")
set(RKLLM_API "${RKLLM_RUNTIME_ROOT}/${CMAKE_SYSTEM_NAME}/librkllm_api")
set(RKLLM_LIB_DIR "${RKLLM_API}/${TARGET_LIB_ARCH}")

# imgenc
include_directories(src "${RKNN_API}/include")
add_executable(imgenc src/image_enc.cc src/img_encoder.cpp)
target_link_libraries(imgenc PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT})

# audioenc
include_directories("${RKLLM_THIRD_PARTY_ROOT}/pocketfft/include" "${RKLLM_THIRD_PARTY_ROOT}/miniaudio")
add_executable(audioenc src/audio_enc.cc src/audio_encoder.cpp src/audio_utils.cc)
if(ANDROID)
  target_link_libraries(audioenc PRIVATE ${LIBRKNNRT} log m dl)
else()
  target_link_libraries(audioenc PRIVATE ${LIBRKNNRT} m dl pthread)
endif()

add_executable(demo src/image_enc.cc src/audio_enc.cc src/audio_utils.cc src/main.cpp)
target_include_directories(demo PRIVATE "${RKLLM_API}/include")
target_link_libraries(demo PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT} "${RKLLM_LIB_DIR}/librkllmrt.so")
if(ANDROID)
  # The Android runtime requires the OpenMP library for the same ABI.
  target_link_libraries(demo PRIVATE log "${RKLLM_LIB_DIR}/libomp.so")
  install(FILES "${RKLLM_LIB_DIR}/libomp.so" DESTINATION lib)
endif()
# Keep application symbols private to avoid conflicts with the runtime.
target_link_options(demo PRIVATE "-Wl,--no-undefined,--version-script,${CMAKE_CURRENT_SOURCE_DIR}/c_export.map")

install(TARGETS imgenc audioenc demo DESTINATION .)
install(FILES "${LIBRKNNRT}" "${RKLLM_LIB_DIR}/librkllmrt.so" DESTINATION lib)
install(FILES ../data/demo.jpg DESTINATION .)
