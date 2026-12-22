# Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
# Use and redistribution are subject to the LICENSE file in the repository root.

cmake_minimum_required(VERSION 3.18)
project(rkllm_server CXX C)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(
    RK_TARGET_PLATFORM
    "rk3588"
    CACHE STRING
    "Target Rockchip platform: rk3588;rk3576;rk3562;rv1126b"
)
set(RK_ARCH "" CACHE STRING "Target architecture")
set(RK_BUILD_TYPE "Release" CACHE STRING "Requested build profile")
set(
    RK_SERVER_INCLUDE_ROOT
    "${PROJECT_SOURCE_DIR}/include"
    CACHE PATH
    "RKLLM server public header root"
)
set(
    RKLLM_RUNTIME_ROOT
    "${PROJECT_SOURCE_DIR}/../../rkllm-runtime"
    CACHE PATH
    "Bundled RKLLM runtime root"
)
set(
    RKNN_ROOT
    "${PROJECT_SOURCE_DIR}/../3rdparty/rknn"
    CACHE PATH
    "Bundled RKNN runtime root"
)
set(
    RK_TOKENIZER_ROOT
    "${PROJECT_SOURCE_DIR}/../3rdparty/tokenizer"
    CACHE PATH
    "Bundled external tokenizer root"
)
if(NOT RK_ARCH)
    if(ANDROID)
        set(RK_ARCH "arm64-v8a")
    else()
        set(RK_ARCH "aarch64")
    endif()
endif()

set(RK_SUPPORTED_PLATFORMS rk3588 rk3576 rk3562 rv1126b)
list(FIND RK_SUPPORTED_PLATFORMS "${RK_TARGET_PLATFORM}" _platform_index)
if(_platform_index EQUAL -1)
    message(
        FATAL_ERROR
        "Unsupported RK_TARGET_PLATFORM=${RK_TARGET_PLATFORM}; "
        "supported: rk3588, rk3576, rk3562, rv1126b"
    )
endif()

set(_os "")
set(_runtime_arch "")
set(_tokenizer_arch "")
set(_extra_libraries "")
set(_rknn_os "")
set(_rknn_arch "")
set(_is_android FALSE)

if(RK_ARCH STREQUAL "aarch64")
    set(_os "linux")
    set(_runtime_arch "aarch64")
    set(_tokenizer_arch "linux-aarch64")
    set(_rknn_os "Linux")
    set(_rknn_arch "aarch64")
elseif(RK_ARCH STREQUAL "armhf")
    set(_os "linux")
    set(_runtime_arch "armhf")
    set(_tokenizer_arch "linux-armhf")
    set(_rknn_os "Linux")
    set(_rknn_arch "armhf")
elseif(RK_ARCH STREQUAL "arm64-v8a")
    set(_os "android")
    set(_runtime_arch "arm64-v8a")
    set(_tokenizer_arch "android-arm64-v8a")
    set(_rknn_os "Android")
    set(_rknn_arch "arm64-v8a")
    set(_is_android TRUE)
elseif(RK_ARCH STREQUAL "armeabi-v7a")
    set(_os "android")
    set(_runtime_arch "armeabi-v7a")
    set(_tokenizer_arch "android-armeabi-v7a")
    set(_rknn_os "Android")
    set(_rknn_arch "armeabi-v7a")
    set(_is_android TRUE)
else()
    message(FATAL_ERROR "Unsupported RK_ARCH=${RK_ARCH}")
endif()

set(_rknn_include
    "${RKNN_ROOT}/${_rknn_os}/librknn_api/include")
set(_rknn_library
    "${RKNN_ROOT}/${_rknn_os}/librknn_api/${_rknn_arch}/librknnrt.so")

set(
    RK_INSTALL_SUBDIR
    "${_os}-${RK_ARCH}"
    CACHE STRING
    "Install subdirectory"
)

if(_is_android)
    set(_runtime_include "${RKLLM_RUNTIME_ROOT}/Android/librkllm_api/include")
    set(_runtime_library
        "${RKLLM_RUNTIME_ROOT}/Android/librkllm_api/${_runtime_arch}/librkllmrt.so")
    set(_runtime_extra
        "${RKLLM_RUNTIME_ROOT}/Android/librkllm_api/${_runtime_arch}/libomp.so")
    if(NOT EXISTS "${_runtime_extra}" AND RK_ARCH STREQUAL "armeabi-v7a")
        file(GLOB _ndk_arm_omp
            "${ANDROID_NDK}/toolchains/llvm/prebuilt/linux-x86_64/lib64/clang/*/lib/linux/arm/libomp.so")
        if(_ndk_arm_omp)
            list(GET _ndk_arm_omp 0 _runtime_extra)
        endif()
    endif()
    if(NOT EXISTS "${_runtime_extra}")
        message(FATAL_ERROR "Missing Android OpenMP runtime: ${_runtime_extra}")
    endif()
    # Link OpenMP explicitly as well as packaging it. Some NDK linkers do not
    # search the Runtime's directory for its transitive libomp dependency.
    set(_extra_libraries log "${_runtime_extra}")
else()
    set(_runtime_include "${RKLLM_RUNTIME_ROOT}/Linux/librkllm_api/include")
    set(_runtime_library
        "${RKLLM_RUNTIME_ROOT}/Linux/librkllm_api/${_runtime_arch}/librkllmrt.so")
endif()

set(_tokenizer_include "${RK_TOKENIZER_ROOT}/include")
set(_tokenizer_library
    "${RK_TOKENIZER_ROOT}/${_tokenizer_arch}/lib/libtokenizer.a")
set(_tokenizer_regex_object
    "${RK_TOKENIZER_ROOT}/${_tokenizer_arch}/lib/regex_lookahead.cpp.o")

foreach(_required
        "${_runtime_include}/rkllm.h"
        "${_runtime_library}"
        "${_tokenizer_include}/Tokenizer.h"
        "${_tokenizer_library}"
        "${_tokenizer_regex_object}"
        "${_rknn_include}/rknn_api.h"
        "${_rknn_library}")
    if(NOT EXISTS "${_required}")
        message(FATAL_ERROR "Required file not found: ${_required}")
    endif()
endforeach()

# Re-detect the public ABI when the SDK is replaced in place.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_runtime_include}/rkllm.h")
set(_runtime_has_checkpoint FALSE)
file(STRINGS "${_runtime_include}/rkllm.h" _checkpoint_api
    REGEX "RKLLMCheckpointParam")
if(_checkpoint_api)
    set(_runtime_has_checkpoint TRUE)
endif()

find_package(Threads REQUIRED)

set(RKLLM_SERVER_SOURCES
    src/config.cpp
    src/chat_request.cpp
    src/prompt.cpp
    src/structured.cpp
    src/scheduler.cpp
    src/session.cpp
    src/qwen3_asr.cpp
    src/multimodal.cpp
    src/renderer.cpp
    src/tokenizer.cpp
    src/realtime_session.cpp
    src/pointer_head.cpp
    src/runtime.cpp
    src/systemone.cpp
    src/http_server.cpp
    src/main.cpp
)

add_executable(rkllm-server ${RKLLM_SERVER_SOURCES})
target_include_directories(rkllm-server PRIVATE
    "${RK_SERVER_INCLUDE_ROOT}"
)
target_include_directories(rkllm-server SYSTEM PRIVATE
    "${PROJECT_SOURCE_DIR}/../3rdparty"
    "${PROJECT_SOURCE_DIR}/../3rdparty/stb_image"
    "${PROJECT_SOURCE_DIR}/../3rdparty/pocketfft/include"
    "${_runtime_include}"
    "${_rknn_include}"
    "${_tokenizer_include}"
)
target_compile_definitions(rkllm-server PRIVATE
    RK_TARGET_PLATFORM="${RK_TARGET_PLATFORM}"
    RK_BUILD_TYPE="${RK_BUILD_TYPE}"
)
if(_runtime_has_checkpoint)
    target_compile_definitions(rkllm-server PRIVATE RKLLM_CHECKPOINT_API=1)
endif()
target_compile_options(rkllm-server PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wno-deprecated-declarations
)
target_sources(rkllm-server PRIVATE "${_tokenizer_regex_object}")
target_link_libraries(rkllm-server PRIVATE
    "${_runtime_library}"
    "${_rknn_library}"
    "${_tokenizer_library}"
    Threads::Threads
    dl
    m
    ${_extra_libraries}
)

if(RK_ARCH STREQUAL "aarch64")
    target_link_options(rkllm-server PRIVATE
        -static-libstdc++
        -static-libgcc
        "-Wl,-z,origin"
    )
elseif(RK_ARCH STREQUAL "armhf")
    # Resolve shared-library dependencies on the board when its libc or
    # libstdc++ provides symbols absent from the armhf cross-toolchain.
    target_link_options(rkllm-server PRIVATE
        "-Wl,--allow-shlib-undefined"
        "-Wl,-z,origin"
    )
else()
    # Android resolves $ORIGIN in DT_RUNPATH. Older linkers warn about
    # the separate DF_1_ORIGIN flag generated by -z origin.
    target_link_options(rkllm-server PRIVATE
        "-Wl,-rpath,\$ORIGIN/lib"
    )
endif()

set_target_properties(rkllm-server PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    INSTALL_RPATH "\$ORIGIN/lib"
)

configure_file("${PROJECT_SOURCE_DIR}/run.sh" "${CMAKE_BINARY_DIR}/run.sh" COPYONLY)

install(TARGETS rkllm-server RUNTIME DESTINATION .)
install(FILES "${_runtime_library}" DESTINATION lib)
install(FILES "${_rknn_library}" DESTINATION lib)
if(_is_android)
    install(FILES "${_runtime_extra}" DESTINATION lib)
endif()
install(PROGRAMS "${CMAKE_BINARY_DIR}/run.sh" DESTINATION .)

# Board deployments often contain only this tree. Keep upstream notices
# intact, including the relative links in the tokenizer inventory.
set(_third_party "${PROJECT_SOURCE_DIR}/../3rdparty")
install(FILES "${PROJECT_SOURCE_DIR}/../../LICENSE" DESTINATION .)
foreach(_notice httplib/LICENSE nlohmann/LICENSE.MIT stb_image/LICENSE.txt pocketfft/LICENSE)
    get_filename_component(_component "${_notice}" DIRECTORY)
    install(FILES "${_third_party}/${_notice}" DESTINATION "licenses/${_component}")
endforeach()
install(FILES "${RK_TOKENIZER_ROOT}/THIRD_PARTY_NOTICES.md" DESTINATION licenses/tokenizer)
install(DIRECTORY "${RK_TOKENIZER_ROOT}/licenses" DESTINATION licenses/tokenizer)
if(_is_android)
    install(FILES "${ANDROID_NDK}/NOTICE" "${ANDROID_NDK}/NOTICE.toolchain"
            DESTINATION licenses/android-ndk OPTIONAL)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Release")
    install(CODE "
        execute_process(
            COMMAND \"${CMAKE_STRIP}\" --strip-unneeded
                    \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/rkllm-server\"
        )
    ")
endif()

message(STATUS "RK target platform : ${RK_TARGET_PLATFORM}")
message(STATUS "RK target arch     : ${RK_ARCH}")
message(STATUS "RK install subdir  : install/${RK_INSTALL_SUBDIR}")
message(STATUS "RKLLM runtime      : ${_runtime_library}")
message(STATUS "RKNN runtime       : ${_rknn_library}")
message(STATUS "Tokenizer library  : ${_tokenizer_library}")
message(STATUS "Checkpoint API     : ${_runtime_has_checkpoint}")
