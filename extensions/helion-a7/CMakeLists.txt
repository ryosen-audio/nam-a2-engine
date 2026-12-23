# SPDX-License-Identifier: MPL-2.0
#
# extensions/helion-a7 —— Helion NAM A2 优化扩展（独立后端）
#
# 由根 CMakeLists.txt 的 NAM_A2_HELION_A7=ON 引入；也被下游（Helion）通过
# add_subdirectory 直接引入。不替换任何官方 engines/* 目标，官方 API 不变。
# 扩展 C API 使用隔离的 nam_a2_helion_* 命名/头文件，不冒充官方 ABI；
# API 风格参考上游 nam-a2-engine（MIT, Copyright (c) 2026 TONE3000）。
#
# 目标：
#   nam_a2_helion_a7  C++20 后端 + 隔离 C API（静态库）
#   nam_a2::helion_a7 别名
#   nam_a2_helion_accuracy   上游 test/accuracy 经 test/compat 名称映射对拍
#   nam_a2_helion_tests      golden / 流水线 / INT16 / 标量-NEON 等价测试

option(NAM_A2_HELION_A7_TESTS "Build helion-a7 tests" ON)
option(NAM_A2_HELION_A7_FULL_ACCURACY_TEST
    "Register the full upstream accuracy check-all as a CTest (very slow)" OFF)
option(NAM_A2_HELION_FREESTANDING
    "Disable POSIX pthread service / link without Threads for freestanding builds" OFF)

set(HELION_A7_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

add_library(nam_a2_helion_a7 STATIC
    src/model.cpp
    src/neon_armv7.cpp
    src/neon_aarch64.cpp
    src/parallel.cpp
    src/engine.cpp
    src/c_api.cpp
)
target_include_directories(nam_a2_helion_a7 PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
set_target_properties(nam_a2_helion_a7 PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON)
target_compile_options(nam_a2_helion_a7 PRIVATE
    -Wall -Wextra -Wno-unused-parameter
    # 与 Helion / 上游嵌入式约束一致：无异常、无 RTTI、无 unwind 表，便于
    # freestanding 符号闭合（不引入 __cxa_*/__gxx_personality_v0/terminate）。
    -fno-exceptions -fno-rtti -fno-threadsafe-statics
    -fno-unwind-tables -fno-asynchronous-unwind-tables
    # 与 Helion 原构建一致：允许 FMA 收缩；与上游 golden 的误差在 accuracy 容差内。
    -ffp-contract=fast)

# 复用根 CMake 的 .namb reader；独立引入时退回到仓库自带 namb_reader.c。
if(NOT TARGET nam_a2_namb)
    add_library(nam_a2_namb STATIC "${HELION_A7_ROOT}/namb/namb_reader.c")
    target_include_directories(nam_a2_namb PUBLIC "${HELION_A7_ROOT}/namb")
    set_target_properties(nam_a2_namb PROPERTIES
        C_STANDARD 99
        POSITION_INDEPENDENT_CODE ON)
endif()
target_link_libraries(nam_a2_helion_a7 PUBLIC nam_a2_namb)

# 测试专用同步钩子（确定性并发交错测试）；Helion 后端关闭本扩展测试时
# 不定义该宏，生产库与 freestanding 符号闭合不受影响。
if(NAM_A2_HELION_A7_TESTS)
    target_compile_definitions(nam_a2_helion_a7 PUBLIC NAM_A2_HELION_TESTING=1)
endif()

if(NAM_A2_HELION_FREESTANDING)
    target_compile_definitions(nam_a2_helion_a7 PUBLIC NAM_A2_HELION_FREESTANDING=1)
endif()

if(UNIX AND NOT CMAKE_CROSSCOMPILING AND NOT NAM_A2_HELION_FREESTANDING)
    find_package(Threads REQUIRED)
    target_link_libraries(nam_a2_helion_a7 PUBLIC Threads::Threads)
endif()

add_library(nam_a2::helion_a7 ALIAS nam_a2_helion_a7)

if(NAM_A2_HELION_A7_TESTS)
    # 上游 test/accuracy 的 C 对拍程序：通过 test/compat 的名称映射 shim
    # 编译到隔离的 nam_a2_helion_* 扩展 API（不修改上游 accuracy.c）。
    add_executable(nam_a2_helion_accuracy
        "${HELION_A7_ROOT}/test/accuracy/accuracy.c"
        "${HELION_A7_ROOT}/test/accuracy/a2_reference_f32.c"
        "${HELION_A7_ROOT}/reference/a2_reference.c")
    target_include_directories(nam_a2_helion_accuracy PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/test/compat"
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${HELION_A7_ROOT}/test/accuracy"
        "${HELION_A7_ROOT}/reference"
        "${HELION_A7_ROOT}/namb")
    target_link_libraries(nam_a2_helion_accuracy PRIVATE nam_a2_helion_a7)
    if(UNIX)
        target_link_libraries(nam_a2_helion_accuracy PRIVATE m)
    endif()
    set_target_properties(nam_a2_helion_accuracy PROPERTIES
        C_STANDARD 99
        LINKER_LANGUAGE CXX)

    add_executable(nam_a2_helion_tests
        test/helion_a7_tests.cpp
        "${HELION_A7_ROOT}/reference/a2_reference.c"
        "${HELION_A7_ROOT}/test/accuracy/a2_reference_f32.c")
    target_include_directories(nam_a2_helion_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${HELION_A7_ROOT}/reference"
        "${HELION_A7_ROOT}/test/accuracy")
    target_link_libraries(nam_a2_helion_tests PRIVATE nam_a2_helion_a7)
    if(UNIX)
        target_link_libraries(nam_a2_helion_tests PRIVATE m)
    endif()
    target_compile_definitions(nam_a2_helion_tests PRIVATE
        NAM_A2_HELION_TEST_ROOT="${HELION_A7_ROOT}")
    set_target_properties(nam_a2_helion_tests PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON)

    file(GLOB HELION_A7_CAPTURES
        "${HELION_A7_ROOT}/test/captures/*.namb"
        "${HELION_A7_ROOT}/weights/*.namb")
    add_test(NAME helion_a7_tests COMMAND nam_a2_helion_tests)
    # Full upstream accuracy check-all (20 captures x block sizes 1..64) is
    # intentionally opt-in: on the host scalar path it takes hours.
    if(NAM_A2_HELION_A7_FULL_ACCURACY_TEST)
        add_test(NAME helion_a7_accuracy
            COMMAND nam_a2_helion_accuracy
                    "${HELION_A7_ROOT}/test/golden_input.raw"
                    ${HELION_A7_CAPTURES})
    endif()
endif()
