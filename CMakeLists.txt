# NAM A2 Engine, for a project that builds with CMake:
#
#   add_subdirectory(nam-a2-engine)
#   target_link_libraries(firmware PRIVATE nam_a2::engine nam_a2::namb)   # an engine and the .namb reader
#   target_link_libraries(plugin   PRIVATE nam_a2::nam_core)              # an engine as a NeuralAmpModelerCore DSP
#
# NAM_A2_ENGINE chooses the engine, by its directory under engines/ (default: simd).
# The accuracy test and the benchmarks have their own Makefiles.
cmake_minimum_required(VERSION 3.15)
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" NAM_A2_VERSION LIMIT_COUNT 1)
project(nam_a2_engine VERSION ${NAM_A2_VERSION} LANGUAGES C)

set(NAM_A2_ENGINE "simd" CACHE STRING "The engine to build: a directory under engines/")
set(NAM_A2_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/engines/${NAM_A2_ENGINE}")
if(NOT EXISTS "${NAM_A2_ENGINE_DIR}/a2lite/nam_a2lite.c")
	message(FATAL_ERROR "NAM_A2_ENGINE: there is no engine '${NAM_A2_ENGINE}' in engines/")
endif()

# The engine: A2-Lite and A2-Full, in C.
add_library(nam_a2_engine STATIC
	"${NAM_A2_ENGINE_DIR}/a2lite/nam_a2lite.c"
	"${NAM_A2_ENGINE_DIR}/a2full/nam_a2full.c")
target_include_directories(nam_a2_engine PUBLIC "${NAM_A2_ENGINE_DIR}/a2lite" "${NAM_A2_ENGINE_DIR}/a2full")
set_target_properties(nam_a2_engine PROPERTIES C_STANDARD 99 POSITION_INDEPENDENT_CODE ON)
if(UNIX)
	target_link_libraries(nam_a2_engine PUBLIC m)
endif()
add_library(nam_a2::engine ALIAS nam_a2_engine)

# The .namb reader.
add_library(nam_a2_namb STATIC "${CMAKE_CURRENT_SOURCE_DIR}/namb/namb_reader.c")
target_include_directories(nam_a2_namb PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/namb")
set_target_properties(nam_a2_namb PROPERTIES C_STANDARD 99 POSITION_INDEPENDENT_CODE ON)
add_library(nam_a2::namb ALIAS nam_a2_namb)

# The engine as a NeuralAmpModelerCore DSP. Its source is compiled in the
# target that links this, with that target's NeuralAmpModelerCore headers and
# settings (NAM_SAMPLE_FLOAT among them).
add_library(nam_a2_nam_core INTERFACE)
target_sources(nam_a2_nam_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/adapters/nam-core/a2_engine_dsp.cpp")
target_include_directories(nam_a2_nam_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/adapters/nam-core")
target_link_libraries(nam_a2_nam_core INTERFACE nam_a2_engine)
add_library(nam_a2::nam_core ALIAS nam_a2_nam_core)

# Optional isolated extension backend (Helion A7 ARMv7/NEON/INT16/pipeline).
# Off by default so the official engines, targets and API stay unchanged.
option(NAM_A2_HELION_A7 "Build the Helion A7 extension backend under extensions/helion-a7" OFF)
if(NAM_A2_HELION_A7)
	enable_language(CXX)
	enable_testing()
	add_subdirectory(extensions/helion-a7)
endif()
