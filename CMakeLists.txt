cmake_minimum_required(VERSION 3.14)   # 3.14 added FindSQLite3
project(stacked_gpt C)

# The finished programs go to bin/ in the project root, not inside build/ (build/ can be deleted and rebuilt freely).
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Default to an optimized build (-O3). Override with -DCMAKE_BUILD_TYPE=Debug.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(USE_NATIVE "Optimize for this CPU (-march=native). Turn OFF for a portable binary." ON)
option(USE_DB "Text database support (SQLite + zstd). Needs libsqlite3-dev and libzstd-dev." OFF)

include(CheckCCompilerFlag)
find_package(OpenMP)
find_library(MATH_LIB m)

# Database support (SQLite + zstd) is OFF by default. Configure with -DUSE_DB=ON to get the TUI database (/save to the DB,
# /ingest) and the fact table (facts.c: /fact, --fact, --facts). Needs libsqlite3-dev and libzstd-dev.
set(DB_ENABLED OFF)
if(USE_DB)
  find_package(SQLite3)
  find_path(ZSTD_INCLUDE_DIR zstd.h)
  find_library(ZSTD_LIBRARY zstd)
  if(SQLite3_FOUND AND ZSTD_INCLUDE_DIR AND ZSTD_LIBRARY)
    set(DB_ENABLED ON)
  else()
    message(WARNING "USE_DB=ON but SQLite3 or zstd was not found: building without database support.")
  endif()
endif()
# option(USE_NATIVE "Optimize for this CPU (-march=native). Turn OFF for a portable binary." ON) -- Keep -march=native for native optimizations

if(NOT OpenMP_C_FOUND)
  message(WARNING "OpenMP not found: it will build, but train on a single core.")
endif()

# Apply the same settings to every target.
# Force FP32 training for stacked_gpt (no USE_DOUBLE, real = float by default)
# For self-test: USE_DOUBLE enables double precision for gradient verification

function(setup_target tgt with_db)
  target_compile_options(${tgt} PRIVATE -Wall -Wextra)
  if(USE_NATIVE)
    check_c_compiler_flag(-march=native HAVE_MARCH_NATIVE)
    if(HAVE_MARCH_NATIVE)
      target_compile_options(${tgt} PRIVATE -march=native)
    endif()
  endif()
  if(OpenMP_C_FOUND)
    target_link_libraries(${tgt} PRIVATE OpenMP::OpenMP_C)   # multi-core training
  else()
    target_compile_options(${tgt} PRIVATE -Wno-unknown-pragmas)
  endif()
  if(MATH_LIB)
    target_link_libraries(${tgt} PRIVATE ${MATH_LIB})
  endif()
  if(with_db AND DB_ENABLED)
    target_compile_definitions(${tgt} PRIVATE HAVE_DB)
    target_include_directories(${tgt} PRIVATE ${ZSTD_INCLUDE_DIR})
    target_link_libraries(${tgt} PRIVATE SQLite::SQLite3 ${ZSTD_LIBRARY})
  endif()
endfunction()

# One source file per task (see src/sgpt.h for the shared declarations).
set(SGPT_SOURCES
  src/rng.c src/tokenizer.c src/model.c src/sparse_attention.c src/activations.c
  src/kernels_forward.c src/kernels_backward.c src/acts_memory.c src/forward_backward.c
  src/optimizer.c src/lora.c src/distill.c src/facts.c src/stacking.c src/data.c src/model_io.c src/database.c src/save_load.c
  src/kv_generate.c src/doc2txt.c src/childes.c src/train.c src/analyze.c src/selftest.c src/tui.c src/main.c)

# Main program (float precision).
add_executable(stacked_gpt ${SGPT_SOURCES})
setup_target(stacked_gpt ON)

# Self-test build (double precision, so gradient checks are tight). No database needed.
add_executable(stacked_gpt_selftest ${SGPT_SOURCES})
target_compile_definitions(stacked_gpt_selftest PRIVATE USE_DOUBLE)
setup_target(stacked_gpt_selftest OFF)

enable_testing()
add_test(NAME selftest COMMAND stacked_gpt_selftest --selftest)

install(TARGETS stacked_gpt DESTINATION bin)
