cmake_minimum_required(VERSION 3.16)

project(ember VERSION 0.1.0 LANGUAGES C)

# Standalone defaults
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_ember_is_top_level ON)
else()
    set(_ember_is_top_level OFF)
endif()

option(EMBER_BUILD_TESTS "Build and register Ember player unit tests" ${_ember_is_top_level})
option(EMBER_JIT_ENABLE "Enable native EIR JIT on supported platforms (OFF uses the portable C interpreter)" ON)
option(EMBER_ASAN "Enable AddressSanitizer on Ember targets (GCC/Clang)" OFF)
option(EMBER_BUILD_A64_HELPERS "Always build AArch64 JIT helper library (for cross-ISA testing)" OFF)

get_property(_ember_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(_ember_is_top_level AND NOT _ember_multi_config AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Build type" FORCE)
endif()

# Architecture & JIT selection
set(EMBER_ARCH_A64 FALSE)
set(EMBER_ARCH_X64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    set(EMBER_ARCH_A64 TRUE)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set(EMBER_ARCH_X64 TRUE)
endif()

# Native JIT targets System V AMD64 and AAPCS64 (Unix). Windows and other
# architectures automatically use the portable C reference interpreter.
set(_ember_jit_active OFF)
if(EMBER_JIT_ENABLE AND NOT WIN32 AND (EMBER_ARCH_X64 OR EMBER_ARCH_A64))
    set(_ember_jit_active ON)
endif()

if(_ember_jit_active AND EMBER_ARCH_A64)
    message(STATUS "Ember EIR backend: AArch64 native JIT + C interpreter")
elseif(_ember_jit_active AND EMBER_ARCH_X64)
    message(STATUS "Ember EIR backend: x86-64 native JIT + C interpreter")
else()
    message(STATUS "Ember EIR backend: portable C reference interpreter (JIT disabled)")
endif()

# Vendored minimal zstd decompressor (zero external dependencies)
add_subdirectory(external/zstd)

# Internal warning & ASAN interface targets
add_library(ember_player_warnings INTERFACE)
if(MSVC)
    target_compile_options(ember_player_warnings INTERFACE /W3 /wd4244 /wd4267)
    target_compile_definitions(ember_player_warnings INTERFACE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(ember_player_warnings INTERFACE -Wall -Wextra)
endif()

if(EMBER_ASAN AND NOT TARGET ember_asan)
    if(NOT CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        message(FATAL_ERROR "EMBER_ASAN=ON requires GCC or Clang")
    endif()
    add_library(ember_asan INTERFACE)
    target_compile_options(ember_asan INTERFACE -fsanitize=address -fno-omit-frame-pointer)
    target_link_options(ember_asan INTERFACE -fsanitize=address)
endif()

# Platform libraries
set(_ember_sys_libs "")
if(NOT WIN32)
    find_package(Threads REQUIRED)
    list(APPEND _ember_sys_libs Threads::Threads m)
endif()

# Helper: build a static library with C11, PIC, warnings, and optional *_asan variant
function(ember_player_add_lib name)
    cmake_parse_arguments(LIB "ASAN_VARIANT" "" "PUBLIC_INCLUDES;PRIVATE_INCLUDES;PUBLIC_LIBS;PRIVATE_LIBS;COMPILE_DEFS;COMPILE_OPTS;SOURCES" ${ARGN})
    set(_variants "base")
    if(EMBER_ASAN AND LIB_ASAN_VARIANT)
        list(APPEND _variants "asan")
    endif()
    foreach(_variant IN LISTS _variants)
        if(_variant STREQUAL "asan")
            set(_tgt "${name}_asan")
            set(_pub "")
            foreach(_l IN LISTS LIB_PUBLIC_LIBS)
                if(TARGET ${_l}_asan)
                    list(APPEND _pub ${_l}_asan)
                else()
                    list(APPEND _pub ${_l})
                endif()
            endforeach()
            set(_priv "")
            foreach(_l IN LISTS LIB_PRIVATE_LIBS)
                if(TARGET ${_l}_asan)
                    list(APPEND _priv ${_l}_asan)
                else()
                    list(APPEND _priv ${_l})
                endif()
            endforeach()
            list(APPEND _priv ember_asan)
        else()
            set(_tgt "${name}")
            set(_pub "${LIB_PUBLIC_LIBS}")
            set(_priv "${LIB_PRIVATE_LIBS}")
        endif()

        add_library(${_tgt} STATIC ${LIB_SOURCES})
        target_compile_features(${_tgt} PUBLIC c_std_11)
        set_target_properties(${_tgt} PROPERTIES POSITION_INDEPENDENT_CODE ON)
        if(MSVC)
            target_compile_options(${_tgt} PRIVATE /Zc:__STDC__)
        endif()
        if(LIB_PUBLIC_INCLUDES)
            target_include_directories(${_tgt} PUBLIC ${LIB_PUBLIC_INCLUDES})
        endif()
        if(LIB_PRIVATE_INCLUDES)
            target_include_directories(${_tgt} PRIVATE ${LIB_PRIVATE_INCLUDES})
        endif()
        if(LIB_COMPILE_DEFS)
            target_compile_definitions(${_tgt} PRIVATE ${LIB_COMPILE_DEFS})
        endif()
        if(LIB_COMPILE_OPTS)
            target_compile_options(${_tgt} PRIVATE ${LIB_COMPILE_OPTS})
        endif()
        target_link_libraries(${_tgt}
            PUBLIC ${_pub}
            PRIVATE ${_priv} ember_player_warnings
        )
    endforeach()
endfunction()

set(_ember_pub_inc
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
set(_ember_src_inc ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(_ember_eir_inc ${CMAKE_CURRENT_SOURCE_DIR}/src/eir)

set(_ember_jit_defs "")
if(NOT _ember_jit_active)
    list(APPEND _ember_jit_defs EMBER_JIT_ENABLE=0)
endif()

set(_ember_math_opts "")
if(NOT MSVC)
    list(APPEND _ember_math_opts -fno-builtin-fmod -ffp-contract=off)
endif()

# ---- Core pure-C runtime libraries -------------------------------------------

ember_player_add_lib(ember_log
    ASAN_VARIANT
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    SOURCES src/ember_log.c
)

ember_player_add_lib(ember_thread
    ASAN_VARIANT
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    PRIVATE_LIBS ${_ember_sys_libs}
    SOURCES src/ember_thread.c
)

ember_player_add_lib(ember_gsm
    ASAN_VARIANT
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    SOURCES src/ember_gsm.c
)

ember_player_add_lib(ember_pulsejet
    ASAN_VARIANT
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    PRIVATE_LIBS ${_ember_sys_libs}
    COMPILE_OPTS ${_ember_math_opts}
    SOURCES src/ember_pulsejet.c
)

ember_player_add_lib(ember_reader
    ASAN_VARIANT
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    PRIVATE_LIBS ember_log ember_zstd_decompress
    SOURCES src/ember_reader.c
)

ember_player_add_lib(ember_eir_validate
    ASAN_VARIANT
    PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    PRIVATE_LIBS ember_zstd_decompress
    SOURCES
        src/eir/ember_eir_cost.c
        src/eir/ember_eir_validate.c
        src/eir/ember_eir_validate_cfg.c
        src/eir/ember_eir_validate_val.c
        src/eir/ember_eir_validate_decode.c
        src/eir/ember_eir_wire_hdr.c
        src/eir/ember_eir_wire_unpack.c
)

ember_player_add_lib(ember_eir_mem
    ASAN_VARIANT
    PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
    SOURCES src/eir/ember_eir_mem.c
)

ember_player_add_lib(ember_eir_interp
    ASAN_VARIANT
    PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    PUBLIC_LIBS ember_eir_validate ember_eir_mem ember_gsm ember_pulsejet ${_ember_sys_libs}
    COMPILE_OPTS ${_ember_math_opts}
    SOURCES
        src/eir/ember_eir_interp.c
        src/eir/ember_eir_interp_math.c
        src/eir/ember_eir_interp_call.c
        src/eir/ember_eir_interp_ops.c
)

set(_ember_player_backend_libs ember_eir_interp)

if(_ember_jit_active OR EMBER_BUILD_A64_HELPERS)
    if(NOT MSVC)
        set_source_files_properties(src/eir/ember_eir_jit_rt.c PROPERTIES
            COMPILE_OPTIONS "-fno-builtin-fmod;-ffp-contract=off")
    endif()
    ember_player_add_lib(ember_eir_jit_rt
        PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
        PRIVATE_INCLUDES ${_ember_src_inc}
        PUBLIC_LIBS ember_eir_validate ember_eir_mem ember_gsm ember_pulsejet ember_thread ${_ember_sys_libs}
        SOURCES
            src/eir/ember_eir_jit_rt.c
            src/eir/ember_eir_jit_liveness.c
            src/eir/ember_eir_jit_ipra.c
            src/eir/ember_eir_jit_cfg.c
            src/eir/ember_eir_jit_licm.c
            src/eir/ember_eir_jit_regalloc.c
            src/eir/ember_eir_jit_regalloc_scan.c
            src/eir/ember_eir_jit_sched.c
            src/eir/ember_eir_jit_parallel.c
    )
endif()

if(EMBER_BUILD_A64_HELPERS OR (_ember_jit_active AND EMBER_ARCH_A64))
    ember_player_add_lib(ember_eir_jit_a64_helpers
        PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
        SOURCES
            src/eir/ember_eir_jit_a64_slots.c
            src/eir/ember_eir_jit_a64_cmp.c
            src/eir/ember_eir_jit_a64_scalar.c
            src/eir/ember_eir_jit_a64_cast.c
            src/eir/ember_eir_jit_a64_vec.c
            src/eir/ember_eir_jit_a64_lane.c
            src/eir/ember_eir_jit_a64_mem_ctrl.c
            src/eir/ember_eir_jit_a64_call.c
            src/eir/ember_eir_jit_a64_math.c
    )
endif()

if(_ember_jit_active)
    if(EMBER_ARCH_A64)
        ember_player_add_lib(ember_eir_jit
            PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
            PUBLIC_LIBS ember_eir_jit_a64_helpers ember_eir_jit_rt
            SOURCES src/eir/ember_eir_jit_a64.c
        )
    elseif(EMBER_ARCH_X64)
        ember_player_add_lib(ember_eir_jit
            PUBLIC_INCLUDES ${_ember_pub_inc} ${_ember_eir_inc}
            PUBLIC_LIBS ember_eir_jit_rt
            SOURCES
                src/eir/ember_eir_jit_x64.c
                src/eir/ember_eir_jit_x64_slots.c
                src/eir/ember_eir_jit_x64_cmp.c
                src/eir/ember_eir_jit_x64_scalar.c
                src/eir/ember_eir_jit_x64_cast.c
                src/eir/ember_eir_jit_x64_vec.c
                src/eir/ember_eir_jit_x64_lane.c
                src/eir/ember_eir_jit_x64_mem_ctrl.c
                src/eir/ember_eir_jit_x64_call.c
                src/eir/ember_eir_jit_x64_math.c
                src/eir/ember_eir_jit_x64_stubs.c
        )
    endif()
    list(APPEND _ember_player_backend_libs ember_eir_jit)
endif()

ember_player_add_lib(ember_player_support
    ASAN_VARIANT
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc}
    PUBLIC_LIBS ember_log ember_thread
    SOURCES
        src/ember_player_validate.c
        src/ember_gmdls.c
)

ember_player_add_lib(ember_player_eir
    PUBLIC_INCLUDES ${_ember_pub_inc}
    PRIVATE_INCLUDES ${_ember_src_inc} ${_ember_eir_inc}
    PRIVATE_LIBS ember_player_support ${_ember_player_backend_libs} ${_ember_sys_libs}
    COMPILE_DEFS ${_ember_jit_defs}
    SOURCES
        src/ember_bench.c
        src/ember_player_eir.c
        src/ember_player_ring.c
        src/ember_player_seek.c
        src/ember_player_backend.c
)

# Public umbrella target for downstream consumers: `target_link_libraries(app PRIVATE ember::ember)`
add_library(ember INTERFACE)
add_library(ember::ember ALIAS ember)
target_include_directories(ember INTERFACE ${_ember_pub_inc})
target_link_libraries(ember INTERFACE ember_player_eir ember_reader)

# ---- Unit tests (self-contained, zero LLVM/Capstone/system deps) -------------

if(EMBER_BUILD_TESTS)
    enable_testing()

    function(ember_unit_test name)
        cmake_parse_arguments(T "" "" "SOURCES;LIBS;ARGS" ${ARGN})
        if(NOT T_SOURCES)
            set(T_SOURCES tests/${name}.c)
        endif()
        add_executable(${name} ${T_SOURCES})
        target_compile_features(${name} PRIVATE c_std_11)
        target_include_directories(${name} PRIVATE ${_ember_pub_inc} ${_ember_src_inc} ${_ember_eir_inc} tests)
        if(EMBER_ASAN)
            set(_mapped "")
            foreach(_l IN LISTS T_LIBS)
                if(TARGET ${_l}_asan)
                    list(APPEND _mapped ${_l}_asan)
                else()
                    list(APPEND _mapped ${_l})
                endif()
            endforeach()
            target_link_libraries(${name} PRIVATE ${_mapped} ember_player_warnings ember_asan)
        else()
            target_link_libraries(${name} PRIVATE ${T_LIBS} ember_player_warnings)
        endif()
        add_test(NAME ${name} COMMAND ${name} ${T_ARGS})
    endfunction()

    ember_unit_test(test_gsm_decode LIBS ember_gsm)
    ember_unit_test(test_pulsejet_decode LIBS ember_pulsejet)
    ember_unit_test(test_eir_decode
        SOURCES tests/test_eir_decode.c tests/test_eir_decode_ext.c
        LIBS ember_eir_validate
    )
    ember_unit_test(test_eir_fuzz
        LIBS ember_eir_validate
        ARGS ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/eir_fuzz_seed.eir
    )
    ember_unit_test(test_eir_interp
        SOURCES tests/test_eir_interp.c tests/test_eir_interp_ext.c
        LIBS ember_eir_interp
    )
    ember_unit_test(test_ember_player_api LIBS ember::ember)
    ember_unit_test(test_ember_bench_thread LIBS ember::ember ember_eir_interp)
    if(NOT _ember_jit_active)
        target_compile_definitions(test_ember_bench_thread PRIVATE EMBER_JIT_ENABLE=0)
    endif()
    if(NOT WIN32)
        ember_unit_test(test_eir_jit_a64_encode LIBS "")
    endif()

    if(_ember_jit_active AND EMBER_ARCH_X64)
        ember_unit_test(test_eir_jit_x64 LIBS ember_eir_jit ember_eir_interp)
        if(_ember_math_opts)
            target_compile_options(test_eir_jit_x64 PRIVATE ${_ember_math_opts})
        endif()
    endif()

    if(EMBER_ASAN)
        # Guard-band tests intentionally fork a child that writes to PROT_NONE
        # memory and assert SIGSEGV; tell ASAN not to hijack SEGV into exit(1).
        set_tests_properties(test_eir_interp PROPERTIES ENVIRONMENT "ASAN_OPTIONS=handle_segv=0")
        if(TARGET test_eir_jit_x64)
            set_tests_properties(test_eir_jit_x64 PROPERTIES ENVIRONMENT "ASAN_OPTIONS=handle_segv=0")
        endif()
    endif()

    # Verify all public headers compile cleanly under C++
    enable_language(CXX)
    add_executable(test_cpp_headers tests/test_cpp_headers.cpp)
    target_compile_features(test_cpp_headers PRIVATE cxx_std_17)
    target_link_libraries(test_cpp_headers PRIVATE ember::ember)
    add_test(NAME test_cpp_headers COMMAND test_cpp_headers)
endif()
