add_library(ember_zstd_decompress STATIC
    common/debug.c
    common/entropy_common.c
    common/error_private.c
    common/fse_decompress.c
    common/pool.c
    common/threading.c
    common/xxhash.c
    common/zstd_common.c
    decompress/huf_decompress.c
    decompress/zstd_ddict.c
    decompress/zstd_decompress.c
    decompress/zstd_decompress_block.c
)

target_include_directories(ember_zstd_decompress SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_definitions(ember_zstd_decompress PRIVATE ZSTD_DISABLE_ASM)
set_target_properties(ember_zstd_decompress PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    target_compile_definitions(ember_zstd_decompress PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(ember_zstd_decompress PRIVATE /W0)
else()
    target_compile_options(ember_zstd_decompress PRIVATE -w)
endif()
