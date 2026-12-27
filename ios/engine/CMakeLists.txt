cmake_minimum_required(VERSION 3.24)
project(recavsr_metal LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD 20)

add_library(recavsr_metal STATIC
    src/metal_engine.mm
    src/manifest_loader.mm
    src/recavsr_pipeline.mm
)

target_compile_options(recavsr_metal PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
)

target_include_directories(recavsr_metal
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(recavsr_metal
    PUBLIC
        "-framework Foundation"
        "-framework Metal"
)

# Compile Metal shaders into a metallib when MetalToolchain is installed;
# otherwise fall back to copying the .metal sources for runtime compilation.
set(METAL_SRCS
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/quant_dequant.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/recavsr_ops.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/attention.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/simd_gemm.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/full_layers.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/flash_decoder.metal"
)
set(METAL_LIB "${CMAKE_CURRENT_BINARY_DIR}/recavsr_kernels.metallib")

execute_process(
    COMMAND xcrun -sdk macosx metal -v
    RESULT_VARIABLE METAL_TOOL_RC
    OUTPUT_QUIET ERROR_QUIET
)

if(METAL_TOOL_RC EQUAL 0)
    set(METAL_AIRS "")
    foreach(SRC ${METAL_SRCS})
        get_filename_component(BASE ${SRC} NAME_WE)
        set(AIR "${CMAKE_CURRENT_BINARY_DIR}/${BASE}.air")
        add_custom_command(
            OUTPUT ${AIR}
            COMMAND xcrun -sdk macosx metal -c ${SRC} -o ${AIR}
            DEPENDS ${SRC}
            COMMENT "Compiling Metal shader ${BASE}.metal"
        )
        list(APPEND METAL_AIRS ${AIR})
    endforeach()
    add_custom_command(
        OUTPUT ${METAL_LIB}
        COMMAND xcrun -sdk macosx metallib ${METAL_AIRS} -o ${METAL_LIB}
        DEPENDS ${METAL_AIRS}
        COMMENT "Linking recavsr_kernels.metallib"
    )
    add_custom_target(recavsr_shaders ALL DEPENDS ${METAL_LIB})
else()
    message(STATUS "MetalToolchain CLI unavailable; falling back to runtime .metal compilation")
    add_custom_target(recavsr_shaders ALL
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${METAL_SRCS} "${CMAKE_CURRENT_BINARY_DIR}/"
        DEPENDS ${METAL_SRCS}
    )
endif()

add_executable(recavsr_metal_smoke src/smoke_cli.cpp)
target_link_libraries(recavsr_metal_smoke PRIVATE recavsr_metal)
add_dependencies(recavsr_metal_smoke recavsr_shaders)

add_executable(recavsr_pkg_verify src/pkg_verify.cpp)
target_include_directories(recavsr_pkg_verify PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(recavsr_real_smoke src/real_pkg_smoke.mm)
target_include_directories(recavsr_real_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(recavsr_real_smoke PRIVATE recavsr_metal)
add_dependencies(recavsr_real_smoke recavsr_shaders)

add_executable(recavsr_pipeline_bench src/pipeline_bench.cpp)
target_link_libraries(recavsr_pipeline_bench PRIVATE recavsr_metal)
add_dependencies(recavsr_pipeline_bench recavsr_shaders)

add_executable(recavsr_fdec_smoke src/fdec_smoke.mm)
target_include_directories(recavsr_fdec_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(recavsr_fdec_smoke PRIVATE recavsr_metal)
add_dependencies(recavsr_fdec_smoke recavsr_shaders)

add_executable(recavsr_e2e_cli src/e2e_cli.mm)
target_include_directories(recavsr_e2e_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(recavsr_e2e_cli PRIVATE recavsr_metal "-framework CoreGraphics" "-framework ImageIO" "-framework UniformTypeIdentifiers")
add_dependencies(recavsr_e2e_cli recavsr_shaders)

add_executable(recavsr_fdec_golden src/fdec_golden_cli.mm)
target_include_directories(recavsr_fdec_golden PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(recavsr_fdec_golden PRIVATE recavsr_metal "-framework CoreGraphics" "-framework ImageIO" "-framework UniformTypeIdentifiers")
add_dependencies(recavsr_fdec_golden recavsr_shaders)

add_executable(recavsr_e2e_full src/recavsr_e2e_full.mm)
target_include_directories(recavsr_e2e_full PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(recavsr_e2e_full PRIVATE recavsr_metal "-framework CoreGraphics" "-framework ImageIO" "-framework UniformTypeIdentifiers")
add_dependencies(recavsr_e2e_full recavsr_shaders)
