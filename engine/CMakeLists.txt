cmake_minimum_required(VERSION 3.16)
project(parallel_warehouse_engine LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenMP COMPONENTS C)
find_package(MPI COMPONENTS C)

function(configure_engine_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4)
        target_compile_definitions(${target_name} PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra)
    endif()

    if(UNIX)
        target_link_libraries(${target_name} PRIVATE m)
    endif()
endfunction()

# 1. Serial engine
add_executable(engine_serial engine.c kernels.c)
configure_engine_target(engine_serial)

# 2. OpenMP engine
if(OpenMP_C_FOUND)
    add_executable(engine_omp engine.c kernels.c)
    configure_engine_target(engine_omp)
    target_link_libraries(engine_omp PRIVATE OpenMP::OpenMP_C)
else()
    message(WARNING "OpenMP C not found; skipping engine_omp target")
endif()

# 3. MPI (+ optional OpenMP) engine
if(MPI_C_FOUND)
    add_executable(engine_mpi engine.c kernels.c)
    configure_engine_target(engine_mpi)
    target_compile_definitions(engine_mpi PRIVATE USE_MPI)
    target_link_libraries(engine_mpi PRIVATE MPI::MPI_C)
    if(OpenMP_C_FOUND)
        target_link_libraries(engine_mpi PRIVATE OpenMP::OpenMP_C)
    endif()
else()
    message(STATUS "MPI C not found; skipping engine_mpi target")
endif()

# 4. Kernel benchmark & self-test binary
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench_kernels.c")
    add_executable(bench_kernels bench_kernels.c kernels.c)
    configure_engine_target(bench_kernels)
    if(OpenMP_C_FOUND)
        target_link_libraries(bench_kernels PRIVATE OpenMP::OpenMP_C)
    endif()
endif()
