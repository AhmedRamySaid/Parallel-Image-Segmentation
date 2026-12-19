cmake_minimum_required(VERSION 3.29)
project(Parallel_Image_Segmentation)

set(CMAKE_CXX_STANDARD 20)

find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)

set(KMEANS_SOURCES
        src/common/image_io.cpp
        src/common/kmeans_common.cpp
        src/sequential/sequential.cpp
        src/openmp/openmp.cpp
        src/mpi/mpi.cpp
)

add_executable(Parallel_Image_Segmentation main.cpp ${KMEANS_SOURCES})
add_executable(bench tests/bench.cpp ${KMEANS_SOURCES})

foreach(t Parallel_Image_Segmentation bench)
    target_include_directories(${t} PRIVATE include third_party/stb)
    target_link_libraries(${t} PRIVATE OpenMP::OpenMP_CXX MPI::MPI_CXX)
endforeach()