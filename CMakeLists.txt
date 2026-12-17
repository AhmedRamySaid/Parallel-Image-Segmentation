cmake_minimum_required(VERSION 3.29)
project(Parallel_Image_Segmentation)

set(CMAKE_CXX_STANDARD 20)

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_executable(Parallel_Image_Segmentation main.cpp
        third_party/stb/stb_image.h
        third_party/stb/stb_image_write.h
        src/common/image_io.cpp
        include/image_io.h
        include/kmeans_common.h
        src/mpi/mpi.cpp
        src/openmp/openmp.cpp
        src/sequential/sequential.cpp
        src/common/kmeans_common.cpp
)

target_link_libraries(Parallel_Image_Segmentation PRIVATE OpenMP::OpenMP_CXX)
