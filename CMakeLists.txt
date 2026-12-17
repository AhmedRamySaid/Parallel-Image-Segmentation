cmake_minimum_required(VERSION 3.29)
project(Parallel_Image_Segmentation)

set(CMAKE_CXX_STANDARD 20)

add_executable(Parallel_Image_Segmentation main.cpp
        third_party/stb/stb_image.h
        third_party/stb/stb_image_write.h
        src/common/image_io.cpp
        include/image_io.h
        include/kmeans_common.h
        src/openmp/openmp.cpp
        src/sequential/sequential.cpp
        src/common/kmeans_common.cpp
)

find_package(MPI QUIET COMPONENTS CXX)
if(MPI_CXX_FOUND)
    add_executable(mpi_test
            src/mpi/mpi_main.cpp
            src/mpi/mpi.cpp
            src/common/image_io.cpp
            src/common/kmeans_common.cpp
    )
    target_link_libraries(mpi_test PRIVATE MPI::MPI_CXX)
else()
    message(STATUS "MPI C++ support unavailable, skipping mpi_test")
endif()
