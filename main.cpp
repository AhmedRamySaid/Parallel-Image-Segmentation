#include <cstdio>
#include <cstring>
#include <chrono>
#include <string>
#include <mpi.h>
#include "include/image_io.h"
#include "include/kmeans_common.h"

enum class Mode { Sequential, OpenMP, MPI };

static bool parse_mode(const char* s, Mode& m) {
    if (!strcmp(s, "seq"))  { m = Mode::Sequential; return true; }
    if (!strcmp(s, "omp"))  { m = Mode::OpenMP;     return true; }
    if (!strcmp(s, "mpi"))  { m = Mode::MPI;        return true; }
    return false;
}

static const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Sequential: return "seq";
        case Mode::OpenMP:     return "omp";
        default:               return "mpi";
    }
}

static KMeansResult run(Mode m, const uint8_t* img, int n, const KMeansParams& p) {
    switch (m) {
        case Mode::Sequential: return sequential::run_kmeans(img, n, p);
        case Mode::OpenMP:     return openmp_kmeans::run_kmeans(img, n, p);
        default:               return mpi_kmeans::run_kmeans(img, n, p);  // img is null on non-root
    }
}

int main(int argc, char** argv) {
    // Usage: prog [seq|omp|mpi] [input] [output] [K]
    Mode mode = Mode::MPI;
    if (argc > 1 && !parse_mode(argv[1], mode)) {
        fprintf(stderr, "Usage: %s [seq|omp|mpi] [input] [output] [K]\n", argv[0]);
        return 1;
    }
    std::string in_path  = (argc > 2) ? argv[2] : "data/input/car.jpg";
    std::string out_path = (argc > 3) ? argv[3]
                         : std::string("data/output/car_") + mode_name(mode) + ".png";
    int K = (argc > 4) ? atoi(argv[4]) : 3;

    int rank = 0, size = 1;
    if (mode == Mode::MPI) {
        MPI_Init(&argc, &argv);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
    }

    // Only rank 0 loads the image
    uint8_t* image = nullptr;
    int info[3] = {0, 0, 0};  // width, height, ok flag
    if (rank == 0) {
        image = input_image(&info[0], &info[1], in_path.c_str());
        info[2] = image ? 1 : 0;
    }
    if (mode == Mode::MPI) MPI_Bcast(info, 3, MPI_INT, 0, MPI_COMM_WORLD);

    if (!info[2]) {  // every rank bails out together
        if (mode == Mode::MPI) MPI_Finalize();
        return 1;
    }
    int width = info[0], height = info[1];
    int num_pixels = width * height;
    KMeansParams params{K, 100, 0.001};

    // Sync so the timing is comparable across ranks
    if (mode == Mode::MPI) MPI_Barrier(MPI_COMM_WORLD);
    auto start = std::chrono::high_resolution_clock::now();

    KMeansResult result = run(mode, image, num_pixels, params);
    if (rank == 0) apply_segmentation(image, num_pixels, result.centroids);

    if (mode == Mode::MPI) MPI_Barrier(MPI_COMM_WORLD);
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

    int rc = 0;
    if (rank == 0) {
        printf("=== 1D K-Means (%s%s) ===\n", mode_name(mode),
               mode == Mode::MPI ? (" x" + std::to_string(size)).c_str() : "");
        printf("Image:      %s (%dx%d = %d pixels)\n", in_path.c_str(), width, height, num_pixels);
        printf("Clusters K: %d\n", K);
        printf("Iterations: %d\n", result.iterations);
        printf("Centroids:  ");
        for (int c = 0; c < K; ++c)
            printf("%.2f%s", result.centroids[c], (c + 1 < K) ? ", " : "\n");
        printf("Exec Time:  %.3f ms\n", elapsed_ms);

        if (create_image(image, width, height, out_path.c_str()))
            printf("Saved output to: %s\n", out_path.c_str());
        else
            rc = 1;
        free_image(image);
    }

    if (mode == Mode::MPI) MPI_Finalize();
    return rc;
}