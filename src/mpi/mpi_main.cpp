#include "../../include/image_io.h"
#include "../../include/kmeans_common.h"
#include <mpi.h>
#include <algorithm>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const char* input = argc > 1 ? argv[1] : "data/input/car.jpg";
    const char* output = argc > 2 ? argv[2] : "data/output/car_mpi.png";
    int width = 0, height = 0, K = 3, n = 0;
    uint8_t* image = nullptr;
    if (rank == 0) {
        if (argc == 4) {
            const char* end = argv[3] + std::strlen(argv[3]);
            auto parsed = std::from_chars(argv[3], end, K);
            if (parsed.ec != std::errc{} || parsed.ptr != end) K = 0;
        }
        if (argc > 4 || K < 1 || K > 256) {
            std::fprintf(stderr, "Usage: mpi_test [input [output.png [K (1-256)]]]\n");
        } else {
            image = input_image(&width, &height, input);
            if (image && width > 0 && height > 0 && width <= INT_MAX / height) {
                n = width * height;
            } else if (image) {
                std::fprintf(stderr, "Unsupported image dimensions\n");
                free_image(image);
            }
        }
    }

    // A zero length tells every rank to exit together if loading failed.
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (n == 0) {
        MPI_Finalize();
        return 1;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    MPI_Bcast(&K, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Give the first n % size ranks one extra pixel each.
    std::vector<int> counts(size), offsets(size);
    for (int r = 0; r < size; ++r) {
        counts[r] = n / size + (r < n % size);
        offsets[r] = r * (n / size) + std::min(r, n % size);
    }
    int local_n = counts[rank];
    std::vector<uint8_t> local(std::max(1, local_n));
    double t_scatter = MPI_Wtime();
    MPI_Scatterv(image, counts.data(), offsets.data(), MPI_UNSIGNED_CHAR,
                 local.data(), local_n, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    t_scatter = MPI_Wtime() - t_scatter;

    double t_compute = MPI_Wtime();
    auto result = mpi_kmeans::run_kmeans(local.data(), local_n, {K, 100, 0.001});
    apply_segmentation(local.data(), local_n, result.centroids);
    t_compute = MPI_Wtime() - t_compute;

    double t_gather = MPI_Wtime();
    MPI_Gatherv(local.data(), local_n, MPI_UNSIGNED_CHAR,
                image, counts.data(), offsets.data(), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    t_gather = MPI_Wtime() - t_gather;

    // Report the slowest rank for each phase, in milliseconds.
    // Order: total, scatter, compute (histogram + Allreduce + K-Means + apply), gather.
    double local_t[4] = {(MPI_Wtime() - start) * 1000.0, t_scatter * 1000.0,
                         t_compute * 1000.0, t_gather * 1000.0};
    double slowest[4] = {0, 0, 0, 0};
    MPI_Reduce(local_t, slowest, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    int status = 0;
    if (rank == 0) {
        std::printf("Image: %s (%dx%d)  Processes: %d  K: %d\n", input, width, height, size, K);
        std::printf("Iterations: %d\nCentroids:", result.iterations);
        for (double c : result.centroids) std::printf(" %.2f", c);
        std::printf("\nScatter:   %.3f ms\n", slowest[1]);
        std::printf("Compute:   %.3f ms\n", slowest[2]);
        std::printf("Gather:    %.3f ms\n", slowest[3]);
        std::printf("Exec Time: %.3f ms\n", slowest[0]);
        if (create_image(image, width, height, output)) {
            std::printf("Saved output to: %s\n", output);
        } else {
            status = 1;
        }
        free_image(image);
    }
    MPI_Bcast(&status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}
