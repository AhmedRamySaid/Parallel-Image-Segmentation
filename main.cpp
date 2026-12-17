#include <cstdio>
#include <chrono>
#include "include/image_io.h"
#include "include/kmeans_common.h"

int main(int argc, char* argv[]) {
    if (argc != 1 && argc != 3) {
        fprintf(stderr, "Usage: %s [input_image output_png]\n", argv[0]);
        return 1;
    }

    const char* in_path  = argc == 3 ? argv[1] : "data/input/car.jpg";
    const char* out_path = argc == 3 ? argv[2] : "data/output/car_omp.png";
    int K = 3;

    int width, height;
    uint8_t* image = input_image(&width, &height, in_path);
    if (!image) {
        return 1;
    }

    int num_pixels = width * height;
    KMeansParams params{K, 100, 0.001};

    // Time core K-Means + image reconstruction (excluding disk I/O)
    auto start = std::chrono::high_resolution_clock::now();

    KMeansResult result = openmp_kmeans::run_kmeans(image, num_pixels, params);
    apply_segmentation(image, num_pixels, result.centroids);

    auto end = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("=== OpenMP 1D K-Means ===\n");
    printf("Image:      %s (%dx%d = %d pixels)\n", in_path, width, height, num_pixels);
    printf("Clusters K: %d\n", K);
    printf("Iterations: %d\n", result.iterations);
    printf("Centroids:  ");
    for (int c = 0; c < K; ++c) {
        printf("%.2f%s", result.centroids[c], (c + 1 < K) ? ", " : "\n");
    }
    printf("Exec Time:  %.3f ms\n", elapsed_ms);

    if (!create_image(image, width, height, out_path)) {
        free_image(image);
        return 1;
    }
    printf("Saved output to: %s\n", out_path);

    free_image(image);
    return 0;
}
