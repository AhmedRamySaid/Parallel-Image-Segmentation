#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <filesystem>
#include "image_io.h"
#include "kmeans_common.h"

int main(int argc, char* argv[]) {
    const char* in_path  = (argc > 1) ? argv[1] : "data/input/Mushroom.jpg";
    const char* out_path = (argc > 2) ? argv[2] : "data/output/Mushroom_seq.png";
    int K                = (argc > 3) ? std::atoi(argv[3]) : 3;

    if (K <= 0 || K > 256) {
        fprintf(stderr, "Error: K must be between 1 and 256.\n");
        return 1;
    }

    // Ensure output directory exists
    std::filesystem::path out_file(out_path);
    if (out_file.has_parent_path()) {
        std::filesystem::create_directories(out_file.parent_path());
    }

    int width, height;
    uint8_t* image = input_image(&width, &height, in_path);
    if (!image) {
        return 1;
    }

    int num_pixels = width * height;
    KMeansParams params{K, 100, 0.001};

    // Time core K-Means + image reconstruction (excluding disk I/O)
    auto start = std::chrono::high_resolution_clock::now();

    KMeansResult result = sequential::run_kmeans(image, num_pixels, params);
    apply_segmentation(image, num_pixels, result.centroids);

    auto end = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

    printf("=== Sequential 1D K-Means Test ===\n");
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