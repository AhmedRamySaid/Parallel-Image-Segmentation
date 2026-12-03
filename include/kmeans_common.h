#ifndef KMEANS_COMMON_H
#define KMEANS_COMMON_H

#include <cstdint>
#include <vector>

// Input parameters for the segmentation.
struct KMeansParams {
    int K;
    int max_iter;
    double tolerance;
};

// The output of the segmentation.
struct KMeansResult {
    std::vector<double> centroids;
    int iterations;
};

// Initializes the starting centroids. Deterministic.
std::vector<double> init_centroids(int K);

// Returns the index of the closest centroid to the input pixel.
int nearest_centroid(const std::vector<double>& centroids, uint8_t pixel);

// Recomputes centroids from pixel assignments. Returns max centroid shift.
double update_centroids(const uint8_t* image, int n,
    const std::vector<int>& labels, std::vector<double>& centroids);

// Replaces each pixel in the image with its assigned centroid value.
void apply_segmentation(uint8_t* image, int n, const std::vector<double>& centroids);

namespace sequential_kmeans {
    // Runs K-Means segmentation on n grayscale pixels and returns final centroids + iteration count.
    KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params);
}

namespace openmp_kmeans {
    // Runs K-Means segmentation on n grayscale pixels and returns final centroids + iteration count.
    KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params);
}

namespace mpi_kmeans {
    // Runs K-Means segmentation on n grayscale pixels and returns final centroids + iteration count.
    KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params);
}

#endif //KMEANS_COMMON_H