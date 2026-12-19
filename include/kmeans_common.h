#ifndef KMEANS_COMMON_H
#define KMEANS_COMMON_H

#include <vector>
#include <cstdint>

struct KMeansParams {
    int K;
    int max_iter;
    double tolerance;
};

struct KMeansResult {
    std::vector<double> centroids;
    int iterations;
};

// Shared helper functions
std::vector<double> init_centroids(int K);
int nearest_centroid(const std::vector<double>& centroids, uint8_t pixel);
double update_centroids(const uint8_t* image, int n,
                        const std::vector<int>& labels, std::vector<double>& centroids);
void apply_segmentation(uint8_t* image, int n, const std::vector<double>& centroids);

namespace sequential {
    KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params);
}

namespace openmp_kmeans {
    KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params);
}

namespace mpi_kmeans {
    extern double last_scatter_ms;   // time spent in MPI_Scatterv on this rank (set by run_kmeans)
    KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params);
}

#endif // KMEANS_COMMON_H