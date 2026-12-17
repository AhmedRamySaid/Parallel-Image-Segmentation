#include "../../include/kmeans_common.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace openmp_kmeans {

KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params) {
    std::vector<double> centroids = init_centroids(params.K);

    // Count each grayscale intensity once. OpenMP combines the thread-local bins.
    constexpr int intensity_levels = 256;
    int histogram[intensity_levels]{};
    #pragma omp parallel for schedule(static) reduction(+: histogram[:intensity_levels])
    for (int i = 0; i < n; ++i) {
        ++histogram[image[i]];
    }

    std::vector<double> sums(params.K, 0.0);
    std::vector<int> counts(params.K, 0);

    int iter = 0;
    for (; iter < params.max_iter; ++iter) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        for (int value = 0; value < intensity_levels; ++value) {
            const int frequency = histogram[value];
            if (frequency == 0) continue;

            const int cluster = nearest_centroid(centroids, static_cast<uint8_t>(value));
            sums[cluster] += static_cast<double>(value) * frequency;
            counts[cluster] += frequency;
        }

        double max_shift = 0.0;
        for (int cluster = 0; cluster < params.K; ++cluster) {
            if (counts[cluster] == 0) continue;

            const double mean = sums[cluster] / counts[cluster];
            max_shift = std::max(max_shift, std::abs(mean - centroids[cluster]));
            centroids[cluster] = mean;
        }

        if (max_shift < params.tolerance) {
            ++iter;
            break;
        }
    }

    return KMeansResult{std::move(centroids), iter};
}

} // namespace openmp_kmeans
