#include "../../include/kmeans_common.h"

#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>

namespace mpi_kmeans {
KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params) {
    // 1. Each rank builds a histogram of its own slice (the O(n / p) parallel work).
    //    An empty slice just contributes an all-zero histogram.
    std::array<int, 256> local_hist{};
    for (int i = 0; i < n; ++i) {
        ++local_hist[image[i]];
    }

    // 2. One collective combines the slices: every rank now holds the histogram
    //    of the whole image. Only 256 ints move, whatever the image size.
    std::array<int, 256> hist{};
    MPI_Allreduce(local_hist.data(), hist.data(), 256, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    // 3. Iterate on the global histogram with no further communication.
    //    Every rank does identical work on identical data, so all ranks reach the
    //    same centroids and stop on the same iteration.
    const int K = params.K;
    auto centroids = init_centroids(K);
    std::vector<double> sum(K);
    std::vector<long long> count(K);

    int iterations = 0;
    while (iterations < params.max_iter) {
        ++iterations;
        std::fill(sum.begin(), sum.end(), 0.0);
        std::fill(count.begin(), count.end(), 0);
        for (int v = 0; v < 256; ++v) {
            if (hist[v] == 0) continue;
            int c = nearest_centroid(centroids, static_cast<uint8_t>(v));
            sum[c] += static_cast<double>(v) * hist[v];
            count[c] += hist[v];
        }

        double max_shift = 0.0;
        for (int c = 0; c < K; ++c) {
            if (count[c] == 0) continue;
            double next = sum[c] / static_cast<double>(count[c]);
            max_shift = std::max(max_shift, std::abs(next - centroids[c]));
            centroids[c] = next;
        }
        if (max_shift < params.tolerance) break;
    }
    return {centroids, iterations};
}
}
