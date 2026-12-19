#include "../../include/kmeans_common.h"
#include <cmath>
#include <algorithm>

using namespace std;

namespace sequential {

KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params) {
    int K = params.K;
    vector<double> centroids = init_centroids(K);

    // 1. Build 256-bin histogram once
    int hist[256] = {};
    for (int i = 0; i < n; ++i) {
        hist[image[i]]++;
    }

    int iter = 0;
    while (iter < params.max_iter) {
        iter++;
        vector<double> sum(K, 0.0);
        vector<int> count(K, 0);

        // 2. Assign each intensity level (0..255) to its nearest centroid
        for (int v = 0; v < 256; ++v) {
            if (hist[v] == 0) continue;

            int c = nearest_centroid(centroids, v);
            sum[c] += (double)v * hist[v];
            count[c] += hist[v];
        }

        // 3. Update centroids and track largest movement
        double max_shift = 0.0;
        for (int c = 0; c < K; ++c) {
            if (count[c] == 0) continue;

            double new_c = sum[c] / count[c];
            max_shift = max(max_shift, abs(new_c - centroids[c]));
            centroids[c] = new_c;
        }

        if (max_shift < params.tolerance) break;
    }

    return {centroids, iter};
}

} // namespace sequential