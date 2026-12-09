#include "../../include/kmeans_common.h"
#include <array>
#include <algorithm>
#include <cmath>

namespace sequential {

    KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params) {
        // 1. Build the histogram once: O(n)
        std::array<uint64_t, 256> hist{};
        for (int i = 0; i < n; ++i) hist[image[i]]++;

        const int K = params.K;
        std::vector<double> centroids = init_centroids(K);
        std::vector<double> sum(K);
        std::vector<uint64_t> cnt(K);

        int iter = 0;
        for (; iter < params.max_iter; ++iter) {
            std::fill(sum.begin(), sum.end(), 0.0);
            std::fill(cnt.begin(), cnt.end(), 0);

            // 2. Assignment + accumulation over 256 bins instead of n pixels
            for (int v = 0; v < 256; ++v) {
                if (hist[v] == 0) continue;
                int c = nearest_centroid(centroids, static_cast<uint8_t>(v));
                sum[c] += static_cast<double>(v) * static_cast<double>(hist[v]);
                cnt[c] += hist[v];
            }

            // 3. Update centroids, track max shift (empty clusters keep their centroid)
            double max_shift = 0.0;
            for (int c = 0; c < K; ++c) {
                if (cnt[c] > 0) {
                    double new_c = sum[c] / static_cast<double>(cnt[c]);
                    max_shift = std::max(max_shift, std::abs(new_c - centroids[c]));
                    centroids[c] = new_c;
                }
            }

            if (max_shift < params.tolerance) {
                iter++;
                break;
            }
        }

        return KMeansResult{centroids, iter};
    }

} // namespace sequential