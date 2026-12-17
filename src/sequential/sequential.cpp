#include <bits/stdc++.h>
#include "../../include/kmeans_common.h"

using namespace std;

namespace sequential {
    KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params) {
        vector<double> centroids = init_centroids(params.K);

        // 1. Build 256-bin intensity histogram once: O(n)
        array<int, 256> hist{};
        for (int i = 0; i < n; ++i) {
            hist[image[i]]++;
        }

        int K = params.K;
        vector<double> sum(K, 0.0);
        vector<int> count(K, 0);

        int iter = 0;
        for (; iter < params.max_iter; ++iter) {
            fill(sum.begin(), sum.end(), 0.0);
            fill(count.begin(), count.end(), 0);

            // 2. Assignment + accumulation over 256 intensity levels: O(256 * K)
            for (int v = 0; v < 256; ++v) {
                if (hist[v] == 0) continue;

                int cluster = nearest_centroid(centroids, static_cast<uint8_t>(v));
                sum[cluster] += static_cast<double>(v) * hist[v];
                count[cluster] += hist[v];
            }

            // 3. Update centroids & check convergence: O(K)
            double max_shift = 0.0;
            for (int c = 0; c < K; ++c) {
                if (count[c] > 0) {
                    double new_centroid = sum[c] / count[c];
                    double shift = abs(new_centroid - centroids[c]);
                    if (shift > max_shift) {
                        max_shift = shift;
                    }
                    centroids[c] = new_centroid;
                }
            }

            if (max_shift < params.tolerance) {
                iter++; // Count the final converged iteration
                break;
            }
        }

        return KMeansResult{centroids, iter};
    }
} // namespace sequential