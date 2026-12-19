#include "../../include/kmeans_common.h"
#include <cmath>
#include <algorithm>

using namespace std;

vector<double> init_centroids(int K) {
    if (K == 1) return {127.5};

    vector<double> centroids(K);
    for (int c = 0; c < K; ++c) {
        centroids[c] = (255.0 * c) / (K - 1);
    }
    return centroids;
}

int nearest_centroid(const vector<double>& centroids, uint8_t pixel) {
    int best = 0;
    double min_dist = abs(pixel - centroids[0]);

    for (int c = 1; c < (int)centroids.size(); ++c) {
        double dist = abs(pixel - centroids[c]);
        if (dist < min_dist) {
            min_dist = dist;
            best = c;
        }
    }
    return best;
}

double update_centroids(const uint8_t* image, int n,
                        const vector<int>& labels, vector<double>& centroids) {
    int K = centroids.size();
    vector<double> sum(K, 0.0);
    vector<int> count(K, 0);

    for (int i = 0; i < n; ++i) {
        sum[labels[i]] += image[i];
        count[labels[i]]++;
    }

    double max_shift = 0.0;
    for (int c = 0; c < K; ++c) {
        if (count[c] == 0) continue;

        double new_c = sum[c] / count[c];
        max_shift = max(max_shift, abs(new_c - centroids[c]));
        centroids[c] = new_c;
    }
    return max_shift;
}

void apply_segmentation(uint8_t* image, int n, const vector<double>& centroids) {
    uint8_t lut[256];
    for (int v = 0; v < 256; ++v) {
        int c = nearest_centroid(centroids, v);
        lut[v] = clamp((int)round(centroids[c]), 0, 255);
    }
    for (int i = 0; i < n; ++i) {
        image[i] = lut[image[i]];
    }
}