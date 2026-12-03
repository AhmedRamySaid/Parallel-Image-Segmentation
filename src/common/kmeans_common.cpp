#include "../../include/kmeans_common.h"
#include <cmath>
#include <limits>
#include <algorithm>

std::vector<double> init_centroids(int K) {
    std::vector<double> centroids(K, 0.0);
    if (K == 1) {
        centroids[0] = 127.5;
        return centroids;
    }
    for (int c = 0; c < K; ++c) {
        centroids[c] = (255.0 * c) / (K - 1);
    }
    return centroids;
}

int nearest_centroid(const std::vector<double>& centroids, uint8_t pixel) {
    double min_dist = std::numeric_limits<double>::max();
    int best_cluster = 0;
    double val = static_cast<double>(pixel);

    for (size_t c = 0; c < centroids.size(); ++c) {
        double dist = std::abs(val - centroids[c]);
        if (dist < min_dist) {
            min_dist = dist;
            best_cluster = static_cast<int>(c);
        }
    }
    return best_cluster;
}

double update_centroids(const uint8_t* image, int n,
                        const std::vector<int>& labels, std::vector<double>& centroids) {
    int K = static_cast<int>(centroids.size());
    std::vector<double> sum(K, 0.0);
    std::vector<int> count(K, 0);

    for (int i = 0; i < n; ++i) {
        int cluster = labels[i];
        sum[cluster] += image[i];
        count[cluster]++;
    }

    double max_shift = 0.0;
    for (int c = 0; c < K; ++c) {
        if (count[c] > 0) {
            double new_centroid = sum[c] / count[c];
            double shift = std::abs(new_centroid - centroids[c]);
            if (shift > max_shift) {
                max_shift = shift;
            }
            centroids[c] = new_centroid;
        }
    }
    return max_shift;
}

void apply_segmentation(uint8_t* image, int n, const std::vector<double>& centroids) {
    for (int i = 0; i < n; ++i) {
        int cluster = nearest_centroid(centroids, image[i]);
        double rounded = std::round(centroids[cluster]);
        image[i] = static_cast<uint8_t>(std::clamp(rounded, 0.0, 255.0));
    }
}