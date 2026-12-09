#include "../../include/kmeans_common.h"
#include <omp.h>

namespace openmp_kmeans {

KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params) {
    std::vector<double> centroids = init_centroids(params.K);
    std::vector<int> labels(n, 0);

    int iter = 0;

    for (; iter < params.max_iter; ++iter) {

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            labels[i] = nearest_centroid(centroids, image[i]);}

        double max_shift = update_centroids(image, n, labels, centroids);

        if (max_shift < params.tolerance) {
            iter++;
            break;}
    }

    return KMeansResult{centroids, iter};}
}