#include "../../include/kmeans_common.h"

#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace mpi_kmeans {
    // Time spent in MPI_Scatterv on this rank during the last run_kmeans call.
    double last_scatter_ms = 0.0;

    KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params) {
        double ts = MPI_Wtime();
        last_scatter_ms = (MPI_Wtime() - ts) * 1000.0;

        int rank, size;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        // 0. Split the n pixels across ranks. Every rank computes the same split.
        //    `image` is only read on rank 0; the other ranks pass nullptr.
        std::vector<int> counts(size), displs(size);
        int base = n / size, rem = n % size, off = 0;
        for (int r = 0; r < size; ++r) {
            counts[r] = base + (r < rem ? 1 : 0);
            displs[r] = off;
            off += counts[r];
        }
        std::vector<uint8_t> local(counts[rank]);
        MPI_Scatterv(image, counts.data(), displs.data(), MPI_UNSIGNED_CHAR,
                    local.data(), counts[rank], MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

        // 1. Each rank builds a histogram of its own slice (the O(n / p) parallel work).
        std::array<int, 256> local_hist{};
        for (uint8_t p : local) {
            ++local_hist[p];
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