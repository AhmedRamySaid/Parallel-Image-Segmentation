#include "../../include/kmeans_common.h"

#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

namespace mpi_kmeans {
    // Time spent in MPI_Scatterv on this rank during the last run_kmeans call (0 if no scatter).
    double last_scatter_ms = 0.0;

    // Four independent sub-histograms avoid stalls on repeated pixel values.
    static void histogram(const uint8_t* p, int cnt, std::array<int, 256>& out) {
        int h[4][256] = {};
        int i = 0;
        for (; i + 4 <= cnt; i += 4) {
            ++h[0][p[i]];
            ++h[1][p[i + 1]];
            ++h[2][p[i + 2]];
            ++h[3][p[i + 3]];
        }
        for (; i < cnt; ++i) ++h[0][p[i]];
        for (int v = 0; v < 256; ++v) out[v] = h[0][v] + h[1][v] + h[2][v] + h[3][v];
    }

    KMeansResult run_kmeans(const uint8_t* image, int n, const KMeansParams& params) {
        int rank, size;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        // 0. Split the n pixels across ranks. Every rank computes the same split.
        std::vector<int> counts(size), displs(size);
        int base = n / size, rem = n % size, off = 0;
        for (int r = 0; r < size; ++r) {
            counts[r] = base + (r < rem ? 1 : 0);
            displs[r] = off;
            off += counts[r];
        }

        // If every rank already holds the image, read the slice in place (no communication).
        // Otherwise (non-root ranks pass nullptr) rank 0 scatters it.
        int have = (image != nullptr), all_have = 0;
        MPI_Allreduce(&have, &all_have, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

        const uint8_t* slice;
        std::unique_ptr<uint8_t[]> local;   // uninitialized, unlike std::vector
        last_scatter_ms = 0.0;
        if (all_have) {
            slice = image + displs[rank];
        } else {
            local.reset(new uint8_t[counts[rank] > 0 ? counts[rank] : 1]);
            double ts = MPI_Wtime();
            MPI_Scatterv(image, counts.data(), displs.data(), MPI_UNSIGNED_CHAR,
                         local.get(), counts[rank], MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
            last_scatter_ms = (MPI_Wtime() - ts) * 1000.0;
            slice = local.get();
        }

        // 1. Each rank builds a histogram of its own slice (the O(n / p) parallel work).
        std::array<int, 256> local_hist{};
        histogram(slice, counts[rank], local_hist);

        // 2. One collective combines the slices: every rank now holds the global histogram.
        std::array<int, 256> hist{};
        MPI_Allreduce(local_hist.data(), hist.data(), 256, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

        // 3. Iterate on the global histogram with no further communication.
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