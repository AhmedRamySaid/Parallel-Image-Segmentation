// Benchmark driver for the K-Means implementations (seq / omp / mpi).
// Always run through MPI_Init so one executable covers everything:
//   seq/omp : .\bench.exe ...
//   mpi     : mpiexec -n <P> .\bench.exe ...
#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "image_io.h"
#include "kmeans_common.h"

namespace fs = std::filesystem;

static const char* BENCH_DIR = "data/benchmark";          // data/benchmark/<name>/<name>_<N>MP.png
static const char* CSV_PATH  = "data/output/result/bench_runs.csv";

enum class Mode { Seq = 0, Omp = 1, Mpi = 2 };

// Plain-old-data so rank 0 can broadcast it to every rank as raw bytes.
struct Config {
    int  do_gen = 0, do_run = 0, quit = 0;
    int  mode = 0;
    int  local_data = 0;     // MPI only: 1 = every rank loads the image (no scatter)
    int  size_mp = 0;        // 0 = every generated size
    int  reps = 1;           // 1 = single run, >1 = batch (plus 1 discarded warm-up)
    int  K = 3;
    int  max_mp = 64;
    int  n_threads = 1;
    int  threads[16] = {1};
    char name[128] = "";
    char src[512] = "";
};

static const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Seq: return "seq";
        case Mode::Omp: return "omp";
        default:        return "mpi";
    }
}

static bool parse_mode(const std::string& s, int& m) {
    if (s == "seq") m = 0; else if (s == "omp") m = 1; else if (s == "mpi") m = 2; else return false;
    return true;
}

static KMeansResult run(Mode m, const uint8_t* img, int n, const KMeansParams& p) {
    switch (m) {
        case Mode::Seq: return sequential::run_kmeans(img, n, p);
        case Mode::Omp: return openmp_kmeans::run_kmeans(img, n, p);
        default:        return mpi_kmeans::run_kmeans(img, n, p);   // img is null on non-root ranks
    }
}

static std::string now_str() {
    std::time_t t = std::time(nullptr);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%d %H:%M:%S", std::localtime(&t));
    return buf;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ---------------------------------------------------------------- image generation

static std::vector<uint8_t> resize_bilinear(const uint8_t* src, int sw, int sh, int dw, int dh) {
    std::vector<uint8_t> dst(static_cast<size_t>(dw) * dh);
    const double xs = static_cast<double>(sw) / dw, ys = static_cast<double>(sh) / dh;
    for (int y = 0; y < dh; ++y) {
        double fy = std::clamp((y + 0.5) * ys - 0.5, 0.0, sh - 1.0);
        int y0 = static_cast<int>(fy), y1 = std::min(y0 + 1, sh - 1);
        double wy = fy - y0;
        for (int x = 0; x < dw; ++x) {
            double fx = std::clamp((x + 0.5) * xs - 0.5, 0.0, sw - 1.0);
            int x0 = static_cast<int>(fx), x1 = std::min(x0 + 1, sw - 1);
            double wx = fx - x0;
            double top = src[static_cast<size_t>(y0) * sw + x0] * (1 - wx) + src[static_cast<size_t>(y0) * sw + x1] * wx;
            double bot = src[static_cast<size_t>(y1) * sw + x0] * (1 - wx) + src[static_cast<size_t>(y1) * sw + x1] * wx;
            dst[static_cast<size_t>(y) * dw + x] = static_cast<uint8_t>(top * (1 - wy) + bot * wy + 0.5);
        }
    }
    return dst;
}

// Creates <name>_1MP, 2MP, 4MP, ... up to max_mp. Existing files are kept, so this is a one-time cost.
static void generate_images(const Config& cfg) {
    int w, h;
    uint8_t* src = input_image(&w, &h, cfg.src);
    if (!src) { std::printf("Could not load %s\n", cfg.src); return; }

    fs::path dir = fs::path(BENCH_DIR) / cfg.name;
    fs::create_directories(dir);

    for (int mp = 1; mp <= cfg.max_mp; mp *= 2) {
        fs::path out = dir / (std::string(cfg.name) + "_" + std::to_string(mp) + "MP.png");
        if (fs::exists(out)) { std::printf("  %-40s exists, skipped\n", out.string().c_str()); continue; }

        const double target = mp * 1e6;                                   // 1 MP = 1,000,000 pixels
        const double scale = std::sqrt(target / (static_cast<double>(w) * h));
        int dw = std::max(1, static_cast<int>(std::lround(w * scale)));
        int dh = std::max(1, static_cast<int>(std::lround(target / dw)));  // keeps pixel count ~= target

        std::vector<uint8_t> img = resize_bilinear(src, w, h, dw, dh);
        if (create_image(img.data(), dw, dh, out.string().c_str()))
            std::printf("  %-40s %dx%d (%.2f MP)\n", out.string().c_str(), dw, dh, dw * 1.0 * dh / 1e6);
        else
            std::printf("  failed to write %s\n", out.string().c_str());
    }
    free_image(src);
}

static std::vector<std::pair<int, fs::path>> list_sizes(const std::string& name) {
    std::vector<std::pair<int, fs::path>> v;
    fs::path dir = fs::path(BENCH_DIR) / name;
    if (!fs::exists(dir)) return v;
    for (auto& e : fs::directory_iterator(dir)) {
        if (e.path().extension() != ".png") continue;
        std::string stem = e.path().stem().string();                     // name_4MP
        auto us = stem.rfind('_');
        if (us == std::string::npos) continue;
        std::string tail = stem.substr(us + 1);                          // 4MP
        if (tail.size() < 3 || tail.substr(tail.size() - 2) != "MP") continue;
        try { v.emplace_back(std::stoi(tail.substr(0, tail.size() - 2)), e.path()); } catch (...) {}
    }
    std::sort(v.begin(), v.end());
    return v;
}

// ---------------------------------------------------------------- benchmark

static void run_benchmark(const Config& cfg, int rank, int size) {
    const Mode mode = static_cast<Mode>(cfg.mode);
    MPI_Comm comm = MPI_COMM_WORLD;

    std::string label = mode_name(mode);
    if (mode == Mode::Mpi && cfg.local_data) label += "-local";

    if (mode != Mode::Mpi && size > 1) {
        if (rank == 0)
            std::printf("seq/omp must be run without mpiexec: idle MPI ranks spin and would distort the timings.\n");
        return;
    }

    // Rank 0 decides which sizes exist; everyone needs the same list.
    std::vector<int> mps;
    if (rank == 0)
        for (auto& sp : list_sizes(cfg.name))
            if (cfg.size_mp == 0 || cfg.size_mp == sp.first) mps.push_back(sp.first);
    int cnt = static_cast<int>(mps.size());
    MPI_Bcast(&cnt, 1, MPI_INT, 0, comm);
    mps.resize(cnt);
    if (cnt > 0) MPI_Bcast(mps.data(), cnt, MPI_INT, 0, comm);
    if (cnt == 0) {
        if (rank == 0) std::printf("No generated images found for '%s' (size %d). Generate them first.\n", cfg.name, cfg.size_mp);
        return;
    }

    std::ofstream csv;
    if (rank == 0) {
        fs::create_directories(fs::path(CSV_PATH).parent_path());
        bool fresh = !fs::exists(CSV_PATH) || fs::file_size(CSV_PATH) == 0;
        csv.open(CSV_PATH, std::ios::app);
        if (fresh)
            csv << "timestamp,image,megapixels,pixels,mode,procs,threads,K,rep,"
                   "e2e_ms,scatter_ms,compute_ms,iterations,correct,hw_threads\n";
    }

    std::vector<int> thread_list;
    if (mode == Mode::Omp) thread_list.assign(cfg.threads, cfg.threads + cfg.n_threads);
    else                   thread_list = {1};

    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const KMeansParams params{cfg.K, 100, 0.001};
    const int warm  = cfg.reps > 1 ? 1 : 0;
    const int total = std::max(cfg.reps, 1) + warm;

    for (int mp : mps) {
        // Only rank 0 touches the disk; image dimensions are broadcast.
        uint8_t* image = nullptr;
        int dims[3] = {0, 0, 0};                                         // w, h, ok
        if (rank == 0 || cfg.local_data) {                               // <-- changed
            fs::path p = fs::path(BENCH_DIR) / cfg.name / (std::string(cfg.name) + "_" + std::to_string(mp) + "MP.png");
            image = input_image(&dims[0], &dims[1], p.string().c_str());
            dims[2] = image ? 1 : 0;
        }
        MPI_Bcast(dims, 3, MPI_INT, 0, comm);
        if (!dims[2]) { if (rank == 0) std::printf("Failed to load %d MP image\n", mp); continue; }
        const int n = dims[0] * dims[1];

        // Reference result (sequential, untimed) to verify every parallel run.
        KMeansResult ref{};
        if (rank == 0) ref = sequential::run_kmeans(image, n, params);

        for (int t : thread_list) {
            if (mode == Mode::Omp) omp_set_num_threads(t);
            std::vector<double> e2e_all, comp_all;
            bool all_ok = true;

            for (int r = 0; r < total; ++r) {
                if (mode == Mode::Mpi) MPI_Barrier(comm);
                double t0 = MPI_Wtime();
                KMeansResult res = run(mode, image, n, params);
                if (mode == Mode::Mpi) MPI_Barrier(comm);
                double t1 = MPI_Wtime();

                double sc_local = (mode == Mode::Mpi) ? mpi_kmeans::last_scatter_ms : 0.0;
                double sc = 0.0;
                MPI_Reduce(&sc_local, &sc, 1, MPI_DOUBLE, MPI_MAX, 0, comm);   // slowest rank

                if (rank != 0 || r < warm) continue;                            // discard warm-up

                double e2e = (t1 - t0) * 1000.0, comp = e2e - sc;
                bool ok = res.iterations == ref.iterations;
                for (int c = 0; c < cfg.K; ++c) ok = ok && std::abs(res.centroids[c] - ref.centroids[c]) < 1e-6;
                all_ok = all_ok && ok;
                e2e_all.push_back(e2e);
                comp_all.push_back(comp);

                csv << now_str() << ',' << cfg.name << ',' << mp << ',' << n << ',' << label << ','
                    << (mode == Mode::Mpi ? size : 1) << ',' << (mode == Mode::Omp ? t : 1) << ',' << cfg.K << ','
                    << (r - warm + 1) << ',' << e2e << ',' << sc << ',' << comp << ',' << res.iterations << ','
                    << (ok ? 1 : 0) << ',' << hw << '\n';
            }
            if (rank == 0) {
                csv.flush();
                std::printf("[%s procs=%d threads=%d] %3d MP: median e2e %9.3f ms | compute %9.3f ms | %d run(s) | %s\n",
                            label.c_str(), mode == Mode::Mpi ? size : 1, mode == Mode::Omp ? t : 1, mp,
                            median(e2e_all), median(comp_all), cfg.reps, all_ok ? "correct" : "MISMATCH vs sequential");
            }
        }
        if (image) free_image(image);
    }
}

// ---------------------------------------------------------------- Excel report

static const char* REPORT_SCRIPT = "tests/report_maker.py";

static void update_report() {
    if (!fs::exists(CSV_PATH)) return;
    if (!fs::exists(REPORT_SCRIPT)) {
        std::printf("Report script not found: %s (run bench.exe from the project root). "
                    "Raw data is safe in %s\n", REPORT_SCRIPT, CSV_PATH);
        return;
    }
    std::string args = std::string(" ") + REPORT_SCRIPT + " " + CSV_PATH;
    if (std::system(("python" + args).c_str()) != 0 &&
        std::system(("py" + args).c_str()) != 0)
        std::printf("Could not run %s (is Python + openpyxl installed?). "
                    "Raw data is safe in %s\n", REPORT_SCRIPT, CSV_PATH);
}

// ---------------------------------------------------------------- input (menu / command line)

static bool g_eof = false;

static std::string ask(const std::string& q, const std::string& def = "") {
    std::cout << q;
    if (!def.empty()) std::cout << " [" << def << "]";
    std::cout << ": " << std::flush;
    std::string s;
    if (!std::getline(std::cin, s)) { g_eof = true; return def; }
    return s.empty() ? def : s;
}

static void set_str(char* dst, size_t cap, const std::string& s) { std::snprintf(dst, cap, "%s", s.c_str()); }

static void parse_threads(const std::string& s, Config& c) {
    std::stringstream ss(s);
    std::string tok;
    c.n_threads = 0;
    while (std::getline(ss, tok, ',') && c.n_threads < 16) {
        int t = std::atoi(tok.c_str());
        if (t > 0) c.threads[c.n_threads++] = t;
    }
    if (c.n_threads == 0) { c.threads[0] = 1; c.n_threads = 1; }
}

static bool menu(Config& c) {
    std::cout << "\n=== K-Means benchmark ===\n"
                 " 1) Generate benchmark images (one-time)\n"
                 " 2) Run benchmark\n"
                 " 3) Rebuild Excel report only\n"
                 " 4) Quit\n";
    std::string ch = ask("Choice", "2");
    if (g_eof || ch == "4") return false;

    if (ch == "1") {
        c.do_gen = 1;
        std::string src = ask("Source image", "data/input/Mushroom.jpg");
        set_str(c.src, sizeof c.src, src);
        set_str(c.name, sizeof c.name, ask("Name for this image set", fs::path(src).stem().string()));
        c.max_mp = std::atoi(ask("Largest size in MP (powers of 2 from 1)", "64").c_str());
    } else if (ch == "2") {
        c.do_run = 1;
        if (fs::exists(BENCH_DIR)) {
            std::cout << "Available image sets:";
            for (auto& e : fs::directory_iterator(BENCH_DIR)) if (e.is_directory()) std::cout << ' ' << e.path().filename().string();
            std::cout << '\n';
        }
        set_str(c.name, sizeof c.name, ask("Image set name"));
        std::string m = ask("Algorithm (seq/omp/mpi)", "seq");
        while (!g_eof && !parse_mode(m, c.mode)) m = ask("Please enter seq, omp or mpi", "seq");
        if (c.mode == 2) c.local_data = (ask("MPI data: local or scatter", "local") == "local");
        std::string sz = ask("Image size in MP (e.g. 4) or 'all'", "all");
        c.size_mp = (sz == "all") ? 0 : std::atoi(sz.c_str());
        c.reps = std::max(1, std::atoi(ask("Runs (1 = single run, >1 = batch with 1 warm-up)", "10").c_str()));
        c.K = std::max(2, std::atoi(ask("Clusters K", "3").c_str()));
        if (c.mode == 1) parse_threads(ask("OpenMP thread counts, comma separated", "1,2,4,8"), c);
    } else if (ch != "3") {
        return menu(c);
    }
    return !g_eof;
}

static bool parse_cli(int argc, char** argv, Config& c) {
    std::map<std::string, std::string> kv;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gen") c.do_gen = 1;
        else if (a == "--run") c.do_run = 1;
        else if (a.rfind("--", 0) == 0 && i + 1 < argc) kv[a.substr(2)] = argv[++i];
        else { std::fprintf(stderr, "Bad argument: %s\n", a.c_str()); return false; }
    }
    if (kv.count("data")) c.local_data = (kv["data"] == "local");
    if (kv.count("name")) set_str(c.name, sizeof c.name, kv["name"]);
    if (kv.count("src"))  set_str(c.src, sizeof c.src, kv["src"]);
    if (kv.count("maxmp")) c.max_mp = std::atoi(kv["maxmp"].c_str());
    if (kv.count("mode") && !parse_mode(kv["mode"], c.mode)) { std::fprintf(stderr, "mode must be seq|omp|mpi\n"); return false; }
    if (kv.count("size")) c.size_mp = kv["size"] == "all" ? 0 : std::atoi(kv["size"].c_str());
    if (kv.count("reps")) c.reps = std::max(1, std::atoi(kv["reps"].c_str()));
    if (kv.count("k"))    c.K = std::max(2, std::atoi(kv["k"].c_str()));
    if (kv.count("threads")) parse_threads(kv["threads"], c);
    if (c.do_gen && (!c.src[0] || !c.name[0])) { std::fprintf(stderr, "--gen needs --src and --name\n"); return false; }
    if (c.do_run && !c.name[0]) { std::fprintf(stderr, "--run needs --name\n"); return false; }
    return true;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const bool interactive = (argc == 1);

    while (true) {
        Config cfg;
        if (rank == 0 && !(interactive ? menu(cfg) : parse_cli(argc, argv, cfg))) cfg.quit = 1;
        MPI_Bcast(&cfg, sizeof(cfg), MPI_BYTE, 0, MPI_COMM_WORLD);   // every rank follows rank 0's choice
        if (cfg.quit) break;

        if (cfg.do_gen && rank == 0) generate_images(cfg);
        if (cfg.do_run) run_benchmark(cfg, rank, size);
        if (rank == 0) update_report();

        if (!interactive) break;
    }
    MPI_Finalize();
    return 0;
}