# Parallel Image Segmentation with 1D K-Means

Segments a grayscale image into **K** intensity groups (for example dark / mid / bright) and replaces every pixel with the average value of its group. The same algorithm is implemented three ways so their speed can be compared:

| Version | How it runs |
|---|---|
| **Sequential** | one thread |
| **OpenMP** | several threads sharing memory |
| **MPI** | several processes, each with its own memory |

The project has two programs:

- **`main.cpp`** segments **one image** you give it and saves the result.
- **`tests/bench.cpp`** is the **benchmark tool**. It generates test images at many sizes, times every version, checks the results are correct, and writes everything to an Excel report.

---

## How the algorithm works

A grayscale pixel has only 256 possible values (0-255). So instead of running K-Means over millions of pixels, every version does this:

1. **Count** how many pixels have each value, giving a 256-entry histogram. This is one pass over the image and is where all the real work happens.
2. **Run K-Means on the 256-bin histogram.** This is tiny, so the iterations are almost free.
3. **Paint** each pixel with the centroid of its nearest cluster.

How each version parallelizes step 1:

- **OpenMP:** each thread counts its own slice of the image into a private histogram, and the histograms are added together at the end.
- **MPI:** each process counts its own slice, then `MPI_Allreduce` adds the histograms so every process has the full one. Each process then runs the (identical) iterations on its own. Two ways of giving the processes their pixels:
  - **scatter:** only rank 0 loads the image and sends a slice to each rank (`MPI_Scatterv`).
  - **local:** every rank loads its own copy of the image before timing starts, so nothing needs to be sent.

All versions except OpenMP count with four interleaved sub-histograms (merged at the end), which avoids CPU stalls when neighbouring pixels have the same value.

---

## Project layout

```
include/                 headers (image_io.h, kmeans_common.h)
src/common/              image loading/saving, shared K-Means helpers
src/sequential/          sequential version
src/openmp/              OpenMP version
src/mpi/                 MPI version
third_party/stb/         stb_image / stb_image_write (single-header image libraries)
tests/bench.cpp          benchmark tool
tests/report_maker.py    builds the Excel report from the benchmark CSV
main.cpp                 single-image segmentation program
data/input/              your input images
data/output/             segmented images
data/benchmark/<name>/   generated benchmark images (<name>_1MP.png, _2MP.png, ...)
data/output/result/      bench_runs.csv (raw runs) and benchmark.xlsx (report)
```

## Requirements

- Windows with **MSYS2 UCRT64** `g++` (C++17 with OpenMP)
- **MS-MPI** (runtime and SDK), with the environment variables `MSMPI_INC` and `MSMPI_LIB64` set by the SDK installer
- **Python 3** with `openpyxl` (only needed for the Excel report):
  ```powershell
  python -m pip install openpyxl
  ```

Run every command below from the **project root** (the folder containing `main.cpp`), because the programs use relative paths.

---

## Building

There are two programs and each has its own `main()`, so each build leaves the other one out.

**Segmentation program (`main.exe`):**

```powershell
$srcs = Get-ChildItem -Recurse -Filter *.cpp |
    Where-Object { $_.Name -notin 'bench.cpp','mpi_main.cpp' -and $_.FullName -notmatch 'cmake-build' } |
    ForEach-Object FullName
g++ -std=c++17 -O2 -fopenmp -I"$env:MSMPI_INC" -I"include" $srcs -L"$env:MSMPI_LIB64" -lmsmpi -o main.exe
```

**Benchmark program (`bench.exe`):**

```powershell
$srcs = Get-ChildItem -Recurse -Filter *.cpp |
    Where-Object { $_.Name -notin 'main.cpp','mpi_main.cpp' -and $_.FullName -notmatch 'cmake-build' } |
    ForEach-Object FullName
g++ -std=c++17 -O2 -fopenmp -I"$env:MSMPI_INC" -I"include" $srcs -L"$env:MSMPI_LIB64" -lmsmpi -o bench.exe
```

Always compile with `-O2` so timings are meaningful. If you use CMake/CLion instead, the targets are `Parallel_Image_Segmentation` (main) and `bench`.

---

## Segmenting one image (`main.exe`)

```
main.exe [seq|omp|mpi] [input] [output] [K]
```

All arguments are optional. Defaults are `seq`, `data/input/car.jpg`, `data/output/car_<mode>.png` and `K = 3`.

```powershell
# Sequential
.\main.exe seq data/input/car.jpg data/output/car_seq.png 3

# OpenMP (thread count comes from OMP_NUM_THREADS)
$env:OMP_NUM_THREADS = 4
.\main.exe omp data/input/car.jpg data/output/car_omp.png 3

# MPI: the number of processes is set by mpiexec -n
mpiexec -n 4 .\main.exe mpi data/input/car.jpg data/output/car_mpi.png 3
```

The program prints the image size, K, number of iterations, the centroids, the execution time, and where the output was saved. In MPI mode only rank 0 reads and writes files, and the reported time includes distributing the pixels.

The number of MPI processes can only be chosen when you launch (`mpiexec -n`), not inside the program.

---

## Benchmarking (`bench.exe`)

The benchmark has three jobs: generate images, run timings, and update the report.

### 1. Generate test images (one time per source image)

```powershell
.\bench.exe --gen --src data/input/Mushroom.jpg --name mushroom --maxmp 64
```

This creates `data/benchmark/mushroom/mushroom_1MP.png`, `_2MP.png`, `_4MP.png`, ... up to 64 MP by resizing the source. Existing files are skipped, so it is safe to repeat. Use `--name` to keep different source images in separate sets (for example `flat`, `noisy`).

Note: if the source is smaller than the target size, the larger images are upscaled and therefore smoother than a real photo of that size.

### 2. Run benchmarks

```powershell
# Sequential
.\bench.exe --run --mode seq --name mushroom --size all --reps 10

# OpenMP, several thread counts in one go
.\bench.exe --run --mode omp --name mushroom --size all --reps 10 --threads 1,2,4,8

# MPI, one launch per process count
foreach ($p in 1,2,4,8) {
    mpiexec -n $p .\bench.exe --run --mode mpi --data scatter --name mushroom --size all --reps 10
    mpiexec -n $p .\bench.exe --run --mode mpi --data local   --name mushroom --size all --reps 10
}
```

| Option | Meaning |
|---|---|
| `--mode` | `seq`, `omp` or `mpi` |
| `--name` | image set to use (from `--gen`) |
| `--size` | a size in MP (e.g. `4`) or `all` |
| `--reps` | `1` = single run; more = batch (one extra warm-up run is timed and discarded) |
| `--k` | number of clusters (default 3) |
| `--threads` | OpenMP thread counts, comma separated (e.g. `1,2,4,8`) |
| `--data` | MPI only: `scatter` (rank 0 sends slices) or `local` (every rank loads the image) |

For a quick single run use `--reps 1`; for real measurements use 10 or more.

You can also start `.\bench.exe` with no arguments for an interactive menu. For MPI, launch it as `mpiexec -n 4 .\bench.exe` and pick the algorithm in the menu.

**Rules:**

- Run `seq` and `omp` **without** `mpiexec`. The program refuses to run them under `mpiexec`, since idle MPI processes would disturb the timings.
- Process count for MPI = the `-n` value. Thread count for OpenMP = `--threads`.
- Keep the worker count at or below your **physical** core count (check with `Get-CimInstance Win32_Processor`). Beyond that, results get noisy or worse.
- **Run `seq` first** for each size, because speedup and efficiency are computed against the sequential median.

### 3. Results

Every individual run is appended to `data/output/result/bench_runs.csv`, and after each command the Excel report `data/output/result/benchmark.xlsx` is rebuilt from the whole CSV. New runs are added to the old ones, and the statistics are recomputed every time.

Report sheets:

- **Summary:** one row per image set, size, mode, process count and thread count
- **Combined:** the same, pooled across image sets
- **Raw:** every individual run

Main columns:

| Column | Meaning |
|---|---|
| `E2E` mean / median / min / std | total time of the K-Means call in ms (for MPI-scatter this includes the data distribution) |
| `Compute` | end-to-end time minus the scatter time |
| `Scatter` | time spent in `MPI_Scatterv` (slowest rank); 0 when there is no scatter |
| `Speedup` | sequential median / this median |
| `Efficiency` | speedup / number of threads or processes |
| `Iterations` | K-Means iterations until convergence |
| `All correct` | `yes` if every run matched the sequential reference |

Mode labels in the report: `seq`, `omp`, `mpi` (scatter), `mpi-local`.

**Correctness:** in every run the result (centroids and iteration count) is compared against a sequential reference. A mismatch is printed to the console, stored in the CSV and shown as `NO` in the report.

To rebuild the report without running anything:

```powershell
python tests/report_maker.py data/output/result/bench_runs.csv
```

---

## Tips for good measurements

- Plug the laptop in, close other programs, and use the High Performance power plan.
- Use at least 10 repetitions and compare medians.
- If you change the code (for example an optimization), move the old `bench_runs.csv` aside before collecting new data. Otherwise old and new runs get averaged together.
- Close `benchmark.xlsx` in Excel before running the benchmark, or the report cannot be saved (the CSV is still updated).
- Everything here runs on one machine, so MPI processes share memory. This measures MPI overhead on a single computer, not network behaviour on a cluster.

## Troubleshooting

| Problem | Fix |
|---|---|
| `undefined reference to WinMain` | the build contains no `main()`; check the file filter in the build command |
| `multiple definition of main` | both `main.cpp` and `bench.cpp` were compiled; use the filters above |
| `0xc0000005` on MPI ranks 1+ | a rank dereferenced a null image; only rank 0 has the image in scatter mode |
| `'python' is not recognized` / report not created | install Python and run `python -m pip install openpyxl`; the raw data is still saved in the CSV |
| `KeyError: 'megapixels'` in the report script | the CSV has the wrong header; delete it and re-run |
| `No generated images found` | run `--gen` for that `--name` first |