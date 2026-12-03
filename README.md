# Parallel Grayscale Image Segmentation (1D K-Means)

Grayscale image segmentation using 1D K-Means clustering implemented in C++20. The algorithm quantizes pixel intensities (`0`–`255`) into `K` clusters and replaces each pixel with its assigned cluster's mean intensity.

---

## Project Structure

```text
Parallel-Image-Segmentation/
├── include/
│   ├── image_io.h             # Image loading/saving declarations
│   └── kmeans_common.h        # Shared structs and K-Means function declarations
├── src/
│   ├── common/
│   │   ├── image_io.cpp       # Grayscale image I/O wrapper (stb_image)
│   │   └── kmeans_common.cpp  # Core K-Means math (init, assign, update, apply)
│   └── sequential/
│       ├── sequential.cpp     # Sequential K-Means implementation
│       └── main.cpp           # Sequential test driver & timer
├── data/
│   ├── input/                 # Input images (e.g., Mushroom.jpg)
│   └── output/                # Generated segmented PNG outputs
├── third_party/stb/           # Single-header image I/O libraries
└── CMakeLists.txt
```

---

## Prerequisites

* **C++20 compiler** (`g++` via MinGW on Windows, or GCC/Clang on Linux/macOS)
* **CMake 3.29+** (optional, if building via CLion or CMake CLI)

---

## How to Build & Test (Sequential)

> **Important:** Always run the compiled executable from the **project root directory** (`Parallel-Image-Segmentation/`) so relative paths to `data/input/` and `data/output/` resolve properly.

### Option 1: Using `g++` (Command Line)

1. **Compile the sequential test executable:**
   ```powershell
   g++ -O3 -std=c++20 -Iinclude -Ithird_party/stb src/sequential/main.cpp src/common/image_io.cpp src/common/kmeans_common.cpp src/sequential/sequential.cpp -o seq_test.exe
   ```

2. **Run with default parameters (`K = 3` on `data/input/Mushroom.jpg`):**
   ```powershell
   .\seq_test.exe
   ```
   This outputs `data/output/Mushroom_seq.png`.

3. **Run with custom image paths and cluster count `K`:**
   ```powershell
   .\seq_test.exe <input_image_path> <output_image_path> <K>
   ```
   **Examples:**
   ```powershell
   # Segment Mushroom.jpg into 5 grayscale clusters
   .\seq_test.exe data/input/Mushroom.jpg data/output/Mushroom_k5.png 5

   # Segment into 2 clusters (binary-like threshold)
   .\seq_test.exe data/input/Mushroom.jpg data/output/Mushroom_k2.png 2
   ```

### Option 2: Using CLion / CMake

1. Open the project folder in CLion.
2. Select the `seq_test` target from the run configuration dropdown.
3. Open **Edit Configurations...** and set **Working directory** to `$ProjectFileDir$`.
4. Optionally pass `<input_path> <output_path> <K>` in **Program arguments**, then click **Run**.

---

## Expected Output

Running `.\seq_test.exe` prints image dimensions, convergence iterations, final cluster centroids, and core compute time (excluding disk I/O):

```text
=== Sequential 1D K-Means Test ===
Image:      data/input/Mushroom.jpg (225x225 = 50625 pixels)
Clusters K: 3
Iterations: 9
Centroids:  25.41, 108.73, 224.18
Exec Time:  1.420 ms
Saved output to: data/output/Mushroom_seq.png
```

Open `data/output/Mushroom_seq.png` to verify that the image is cleanly segmented into `K` distinct grayscale shades.