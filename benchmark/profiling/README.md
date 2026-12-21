# Profiling

A minimal executable that runs a single clustering, to be launched under a profiler. It does
no timing of its own.

## What it does

`main.cpp` reads a 2D dataset from the CSV file passed as first argument, copies it to the
device, runs `clue::Clusterer<2>::make_clusters` once with `dc = 1.5`, `rhoc = 10`,
`outlier = 1.5`, and builds the list of clusters with `getClusters`. The input file must
have the format read by `clue::read_csv<2, float>`: two coordinates and a weight per point,
for example `data/data_65536.csv`.

`prof_cache.sh` runs a command under `perf stat` and reports cache references and misses,
cycles, instructions and branches.

## Building

```bash
cd benchmark/profiling
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

This builds `serial.out`, `threads.out`, and `tbb.out`, `openmp.out`, `cuda.out`, `hip.out`,
`sycl_cpu.out` and `sycl_gpu.out` when the backend is available. It does not need Google
Benchmark. Add `-DCMAKE_CXX_FLAGS=-g` to keep the debug symbols in a `Release` build, so
that the profilers can show the source lines.

## Running

The executable takes the path of the input file and needs no other argument:

```bash
./build/serial.out ../../data/data_65536.csv
```

### CPU counters with perf

```bash
bash prof_cache.sh "./build/openmp.out ../../data/data_1048576.csv"
```

For a profile by function:

```bash
perf record -g ./build/serial.out ../../data/data_1048576.csv
perf report
```

### NVIDIA GPUs with Nsight

```bash
# Timeline of kernels, copies and API calls
nsys profile -o clue ./build/cuda.out ../../data/data_1048576.csv
nsys stats clue.nsys-rep
# Detailed metrics of each kernel
ncu -o clue ./build/cuda.out ../../data/data_1048576.csv
```

Open the `.nsys-rep` and `.ncu-rep` files in the Nsight Systems and Nsight Compute GUIs.

### AMD GPUs with ROCm

```bash
rocprofv3 --kernel-trace --stats -- ./build/hip.out ../../data/data_1048576.csv
```

The executable runs a single clustering, which includes the start-up of the device: for
GPU kernels, look at the kernel times rather than at the total time of the process.
