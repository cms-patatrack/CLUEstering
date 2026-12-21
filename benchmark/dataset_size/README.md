# Dataset size benchmark

Measures how the execution time of a full clustering grows with the number of points.

## What it does

`main.cpp` defines a single Google Benchmark, `BM_clustering<2>`, which runs on 2D datasets of
2^10, 2^11, ..., 2^19 points. For every iteration it:

1. generates a random dataset with `clue::utils::generateRandomData`: 20 Gaussian clusters
   (standard deviation 1) with centres drawn uniformly in [-100, 100], plus 10% of uniform
   noise, all points with weight 1;
2. runs `clue::Clusterer<2>::make_clusters` with `dc = 1.5`, `rhoc = 10`, `outlier = 1.5`.

Only step 2 is timed: the creation of the queue, the allocation of the host and device
buffers and the generation of the data are excluded with `PauseTiming`/`ResumeTiming`. The
measured time therefore includes the host-to-device copy, the clustering and the copy of
the results back to the host.

This is the benchmark the CI runs on GPU machines to compare a pull request against the
latest release (see the [main README](../README.md#benchmarks-in-the-ci)).

## Building

```bash
cd benchmark/dataset_size
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

This builds `serial.out` and `threads.out`, plus `tbb.out`, `openmp.out`, `cuda.out`,
`hip.out`, `sycl_cpu.out` and `sycl_gpu.out` when the corresponding backend is available.
`cuda.out` and `hip.out` are built only if `nvidia-smi` or `rocm-smi` find a GPU, and
`cuda.out` is compiled for the architecture of the GPU in the machine (`native`).

## Running

```bash
./build/serial.out
./build/cuda.out --benchmark_repetitions=10 --benchmark_report_aggregates_only=true
```

To save the results:

```bash
./build/openmp.out --benchmark_format=json --benchmark_out=openmp.json
```

## Plotting

`plot.py` draws the execution time (ms) against the dataset size, one line per CSV file
(`size,avg,std`, see the [main README](../README.md#plotting) for the format and for how to
convert the JSON output):

```bash
python3 plot.py serial openmp tbb cuda --log --save --name=dataset_size.png
```
