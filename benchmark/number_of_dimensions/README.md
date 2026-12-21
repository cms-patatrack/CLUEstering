# Number of dimensions benchmark

Measures how the execution time of a full clustering depends on the number of dimensions of
the points.

## What it does

`main.cpp` registers the same benchmark as [`dataset_size`](../dataset_size/README.md),
`BM_clustering<Ndim>`, for every number of dimensions from 1 to 10, and runs each one on
datasets of 2^10, 2^11, ..., 2^19 points: 100 measurements in total.

For every iteration it generates 20 Gaussian clusters (standard deviation 1, centres uniform
in [-100, 100]^Ndim) plus 10% of uniform noise, and times only the call to
`clue::Clusterer<Ndim>::make_clusters` with `dc = 1.5`, `rhoc = 10`, `outlier = 1.5`. The
parameters are the same in every dimension, so with more dimensions the points are sparser
and the clusters found change: the benchmark measures the cost of the algorithm, not the
quality of the clustering.

## Building

```bash
cd benchmark/number_of_dimensions
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

The executables are the same as in [`dataset_size`](../dataset_size/README.md): `serial.out`, `threads.out`,
`tbb.out`, `openmp.out`, `cuda.out`, `hip.out`, `sycl_cpu.out` and `sycl_gpu.out`, depending
on the backends available. Every dimension is a separate template instantiation, so the
build takes longer than for `dataset_size`.

## Running

Running everything takes a while, especially on the serial backend. Use
`--benchmark_filter` to select some dimensions or sizes:

```bash
# All dimensions and sizes
./build/cuda.out
# Only 3D
./build/cuda.out --benchmark_filter='BM_clustering<3>/'
# Only the largest dataset, for every dimension
./build/cuda.out --benchmark_filter='/524288$'
# Save the results
./build/cuda.out --benchmark_format=json --benchmark_out=cuda.json
```

This benchmark has no plotting script; the `plot.py` of
[`dataset_size`](../dataset_size/README.md#plotting) can draw one line per dimension once
each dimension is saved in its own CSV file.
