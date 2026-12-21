# CLUEstering benchmarks

This folder contains the benchmarks used to measure the performance of the CLUEstering
C++ library on the different alpaka backends (serial CPU, C++ threads, TBB, OpenMP, CUDA,
HIP and SYCL).

Each benchmark is a standalone CMake project: it is configured and built from its own
folder, and it includes the library headers directly from `../../include`, so it always
measures the version of the library in the current checkout.

## Overview

| Benchmark | What it measures | Framework |
|-----------|------------------|-----------|
| [`dataset_size`](dataset_size/README.md) | Execution time of a full clustering as a function of the number of points (2D, 2^10 to 2^19 points) | Google Benchmark |
| [`number_of_dimensions`](number_of_dimensions/README.md) | Execution time as a function of the number of points, for every number of dimensions from 1 to 10 | Google Benchmark |
| [`batched`](batched/README.md) | 1000 small events clustered one by one against the same events clustered in a single batched call | Google Benchmark |
| [`throughput`](throughput/README.md) | Events per second when many events are processed concurrently by CPU threads and GPU streams | Custom executable |
| [`profiling`](profiling/README.md) | A single clustering of an input file, meant to be run under a profiler (`perf`, Nsight Systems, ...) | None |
| [`microbenchmarking/associator`](microbenchmarking/associator/README.md) | Construction of the internal associator data structure, on the host and on the device | Google Benchmark |

The `utils/generation.hpp` header contains the random data generators shared by the
benchmarks (Gaussian clusters on top of uniform noise, optionally with energies).

## Requirements

All benchmarks need:

- CMake 3.16 or newer;
- a C++20 compiler;
- Boost 1.75 or newer;
- [Google Benchmark](https://github.com/google/benchmark) (except `throughput` and `profiling`),
  for example `dnf install google-benchmark-devel` or `apt install libbenchmark-dev`;
- alpaka 2.2.0: if it is not found on the system, CMake downloads it with `FetchContent`.

The backends are enabled depending on what is available on the machine:

| Executable | Backend | Built when |
|------------|---------|------------|
| `serial.out` | CPU, serial | always |
| `threads.out` | CPU, `std::thread` | always (not in `microbenchmarking`) |
| `tbb.out` | CPU, TBB | TBB is found |
| `openmp.out` | CPU, OpenMP | OpenMP is found |
| `cuda.out` | NVIDIA GPU, CUDA | a CUDA compiler is found (and, for most benchmarks, `nvidia-smi` lists a GPU) |
| `hip.out` | AMD GPU, HIP | a HIP compiler is found (and, for most benchmarks, `rocm-smi` lists a GPU) |
| `sycl_cpu.out`, `sycl_gpu.out` | SYCL (Intel oneAPI) | `icpx`, the SYCL headers and oneDPL are found (not in `batched` and `microbenchmarking`) |

`throughput` is the exception: it builds a single `throughput.out` executable, see its README.

## Building and running

The steps are the same for every Google Benchmark based benchmark:

```bash
cd benchmark/<benchmark>
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/serial.out
```

The build type defaults to `Release`. `-DCMAKE_BUILD_TYPE=Debug` enables the library's debug
checks and the address sanitizer, so its timings are not meaningful.

The usual Google Benchmark options work on all the `*.out` executables, for example:

```bash
# Run only some of the benchmarks
./build/cuda.out --benchmark_filter='BM_clustering<3>'
# Repeat each measurement and report mean, median and standard deviation
./build/cuda.out --benchmark_repetitions=10 --benchmark_report_aggregates_only=true
# Save the results to a file
./build/cuda.out --benchmark_format=json --benchmark_out=cuda.json
```

## Plotting

`dataset_size`, `batched` and `throughput` contain a `plot.py` script that draws one line per
CSV file. Each CSV file must have three columns:

```
size,avg,std
1024,0.698796,0.00662476
2048,0.772688,0.00901028
```

where `size` is the value on the x axis and `avg`/`std` the mean and standard deviation of the
measurement. The scripts take the file names without the `.csv` extension:

```bash
python3 plot.py serial openmp cuda --title="CLUEstering, 2D" --log --save --name=comparison.png
```

| Option | Effect |
|--------|--------|
| `--save` | save the plot instead of showing it |
| `--name=<file>` | name of the saved file (default `comparison.pdf`) |
| `--title=<title>` | title of the plot |
| `--log` | logarithmic y axis |
| `--ylabel=<label>` | label of the y axis (only `batched/plot.py`) |

The Google Benchmark executables do not write this format directly. This snippet converts the
JSON output of a run made with `--benchmark_repetitions` into it, in milliseconds:

```python
import json, sys
from collections import defaultdict

scale = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}
rows = defaultdict(dict)
for b in json.load(open(sys.argv[1]))["benchmarks"]:
    if b.get("run_type") != "aggregate" or b["aggregate_name"] not in ("mean", "stddev"):
        continue
    size = b["run_name"].split("/")[-1]
    rows[size][b["aggregate_name"]] = b["real_time"] * scale[b["time_unit"]]

with open(sys.argv[2], "w") as out:
    out.write("size,avg,std\n")
    for size, v in rows.items():
        out.write(f"{size},{v['mean']},{v['stddev']}\n")
```

```bash
python3 to_csv.py cuda.json cuda.csv
```

## Benchmarks in the CI

The `dataset_size` benchmark runs on GPU machines in the CI
(`.github/workflows/benchmark-nvidia-gpu.yml` and `benchmark-amd-gpu.yml`). On a pull request,
a maintainer starts it by commenting `/benchmark-gpu`: the workflow runs the benchmark on the
pull request and on the latest release tag, compares them with
`.github/scripts/compare_benchmarks.py` and posts the report as a comment.
