# Batched benchmark

Compares two ways of clustering many small events on the same device: one call per event,
or a single batched call for all of them.

## What it does

`main.cpp` defines two Google Benchmarks, both running on the same 1000 2D events with
`dc = 1.5`, `rhoc = 10`, `outlier = 1.5`:

- **`BM_SingleEvents`** reads the 1000 events from `data/small_event_<i>.csv` and, in every
  iteration, clusters them one after the other with a new `clue::Clusterer<2>` per event,
  reusing the same device buffer.
- **`BM_Batched`** reads the same events from `data/small_events_batch.csv`, where they are
  concatenated, and clusters them with a single call to `make_clusters`, passing the size of
  each event (`n_points / 1000`, so all events must have the same number of points). Points of
  different events are never put in the same cluster.

Each benchmark runs for 100 iterations, and every iteration processes all 1000 events. The
time to read the files is not measured.

## Input data

The events are in the `data/batched_data.tar` archive, which must be extracted in the `data`
folder at the root of the repository before running:

```bash
cd data
tar xf batched_data.tar
```

This creates `small_event_0.csv`, ..., `small_event_999.csv` and `small_events_batch.csv`.

The folder of the events is fixed at configure time by the `CLUE_BENCHMARK_DATA_DIR` CMake
variable, which defaults to the `data` folder of the repository, so the executables can be run
from any folder. To read the events from another folder:

```bash
cmake -B build -DCLUE_BENCHMARK_DATA_DIR=/path/to/events
```

## Building

```bash
cd benchmark/batched
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

This builds `serial.out` and `threads.out`, plus `tbb.out`, `openmp.out`, `cuda.out` and
`hip.out` when the corresponding backend is available. `cuda.out` is compiled for the
architectures 7.5, 8.0 and 9.0 (`CUDA_ARCHITECTURES` in `cuda/CMakeLists.txt`): add the one of
your GPU if it is not in the list.

## Running

```bash
./build/cuda.out
./build/cuda.out --benchmark_filter=BM_Batched
```

The time reported is the time to process all 1000 events once.

## Plotting

`plot.py` draws one line per CSV file (`size,avg,std`) with the number of events on the
x axis, in log scale. The y axis is the execution time in ms by default; use `--ylabel` for
other quantities, such as the throughput:

```bash
python3 plot.py Single_events Batched --save --name=batched_vs_single.png
python3 plot.py Single_events_throughput Batched_throughput --ylabel="Throughput (events/s)" \
    --title="Batched vs concurrent, CUDA" --save --name=throughput.png
```

The `_throughput` suffix and the underscores are removed from the legend labels. The
benchmark in `main.cpp` always uses 1000 events: the measurements for other numbers of events
or several concurrent streams need a modified version of it.
