# Throughput benchmark

Measures how many events per second CLUEstering processes when many independent events are
clustered concurrently, on the CPU, on an NVIDIA GPU or on both at the same time.

## What it does

`throughput.out` generates `nEvents` random 3D events, each of `nPoints` points in
`nClusters` Gaussian clusters plus 10% noise (one seed per event, so the events are all
different). It then starts:

- `nCpuThreads` CPU workers, each running the serial backend in its own TBB task;
- `nGpuStreams` GPU workers, each with its own CUDA queue and device buffers.

All the workers take the next event from a shared atomic counter until no events are left,
so faster workers process more events. Every worker reuses its own `clue::Clusterer` and
device buffer, and waits for its event to finish before taking the next one. The time is
measured from the start of the workers to the end of the last event (event generation and
worker set-up are excluded), and the result is printed as

```
Throughput = <events per second> events/s
```

The parameters of the clustering are fixed: `dc = 1.5`, `rhoc = 10`, `outlier = 1.5`. The
number of dimensions is fixed at compile time by `NDIM` in `worker.hpp` (3 by default).

### Code structure

- `worker.cpp` contains the code that runs on one backend. It is compiled twice, into the
  shared libraries `libserial.so` (serial CPU) and `libcuda.so` (CUDA), whose functions are in
  the `serial` and `cuda` namespaces (`defines.hpp` picks the namespace from the backend).
- `worker.hpp` declares the interface of the two libraries: `createWorker`, `processEvent`
  and `destroyWorker`, which take the events through the plain `EventView` struct.
- `main.cpp` generates the events, schedules them on the workers and measures the
  throughput. It links both libraries, so the two backends run in the same process.

## Building

Besides the common requirements, this benchmark needs TBB. It does not use Google
Benchmark.

```bash
cd benchmark/throughput
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

The CUDA library is built, and the GPU workers enabled, when CMake finds a CUDA compiler.
It is compiled for the architectures 8.0 and 9.0 (`CUDA_ARCHITECTURES` in
`cuda/CMakeLists.txt`): add the one of your GPU if it is not in the list. Without CUDA,
running with `nGpuStreams > 0` prints an error and exits.

## Running

```bash
./build/throughput.out <nCpuThreads> <nGpuStreams> <nEvents> <nPoints> <nClusters>
```

For example:

```bash
# CPU only, 16 threads, 1000 events of 2^14 points in 20 clusters
./build/throughput.out 16 0 1000 16384 20
# GPU only, 4 streams
./build/throughput.out 0 4 1000 16384 20
# CPU and GPU together
./build/throughput.out 16 4 1000 16384 20
```

Use enough events to keep all the workers busy for at least a few seconds, and repeat each
measurement several times to estimate its spread.

## Plotting

`plot.py` draws one line per CSV file (`size,avg,std`) with the dataset size on the x axis
(see the [main README](../README.md#plotting) for the options). The executable prints one
number per run, so the CSV files have to be filled by a script that runs it for every
size, for example:

```bash
echo "size,avg,std" > gpu.csv
for n in 1024 2048 4096 8192 16384 32768 65536; do
  for i in $(seq 10); do
    ./build/throughput.out 0 4 1000 $n 20 | awk '{print $3}'
  done | awk -v n=$n '{s+=$1; ss+=$1*$1} END {m=s/NR; print n "," m "," sqrt(ss/NR-m*m)}' >> gpu.csv
done
python3 plot.py cpu gpu cpu_gpu --log --save --name=throughput.png
```

The y-axis label of `plot.py` says "Execution time (ms)": change it in the script when
plotting throughputs.
