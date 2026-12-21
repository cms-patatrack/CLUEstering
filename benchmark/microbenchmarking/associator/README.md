# Associator microbenchmark

Measures the construction of the associator, the internal data structure that CLUEstering
uses to map keys to lists of elements (for example clusters to their points), on its own,
outside of the clustering.

## What it does

`associator_build.cpp` defines two Google Benchmarks, which build an associator from an array
of `n` associations, with `n` from 2^10 to 2^20. Each element is associated to key 0 or 1
depending on whether its index is odd or even, so there are two keys with `n/2` elements
each.

- **`BM_BuildBinaryAssociatorCPU`** builds it on the host from a `std::vector<int>`, with
  `clue::internal::make_associator(associations)`.
- **`BM_BuildBinaryAssociatorAlpaka`** builds it on the device of the backend from a device
  buffer, with `clue::internal::make_associator(queue, span)`.

Only the construction is timed: the creation of the queue, the allocation of the buffers and
the copy of the associations to the device are excluded.

## Building

```bash
cd benchmark/microbenchmarking/associator
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

This builds `serial.out`, and `tbb.out`, `openmp.out` and `cuda.out` when the backend is
available (`cuda.out` only if `nvidia-smi` finds a GPU). The SYCL build is disabled.

## Running

```bash
./build/serial.out
./build/cuda.out --benchmark_filter=Alpaka
./build/cuda.out --benchmark_format=json --benchmark_out=cuda.json
```

`BM_BuildBinaryAssociatorCPU` does the same work in every executable, so it serves as a
reference for the device version.
