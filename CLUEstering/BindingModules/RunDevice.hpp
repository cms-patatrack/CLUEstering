#pragma once

#include "Run.hpp"
#include <alpaka/alpaka.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace clue::bindings {

  // DLPack device type of the memory used by the backend
#if defined(ALPAKA_ACC_GPU_CUDA_ENABLED)
  using backend_device = nb::device::cuda;
#elif defined(ALPAKA_ACC_GPU_HIP_ENABLED)
  using backend_device = nb::device::rocm;
#else
  using backend_device = nb::device::cpu;
#endif

  // Copies a strided matrix into a contiguous structure of arrays, one column after the other,
  // converting the values to the output type. The strides are in elements.
  struct KernelGatherColumns {
    template <typename TAcc, typename TIn, typename TOut>
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  const TIn* in,
                                  TOut* out,
                                  std::size_t n_rows,
                                  std::size_t n_cols,
                                  std::int64_t row_stride,
                                  std::int64_t col_stride) const {
      for (auto i : alpaka::uniformElements(acc, n_rows * n_cols)) {
        const auto row = static_cast<std::int64_t>(i % n_rows);
        const auto col = static_cast<std::int64_t>(i / n_rows);
        out[i] = static_cast<TOut>(in[row * row_stride + col * col_stride]);
      }
    }
  };

  struct KernelFill {
    template <typename TAcc, typename T>
    ALPAKA_FN_ACC void operator()(const TAcc& acc, T* out, std::size_t size, T value) const {
      for (auto i : alpaka::uniformElements(acc, size)) {
        out[i] = value;
      }
    }
  };

  inline constexpr std::size_t gather_block_size = 256;

  template <typename T, typename TArray>
  bool has_dtype(const TArray& array) {
    return array.dtype() == nb::dtype<T>();
  }

  // Enqueues the copy of a matrix of shape (n_rows, n_cols), or of a vector if n_cols is 1, from
  // the device memory of array into out, as a structure of arrays of floats
  template <typename TQueue, typename TArray>
  void gather_columns(TQueue& queue,
                      const TArray& array,
                      float* out,
                      std::size_t n_rows,
                      std::size_t n_cols,
                      const std::string& name) {
    const auto row_stride = array.stride(0);
    const auto col_stride = array.ndim() > 1 ? array.stride(1) : std::int64_t{0};
    const auto blocks = clue::nostd::ceil_div(n_rows * n_cols, gather_block_size);
    const auto workdiv = clue::make_workdiv<clue::internal::Acc>(blocks, gather_block_size);
    auto launch = [&]<typename TIn>() {
      alpaka::exec<clue::internal::Acc>(queue,
                                        workdiv,
                                        KernelGatherColumns{},
                                        static_cast<const TIn*>(array.data()),
                                        out,
                                        n_rows,
                                        n_cols,
                                        row_stride,
                                        col_stride);
    };
    if (has_dtype<float>(array)) {
      launch.template operator()<float>();
    } else if (has_dtype<double>(array)) {
      launch.template operator()<double>();
    } else {
      throw std::invalid_argument(name + " must contain float32 or float64 values");
    }
  }

  // An array is used in place as a column of floats, or as a structure of arrays, if it contains
  // float32 values with consecutive rows and consecutive columns
  template <typename TArray>
  bool is_float_soa(const TArray& array) {
    if (!has_dtype<float>(array) || array.stride(0) != 1)
      return false;
    return array.ndim() == 1 || array.shape(1) == 1 ||
           array.stride(1) == static_cast<std::int64_t>(array.shape(0));
  }

  template <typename TArray, typename TReference>
  void check_device(const TArray& array, const TReference& reference, const std::string& name) {
    if (array.device_type() != reference.device_type() ||
        array.device_id() != reference.device_id()) {
      throw std::invalid_argument(name + " must be on the same device as the coordinates");
    }
  }

}  // namespace clue::bindings

namespace ALPAKA_BACKEND {

  template <std::floating_point TInput, std::size_t Ndim, clue::concepts::convolutional_kernel Kernel>
  void run_device(TInput dc,
                  TInput rhoc,
                  TInput dm,
                  TInput seed_dc,
                  std::vector<uint8_t>&& wrapped,
                  clue::PointsDevice<Ndim, TInput>& d_points,
                  const std::optional<std::span<uint32_t>>& batch_sample_sizes,
                  const Kernel& kernel,
                  const clue::bindings::MetricDescriptor<TInput>& metric_desc,
                  std::optional<TInput> merge_threshold,
                  clue::Queue& queue) {
    clue::Clusterer<Ndim, TInput> algo(dc, rhoc, dm, seed_dc);
    algo.setWrappedCoordinates(std::move(wrapped));
    algo.setMergeThreshold(merge_threshold);

    clue::internal::apply_metric<Ndim>(metric_desc, [&](auto&& metric) {
      if (batch_sample_sizes.has_value()) [[unlikely]] {
        algo.make_clusters(queue, d_points, batch_sample_sizes.value(), metric, kernel);
      } else [[likely]] {
        algo.make_clusters(queue, d_points, metric, kernel);
      }
    });
  }

  // Same as mainRunSeparate, with the coordinates and the weights in the memory of the backend's
  // device. The coordinates have shape (n_points, Ndim): a float32 array in Fortran order is used
  // in place, any other one is copied on the device into a structure of arrays of floats. The
  // weights can be on the same device as the coordinates or on the host, and if they are None all
  // the points have weight 1. The outputs are NumPy arrays on the host.
  template <template <typename T> typename Kernel>
    requires clue::concepts::convolutional_kernel<Kernel<float>>
  void mainRunDevice(float dc,
                     float rhoc,
                     float dm,
                     float seed_dc,
                     std::vector<uint8_t> wrapped,
                     nb::ndarray<clue::bindings::backend_device, nb::ndim<2>> coordinates,
                     std::optional<nb::ndarray<nb::ndim<1>>> weights,
                     nb::ndarray<int, nb::numpy, nb::ndim<1>, nb::c_contig> results,
                     nb::ndarray<float, nb::numpy, nb::ndim<1>, nb::c_contig> rho,
                     nb::ndarray<float, nb::numpy, nb::ndim<1>, nb::c_contig> delta,
                     nb::ndarray<int, nb::numpy, nb::ndim<1>, nb::c_contig> nearest_higher,
                     const Kernel<float>& kernel,
                     std::optional<nb::ndarray<uint32_t, nb::numpy>> batch_sample_sizes,
                     const clue::bindings::MetricDescriptor<float>& metric_desc,
                     std::optional<float> merge_threshold) {
    namespace cb = clue::bindings;

    const auto n_points = coordinates.shape(0);
    const auto ndim = coordinates.shape(1);
    if (n_points == 0) {
      throw std::invalid_argument("The coordinates must contain at least one point");
    }
    if (n_points > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument("The number of points must fit in a 32-bit integer");
    }
    if (results.shape(0) != n_points || rho.shape(0) != n_points || delta.shape(0) != n_points ||
        nearest_higher.shape(0) != n_points ||
        (weights.has_value() && weights->shape(0) != n_points)) {
      throw std::invalid_argument(
          "The coordinates, the weights and the outputs must have the same number of points");
    }
    // weights on the host of a GPU backend, which are copied to the device. With a CPU backend the
    // host memory is the device memory, so they are used like the coordinates.
    const auto host_weights = weights.has_value() &&
                              weights->device_type() == nb::device::cpu::value &&
                              cb::backend_device::value != nb::device::cpu::value;
    if (weights.has_value() && !host_weights) {
      cb::check_device(*weights, coordinates, "The weights");
    }
    if (host_weights && (!cb::has_dtype<float>(*weights) || weights->stride(0) != 1)) {
      throw std::invalid_argument("The weights on the host must be a contiguous float32 array");
    }
    const auto batch_sample_sizes_span = as_span(batch_sample_sizes);

    auto queue = clue::get_queue(static_cast<std::size_t>(coordinates.device_id()));
    // nanobind calls __dlpack__ without a stream, so the library that produced the arrays can
    // still be writing them on one of its queues: wait for all the work on the device
    alpaka::wait(alpaka::getDev(queue));

    const auto supported = dispatch_ndim(static_cast<int>(ndim), [&]<std::size_t N>() {
      using buffer_t = decltype(clue::internal::alloc_device_buffer<float>(queue, n_points));

      std::optional<buffer_t> coords_buffer;
      auto* coords = static_cast<float*>(coordinates.data());
      if (!cb::is_float_soa(coordinates)) {
        coords_buffer.emplace(clue::internal::alloc_device_buffer<float>(queue, n_points * N));
        coords = coords_buffer->data();
        cb::gather_columns(queue, coordinates, coords, n_points, N, "The coordinates");
      }

      std::optional<buffer_t> weights_buffer;
      float* d_weights = nullptr;
      if (weights.has_value() && !host_weights && cb::is_float_soa(*weights)) {
        d_weights = static_cast<float*>(weights->data());
      } else {
        weights_buffer.emplace(clue::internal::alloc_device_buffer<float>(queue, n_points));
        d_weights = weights_buffer->data();
        if (!weights.has_value()) {
          const auto blocks = clue::nostd::ceil_div(n_points, cb::gather_block_size);
          alpaka::exec<clue::internal::Acc>(
              queue,
              clue::make_workdiv<clue::internal::Acc>(blocks, cb::gather_block_size),
              cb::KernelFill{},
              d_weights,
              n_points,
              1.f);
        } else if (host_weights) {
          alpaka::memcpy(
              queue,
              alpaka::createView(queue, d_weights, n_points),
              alpaka::createView(clue::host, static_cast<const float*>(weights->data()), n_points));
        } else {
          cb::gather_columns(queue, *weights, d_weights, n_points, 1, "The weights");
        }
      }

      auto d_results = clue::internal::alloc_device_buffer<int>(queue, n_points);
      clue::PointsDevice<N, float> d_points(queue,
                                            static_cast<int32_t>(n_points),
                                            std::span<float>(coords, n_points * N),
                                            std::span<float>(d_weights, n_points),
                                            std::span<int>(d_results.data(), n_points));
      clue::internal::store_device_details(queue, d_points);

      run_device<float, N, Kernel<float>>(dc,
                                          rhoc,
                                          dm,
                                          seed_dc,
                                          std::move(wrapped),
                                          d_points,
                                          batch_sample_sizes_span,
                                          kernel,
                                          metric_desc,
                                          merge_threshold,
                                          queue);

      const auto& view = d_points.view();
      auto copy = [&](auto* dst, const auto* src) {
        alpaka::memcpy(queue,
                       alpaka::createView(clue::host, dst, n_points),
                       alpaka::createView(queue, src, n_points));
      };
      copy(results.data(), view.m_cluster_index);
      copy(rho.data(), view.m_rho);
      copy(delta.data(), view.m_delta);
      copy(nearest_higher.data(), view.m_nearest_higher);
      alpaka::wait(queue);
    });
    if (!supported) [[unlikely]] {
      throw std::invalid_argument("The Python interface only supports up to 4 dimensions");
    }
  }

  // Registers mainRunDevice for the kernels. The outputs are written in place, so they must not be
  // converted, which would write them into a temporary copy. Neither are the coordinates and the
  // weights, which would otherwise be copied to the host.
  inline void defMainRunDevice(nb::module_& m) {
    auto def = [&]<template <typename T> typename Kernel>() {
      m.def("mainRunDevice",
            &mainRunDevice<Kernel>,
            nb::arg("dc"),
            nb::arg("rhoc"),
            nb::arg("dm"),
            nb::arg("seed_dc"),
            nb::arg("wrapped"),
            nb::arg("coordinates").noconvert(),
            nb::arg("weights").noconvert().none(),
            nb::arg("results").noconvert(),
            nb::arg("rho").noconvert(),
            nb::arg("delta").noconvert(),
            nb::arg("nearest_higher").noconvert(),
            nb::arg("kernel"),
            nb::arg("batch_sample_sizes").none(),
            nb::arg("metric"),
            nb::arg("merge_threshold").none());
    };
    def.template operator()<clue::FlatKernel>();
    def.template operator()<clue::ExponentialKernel>();
    def.template operator()<clue::GaussianKernel>();
  }

}  // namespace ALPAKA_BACKEND
