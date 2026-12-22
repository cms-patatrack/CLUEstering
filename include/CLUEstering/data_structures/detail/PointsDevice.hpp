
#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/data_structures/PointsDevice.hpp"
#include "CLUEstering/data_structures/detail/DeviceViewPartition.hpp"
#include "CLUEstering/data_structures/internal/BufferSizeChecks.hpp"
#include "CLUEstering/data_structures/internal/PointsCommon.hpp"
#include "CLUEstering/detail/concepts.hpp"
#include "CLUEstering/internal/algorithm/reduce/reduce.hpp"
#include "CLUEstering/internal/alpaka/buffer.hpp"
#include "CLUEstering/internal/alpaka/default_allocator.hpp"
#include "CLUEstering/internal/nostd/maximum.hpp"

#include <alpaka/alpaka.hpp>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <tuple>
#include <utility>

CLUE_NAMESPACE_BEGIN

namespace internal {

  template <std::size_t Ndim, std::floating_point TElement, typename TTuple, std::size_t... Ids>
  inline void partition_device_view(PointsView<Ndim, TElement>& view,
                                    std::byte* alloc_buffer,
                                    std::int32_t n_points,
                                    const TTuple& buffers,
                                    std::index_sequence<Ids...>) {
    soa::device::partitionSoAView(view, alloc_buffer, n_points, std::get<Ids>(buffers)...);
  }

}  // namespace internal

template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
template <concepts::queue TQueue, concepts::allocator TAllocator>
inline PointsDevice<Ndim, TData, TDev>::PointsDevice(TQueue& queue,
                                                     int32_t n_points,
                                                     const TAllocator& allocator)
    : m_buffer{internal::alloc_device_buffer<std::byte>(
          queue, soa::device::computeSoASize<Ndim, value_type>(n_points), allocator)},
      m_view{},
      m_size{n_points} {
  soa::device::partitionSoAView(m_view, m_buffer.data(), n_points);
}

template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
template <concepts::queue TQueue, concepts::allocator TAllocator>
inline PointsDevice<Ndim, TData, TDev>::PointsDevice(TQueue& queue,
                                                     int32_t n_points,
                                                     std::span<std::byte> buffer,
                                                     const TAllocator& allocator)
    : m_buffer{internal::alloc_device_buffer<std::byte>(
          queue, 3 * n_points * sizeof(value_type), allocator)},
      m_view{},
      m_size{n_points} {
  internal::check_n_points(n_points, "PointsDevice");
  internal::check_buffer_size(buffer.size(),
                              internal::external_soa_bytes<Ndim, value_type>(n_points),
                              "points",
                              "PointsDevice");
  soa::device::partitionSoAView(m_view, m_buffer.data(), buffer.data(), n_points);
}

template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
template <concepts::queue TQueue, concepts::allocator TAllocator>
inline PointsDevice<Ndim, TData, TDev>::PointsDevice(TQueue& queue,
                                                     int32_t n_points,
                                                     std::span<element_type> input,
                                                     std::span<int> output,
                                                     const TAllocator& allocator)
    : m_buffer{internal::alloc_device_buffer<std::byte>(
          queue, 3 * n_points * sizeof(value_type), allocator)},
      m_view{},
      m_size{n_points} {
  internal::check_n_points(n_points, "PointsDevice");
  const auto n = static_cast<std::size_t>(n_points);
  internal::check_buffer_size(input.size(), (Ndim + 1) * n, "input", "PointsDevice");
  internal::check_buffer_size(output.size(), n, "output", "PointsDevice");
  soa::device::partitionSoAView(m_view, m_buffer.data(), n_points, input, output);
}

template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
template <concepts::queue TQueue, concepts::allocator TAllocator>
inline PointsDevice<Ndim, TData, TDev>::PointsDevice(TQueue& queue,
                                                     int32_t n_points,
                                                     std::span<element_type> coordinates,
                                                     std::span<element_type> weights,
                                                     std::span<int> output,
                                                     const TAllocator& allocator)
    : m_buffer{internal::alloc_device_buffer<std::byte>(
          queue, 3 * n_points * sizeof(value_type), allocator)},
      m_view{},
      m_size{n_points} {
  internal::check_n_points(n_points, "PointsDevice");
  const auto n = static_cast<std::size_t>(n_points);
  internal::check_buffer_size(coordinates.size(), Ndim * n, "coordinates", "PointsDevice");
  internal::check_buffer_size(weights.size(), n, "weights", "PointsDevice");
  internal::check_buffer_size(output.size(), n, "output", "PointsDevice");
  soa::device::partitionSoAView(m_view, m_buffer.data(), n_points, coordinates, weights, output);
}

template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
template <concepts::queue TQueue, concepts::allocator TAllocator>
inline PointsDevice<Ndim, TData, TDev>::PointsDevice(
    TQueue& queue, int32_t n_points, element_type* input, int* output, const TAllocator& allocator)
    : m_buffer{internal::alloc_device_buffer<std::byte>(
          queue, 3 * n_points * sizeof(value_type), allocator)},
      m_view{},
      m_size{n_points} {
  soa::device::partitionSoAView(m_view, m_buffer.data(), n_points, input, output);
}

template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
template <concepts::queue TQueue, concepts::allocator TAllocator>
inline PointsDevice<Ndim, TData, TDev>::PointsDevice(TQueue& queue,
                                                     int32_t n_points,
                                                     element_type* coordinates,
                                                     element_type* weights,
                                                     int* output,
                                                     const TAllocator& allocator)
    : m_buffer{internal::alloc_device_buffer<std::byte>(
          queue, 3 * n_points * sizeof(value_type), allocator)},
      m_view{},
      m_size{n_points} {
  soa::device::partitionSoAView(m_view, m_buffer.data(), n_points, coordinates, weights, output);
}

template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
template <concepts::queue TQueue, concepts::pointer... TBuffers>
  requires(sizeof...(TBuffers) == Ndim + 2 and Ndim > 1)
inline PointsDevice<Ndim, TData, TDev>::PointsDevice(TQueue& queue,
                                                     int32_t n_points,
                                                     TBuffers... buffers)
    : PointsDevice(queue, n_points, buffers..., DefaultAllocator{}) {}

template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
template <concepts::queue TQueue, typename... TArgs>
  requires(sizeof...(TArgs) == Ndim + 3 and Ndim > 1 and
           internal::buffers_then_allocator<Ndim + 2, TArgs...>())
inline PointsDevice<Ndim, TData, TDev>::PointsDevice(TQueue& queue,
                                                     int32_t n_points,
                                                     TArgs&&... args)
    : m_buffer{internal::alloc_device_buffer<std::byte>(
          queue,
          3 * n_points * sizeof(value_type),
          std::get<Ndim + 2>(std::forward_as_tuple(args...)))},
      m_view{},
      m_size{n_points} {
  internal::partition_device_view(m_view,
                                  m_buffer.data(),
                                  n_points,
                                  std::forward_as_tuple(args...),
                                  std::make_index_sequence<Ndim + 2>{});
}

template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
ALPAKA_FN_HOST inline const auto& PointsDevice<Ndim, TData, TDev>::n_clusters() {
  assert(m_clustered &&
         "The points have to be clustered before the cluster properties can be accessed");
  if (!m_nclusters.has_value()) {
    auto cluster_ids = this->clusterIndexes();
    m_nclusters = internal::algorithm::reduce(cluster_ids.data(),
                                              cluster_ids.data() + cluster_ids.size(),
                                              std::numeric_limits<int32_t>::lowest(),
                                              clue::nostd::maximum<int32_t>{}) +
                  1;
  }

  return m_nclusters.value();
}

template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
inline void PointsDevice<Ndim, TData, TDev>::set_density_uncertainty(
    std::span<const element_type> density_uncertainty) {
  assert(density_uncertainty.size() == static_cast<size_t>(m_size) &&
         "The size of the density uncertainty array must match the number of points");
  m_view.m_density_uncertainty = density_uncertainty.data();
}

template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
inline void PointsDevice<Ndim, TData, TDev>::set_sigma(std::size_t dim,
                                                       std::span<const element_type> uncertainty) {
  assert(dim < Ndim && "Dimension out of range in set_sigma");
  assert(uncertainty.size() == static_cast<size_t>(m_size) &&
         "The size of the coordinate uncertainty array must match the number of points");
  m_view.m_sigmas[dim] = uncertainty.data();
}

template <std::size_t Ndim, std::floating_point TData, concepts::device TDev>
inline void PointsDevice<Ndim, TData, TDev>::set_tags(std::span<const std::uint32_t> tags) {
  assert(tags.size() == static_cast<size_t>(m_size) &&
         "The size of the tags array must match the number of points");
  m_view.m_tags = tags.data();
}

CLUE_NAMESPACE_END
