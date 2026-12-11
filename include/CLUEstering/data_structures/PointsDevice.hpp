/// @file PointsDevice.hpp
/// @brief Provides the PointsDevice class for managing points on a device
/// @authors Simone Balducci, Felice Pantaleo, Marco Rovere, Wahid Redjeb, Aurora Perego, Francesco Giacomini

#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/core/detail/defines.hpp"
#include "CLUEstering/data_structures/internal/PointsCommon.hpp"
#include "CLUEstering/detail/concepts.hpp"
#include "CLUEstering/internal/alpaka/buffer.hpp"
#include "CLUEstering/internal/alpaka/default_allocator.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <alpaka/alpaka.hpp>

CLUE_NAMESPACE_BEGIN

template <std::size_t Ndim, std::floating_point TData>
class PointsHost;

namespace internal {

  // Checks that the first NBuffers arguments are pointers and that the last one is an allocator
  template <std::size_t NBuffers, typename... TArgs>
    requires(sizeof...(TArgs) == NBuffers + 1)
  consteval bool buffers_then_allocator() {
    using Args = std::tuple<std::remove_cvref_t<TArgs>...>;
    return []<std::size_t... Ids>(std::index_sequence<Ids...>) {
      return (concepts::pointer<std::tuple_element_t<Ids, Args>> && ...);
    }(std::make_index_sequence<NBuffers>{}) &&
           concepts::allocator<std::tuple_element_t<NBuffers, Args>>;
  }

}  // namespace internal

/// @brief The PointsDevice class is a data structure that manages points on a device.
/// It provides methods to allocate, access, and manipulate points in device memory.
///
/// @tparam Ndim The number of dimensions of the points to manage
/// @tparam TData The data type for the point coordinates and weights
/// @tparam TDev The device type to use for the allocation. Defaults to clue::Device.
template <std::size_t Ndim, std::floating_point TData = float, concepts::device TDev = clue::Device>
class PointsDevice : public internal::points_interface<PointsDevice<Ndim, TData, TDev>> {
public:
  static_assert(std::is_same_v<TData, std::remove_reference_t<TData>>,
                "Points' data must be a non-reference type");

  using element_type = TData;
  using value_type = std::remove_cv_t<TData>;

private:
  device_buffer<TDev, std::byte[]> m_buffer;
  std::optional<device_buffer<TDev, value_type[]>> m_uncertainty_buffer;
  std::array<std::optional<device_buffer<TDev, value_type[]>>, Ndim> m_sigma_buffers;
  std::optional<device_buffer<TDev, std::uint32_t[]>> m_tags_buffer;
  std::optional<device_buffer<TDev, value_type[]>> m_delta_buffer;
  PointsView<Ndim, element_type> m_view;
  std::optional<std::size_t> m_nclusters;
  std::int32_t m_size;
  bool m_clustered = false;

public:
  /// @brief Construct a PointsDevice object
  ///
  /// @param queue The queue to use for the device operations
  /// @param n_points The number of points to allocate
  /// @param allocator The allocator to use for the device buffers
  template <concepts::queue TQueue, concepts::allocator TAllocator = DefaultAllocator>
  PointsDevice(TQueue& queue, std::int32_t n_points, const TAllocator& allocator = TAllocator{});

  /// @brief Construct a PointsDevice object with a pre-allocated buffer
  ///
  /// @param queue The queue to use for the device operations
  /// @param n_points The number of points
  /// @param buffer The buffer to use for the points
  /// @param allocator The allocator to use for the internal buffers of the algorithm. The
  /// buffers provided by the user are not allocated through it
  /// @throws std::invalid_argument If a buffer is smaller than needed for n_points points
  template <concepts::queue TQueue, concepts::allocator TAllocator = DefaultAllocator>
  PointsDevice(TQueue& queue,
               std::int32_t n_points,
               std::span<std::byte> buffer,
               const TAllocator& allocator = TAllocator{});

  /// @brief Constructs a container for the points allocated on the device using interleaved data
  ///
  /// @param queue The queue to use for the device operations
  /// @param n_points The number of points
  /// @param input The pre-allocated buffer containing interleaved coordinates and weights
  /// @param output The pre-allocated buffer to store the cluster indexes
  /// @param allocator The allocator to use for the internal buffers of the algorithm. The
  /// buffers provided by the user are not allocated through it
  /// @note The input buffer must contain the coordinates and weights in an SoA format
  /// @throws std::invalid_argument If a buffer is smaller than needed for n_points points
  template <concepts::queue TQueue, concepts::allocator TAllocator = DefaultAllocator>
  PointsDevice(TQueue& queue,
               std::int32_t n_points,
               std::span<element_type> input,
               std::span<int> output,
               const TAllocator& allocator = TAllocator{});

  /// @brief Constructs a container for the points allocated on the device using separate
  /// coordinate and weight buffers
  ///
  /// @param queue The queue to use for the device operations
  /// @param n_points The number of points
  /// @param coordinates The pre-allocated buffer containing the coordinates
  /// @param weights The pre-allocated buffer containing the weights
  /// @param output The pre-allocated buffer to store the cluster indexes
  /// @param allocator The allocator to use for the internal buffers of the algorithm. The
  /// buffers provided by the user are not allocated through it
  /// @note The coordinates buffer must have a size of n_points * Ndim
  /// @throws std::invalid_argument If a buffer is smaller than needed for n_points points
  template <concepts::queue TQueue, concepts::allocator TAllocator = DefaultAllocator>
  PointsDevice(TQueue& queue,
               std::int32_t n_points,
               std::span<element_type> coordinates,
               std::span<element_type> weights,
               std::span<int> output,
               const TAllocator& allocator = TAllocator{});

  /// @brief Constructs a container for the points allocated on the device using interleaved data
  ///
  /// @param queue The queue to use for the device operations
  /// @param n_points The number of points
  /// @param input The pre-allocated buffer containing interleaved coordinates and weights
  /// @param output The pre-allocated buffer to store the cluster indexes
  /// @param allocator The allocator to use for the internal buffers of the algorithm. The
  /// buffers provided by the user are not allocated through it
  /// @note The input buffer must contain the coordinates and weights in an SoA format
  template <concepts::queue TQueue, concepts::allocator TAllocator = DefaultAllocator>
  PointsDevice(TQueue& queue,
               std::int32_t n_points,
               element_type* input,
               int* output,
               const TAllocator& allocator = TAllocator{});

  /// @brief Constructs a container for the points allocated on the device using separate
  /// coordinate and weight buffers
  ///
  /// @param queue The queue to use for the device operations
  /// @param n_points The number of points
  /// @param coordinates The pre-allocated buffer containing the coordinates
  /// @param weights The pre-allocated buffer containing the weights
  /// @param output The pre-allocated buffer to store the cluster indexes
  /// @param allocator The allocator to use for the internal buffers of the algorithm. The
  /// buffers provided by the user are not allocated through it
  /// @note The coordinates buffer must have a size of n_points * Ndim
  template <concepts::queue TQueue, concepts::allocator TAllocator = DefaultAllocator>
  PointsDevice(TQueue& queue,
               std::int32_t n_points,
               element_type* coordinates,
               element_type* weights,
               int* output,
               const TAllocator& allocator = TAllocator{});

  /// @brief Construct a PointsDevice object from separate pre-allocated buffers
  ///
  /// @param queue The queue to use for the device operations
  /// @param n_points The number of points
  /// @param buffers The Ndim coordinate buffers, followed by the weights and the cluster indexes
  template <concepts::queue TQueue, concepts::pointer... TBuffers>
    requires(sizeof...(TBuffers) == Ndim + 2 and Ndim > 1)
  PointsDevice(TQueue& queue, std::int32_t n_points, TBuffers... buffers);

  /// @overload
  /// @brief Construct a PointsDevice object from separate pre-allocated buffers
  ///
  /// @param queue The queue to use for the device operations
  /// @param n_points The number of points
  /// @param args The Ndim coordinate buffers, the weights and the cluster indexes, followed by
  /// the allocator to use for the internal buffers of the algorithm. The buffers provided by
  /// the user are not allocated through it
  template <concepts::queue TQueue, typename... TArgs>
    requires(sizeof...(TArgs) == Ndim + 3 and Ndim > 1 and
             internal::buffers_then_allocator<Ndim + 2, TArgs...>())
  PointsDevice(TQueue& queue, std::int32_t n_points, TArgs&&... args);

  PointsDevice(const PointsDevice&) = delete;
  PointsDevice& operator=(const PointsDevice&) = delete;
  PointsDevice(PointsDevice&&) = default;
  PointsDevice& operator=(PointsDevice&&) = default;
  ~PointsDevice() = default;

#ifdef CLUE_BUILD_DOXYGEN
  /// @brief Returns the number of points
  /// @return The number of points
  ALPAKA_FN_HOST auto size() const;
  /// @brief Returns the coordinates of the points for a specific dimension as a const span
  /// @param dim The dimension for which to get the coordinates
  /// @return A const span of the coordinates for the specified dimension
  ALPAKA_FN_HOST auto coords(size_t dim) const;
  /// @brief Returns the coordinates of the points for a specific dimension as a span
  /// @param dim The dimension for which to get the coordinates
  /// @return A span of the coordinates for the specified dimension
  ALPAKA_FN_HOST auto coords(size_t dim);
  /// @brief Returns the weights of the points as a const span
  /// @return A const span of the weights of the points
  ALPAKA_FN_HOST auto weights() const;
  /// @brief Returns the weights of the points as a span
  /// @return A span of the weights of the points
  ALPAKA_FN_HOST auto weights();
  /// @brief Returns the cluster indexes of the points as a const span
  /// @return A const span of the cluster indexes of the points
  ALPAKA_FN_HOST auto clusterIndexes() const;
  /// @brief Returns the cluster indexes of the points as a span
  /// @return A span of the cluster indexes of the points
  ALPAKA_FN_HOST auto clusterIndexes();
  /// @brief Indicates whether the points have been clustered
  /// @return True if the points have been clustered, false otherwise
  ALPAKA_FN_HOST auto clustered() const;
  /// @brief Returns the view of the points
  /// @return A const reference to the PointsView structure containing the points data
  ALPAKA_FN_HOST const auto& view() const;
  /// @brief Returns the view of the points
  /// @return A reference to the PointsView structure containing the points data
  ALPAKA_FN_HOST auto& view();
#endif

  /// @brief Teturns the cluster properties of the points
  ///
  /// @return The number of clusters reconstructed
  /// @note This value is lazily evaluated and cached upon the first call
  ALPAKA_FN_HOST const auto& n_clusters();

  /// @brief Sets the uncertainty on the local density estimation for each point
  ///
  /// @param density_uncertainty A span containing the uncertainty values for each point
  /// @note The uncertainty gets multiplied to the `min_density` parameter
  void set_density_uncertainty(std::span<const element_type> density_uncertainty);

  /// @brief Sets the per-point coordinate sigma for the given dimension
  ///
  /// @param dim The dimension index (must be less than Ndim)
  /// @param uncertainty A span of sigma values, one per point
  void set_sigma(std::size_t dim, std::span<const element_type> uncertainty);

  /// @brief Sets the per-point coordinate sigma for all dimensions at once
  ///
  /// @param uncertainties One contiguous range per dimension, in dimension order
  template <std::ranges::contiguous_range... Containers>
    requires(sizeof...(Containers) == Ndim)
  void set_sigmas(Containers&&... uncertainties) {
    auto containers_tuple = std::forward_as_tuple(std::forward<Containers>(uncertainties)...);
    meta::apply<Ndim>([&]<std::size_t Dim>() {
      auto& c = std::get<Dim>(containers_tuple);
      set_sigma(Dim, std::span<const element_type>(c.data(), c.size()));
    });
  }

  /// @brief Sets a persistent identifier for each point, independent of its position in the array
  ///
  /// @param tags A span containing one identifier per point
  /// @note Used as a deterministic tie-breaker in place of the raw array index, for cases where
  /// the order of the points is not guaranteed to be stable (e.g. when produced by an upstream
  /// parallel/concurrent stage)
  void set_tags(std::span<const std::uint32_t> tags);

private:
  inline static constexpr std::size_t Ndim_ = Ndim;

  void mark_clustered() { m_clustered = true; }

#ifndef CLUE_BUILD_DOXYGEN
  friend struct internal::points_interface<PointsDevice<Ndim, TData, TDev>>;
#endif
};

template <std::size_t Ndim, std::floating_point TData = float>
using ConstPointsDevice = PointsDevice<Ndim, std::add_const_t<TData>>;

CLUE_NAMESPACE_END

#include "CLUEstering/data_structures/detail/PointsDevice.hpp"
