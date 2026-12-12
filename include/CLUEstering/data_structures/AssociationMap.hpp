/// @file AssociationMap.hpp
/// @brief Provides the AssociationMap class for managing associations between keys and values
/// @authors Simone Balducci, Felice Pantaleo, Marco Rovere, Wahid Redjeb, Aurora Perego, Francesco Giacomini

#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/core/detail/defines.hpp"
#include "CLUEstering/data_structures/AssociationMapView.hpp"
#include "CLUEstering/detail/concepts.hpp"
#include "CLUEstering/internal/alpaka/buffer.hpp"
#include "CLUEstering/internal/alpaka/default_allocator.hpp"

#include <alpaka/alpaka.hpp>
#include <concepts>
#include <span>

CLUE_NAMESPACE_BEGIN

template <concepts::device TDev>
class AssociationMap;
namespace internal {

  template <std::size_t Ndim, std::floating_point TData, clue::concepts::device TDev>
  class Tiles;

  template <clue::concepts::queue TQueue,
            clue::concepts::allocator TAllocator = clue::DefaultAllocator>
  auto make_associator(TQueue& queue,
                       std::span<const int32_t> associations,
                       const TAllocator& allocator = TAllocator{});
  auto make_associator(std::span<const int32_t> associations) -> AssociationMap<alpaka::DevCpu>;
}  // namespace internal

/// @brief The AssociationMap class is a data structure that maps keys to values.
/// It associates integer keys with integer values in ono-to-many or many-to-many associations.
///
/// @tparam TDev The device type to use for the allocation. Defaults to clue::Device.
template <concepts::device TDev = clue::Device>
class AssociationMap {
public:
  using key_type = int32_t;
  using mapped_type = int32_t;
  using value_type = std::pair<key_type, mapped_type>;
  using size_type = std::size_t;
  using iterator = mapped_type*;
  using const_iterator = const mapped_type*;
  using keys_container_type = device_buffer<TDev, key_type[]>;
  using mapped_container_type = device_buffer<TDev, mapped_type[]>;

  struct Extents {
    size_type keys;
    size_type values;
  };

  struct Containers {
    const keys_container_type& keys;
    const mapped_container_type& values;
  };

  /// @brief Construct an empty AssociationMap
  AssociationMap() = default;
  /// @brief Construct an AssociationMap with a specific number of elements and bins
  /// @param nelements The number of elements to allocate
  /// @param nbins The number of bins to allocate
  /// @note This constructor is only available for the CPU device
  AssociationMap(size_type nelements, size_type nbins)
    requires std::same_as<TDev, alpaka::DevCpu>;
  /// @brief Construct an AssociationMap with a specific number of elements and bins
  ///
  /// @param nelements The number of elements to allocate
  /// @param nbins The number of bins to allocate
  /// @param queue The queue to use for the allocation
  /// @param allocator The allocator to use for the device buffers
  template <concepts::queue TQueue, concepts::allocator TAllocator = DefaultAllocator>
  AssociationMap(size_type nelements,
                 size_type nbins,
                 TQueue& queue,
                 const TAllocator& allocator = TAllocator{});

  /// @brief Return the number of bins in the map
  ///
  /// @return The number of bins in the map
  auto size() const;
  /// @brief Return the extents of the internal buffers
  ///
  /// @return A struct containing the number of keys and values in the map
  auto extents() const;

  /// @brief Return iterator to the beginning of the content buffer
  /// @return An iterator to the beginning of the content buffer
  iterator begin();
  /// @brief Return const iterator to the beginning of the content buffer
  /// @return A const iterator to the beginning of the content buffer
  const_iterator begin() const;
  /// @brief Return const iterator to the beginning of the content buffer
  /// @return A const iterator to the beginning of the content buffer
  const_iterator cbegin() const;

  /// @brief Return iterator to the end of the content buffer
  /// @return An iterator to the end of the content buffer
  iterator end();
  /// @brief Return const iterator to the end of the content buffer
  /// @return A const iterator to the end of the content buffer
  const_iterator end() const;
  /// @brief Return const iterator to the end of the content buffer
  /// @return A const iterator to the end of the content buffer
  const_iterator cend() const;

  // TODO: the STL implementation for std::flat_multimap returns any element with the given key,
  // Should we do the same? Should we return the first element or return a pair that gives the entire range?
  // In the first case it would be equavalent to lower_bound, in the second case it would be equivalent to equal_range.
  iterator find(key_type key);
  const_iterator find(key_type key) const;

  /// @brief Return a span of values associated to a given key
  ///
  /// @param key The key to search for
  /// @return A span of values associated to the given key
  std::span<mapped_type> operator[](key_type key);
  /// @brief Return a const span of values associated to a given key
  ///
  /// @param key The key to search for
  /// @return A const span of values associated to the given key
  std::span<const mapped_type> operator[](key_type key) const;

  /// @brief Count the number of elements with the given key
  ///
  /// @param key The key to count
  /// @return The number of elements associated to a given key
  size_type count(key_type key) const;

  /// @brief Check if the map is empty
  ///
  /// @return True if the map is empty, false otherwise
  bool empty() const;

  /// @brief Check if the map has no elements associated to a given key
  ///
  /// @param key The key to check
  /// @return True if the map has no elements associated to the given key, false otherwise
  bool empty(key_type key) const;

  /// @brief Check if the map contains elements with a given key
  ///
  /// @param key The key to check
  /// @return True if the map contains elements with the given key, false otherwise
  bool contains(key_type key) const;

  /// @brief Get the iterator to the first element with a given key
  ///
  /// @param key The key to search for
  /// @return An iterator to the first element with the given key
  iterator lower_bound(key_type key);
  /// @brief Get the const iterator to the first element with a given key
  ///
  /// @param key The key to search for
  /// @return A const iterator to the first element with the given key
  const_iterator lower_bound(key_type key) const;

  /// @brief Get the iterator to the first element with a key greater than the given key
  ///
  /// @param key The key to search for
  /// @return An iterator to the first element with a key greater than the given key
  iterator upper_bound(key_type key);
  /// @brief Get the const iterator to the first element with a key greater than the given key
  ///
  /// @param key The key to search for
  /// @return A const iterator to the first element with a key greater than the given key
  const_iterator upper_bound(key_type key) const;

  /// @brief Get the range of elements with a given key
  ///
  /// @param key The key to search for
  /// @return A pair of iterators representing the range of elements with the given key
  std::pair<iterator, iterator> equal_range(key_type key);
  /// @brief Get the const range of elements with a given key
  ///
  /// @param key The key to search for
  /// @return A pair of const iterators representing the range of elements with the given key
  std::pair<const_iterator, const_iterator> equal_range(key_type key) const;

  /// @brief Get a const-reference to the underlying containers
  ///
  /// @return A Containers object
  Containers extract() const;

  /// @brief Sort the values of each bin in increasing order
  ///
  /// The device fill places the values of a bin in the order in which the threads reach an atomic
  /// counter, which changes between runs. After this call the content of each bin does not depend
  /// on that order. The cost does not depend on the size of the bins: one key per value, found by
  /// a binary search on the bin offsets, and one sort of the keys on the device.
  ///
  /// @tparam TAcc The accelerator type
  /// @param queue The queue on which the sorting is enqueued
  /// @param allocator The allocator of the temporary buffer of the keys
  template <concepts::accelerator TAcc,
            concepts::queue TQueue,
            concepts::allocator TAllocator = DefaultAllocator>
  ALPAKA_FN_HOST void sort_values(TQueue& queue, const TAllocator& allocator = TAllocator{});

  /// @brief Get the constant view of the association map
  /// @return A const reference to the AssociationMapView
  const AssociationMapView& view() const;
  /// @brief Get the view of the association map
  /// @return A reference to the AssociationMapView
  AssociationMapView& view();

private:
  device_buffer<TDev, mapped_type[]> m_indexes;
  device_buffer<TDev, key_type[]> m_offsets;
  AssociationMapView m_view;
  Extents m_extents;

  ALPAKA_FN_HOST void initialize(size_type nelements, size_type nbins)
    requires std::same_as<TDev, alpaka::DevCpu>;
  template <concepts::queue TQueue, concepts::allocator TAllocator = DefaultAllocator>
  ALPAKA_FN_HOST void initialize(size_type nelements,
                                 size_type nbins,
                                 TQueue& queue,
                                 const TAllocator& allocator = TAllocator{});

  ALPAKA_FN_HOST void reset(size_type nelements, size_type nbins);

  template <concepts::accelerator TAcc,
            typename TFunc,
            concepts::queue TQueue,
            concepts::allocator TAllocator = DefaultAllocator>
  ALPAKA_FN_HOST void fill(size_type size,
                           TFunc func,
                           TQueue& queue,
                           const TAllocator& allocator = TAllocator{});
  ALPAKA_FN_HOST void fill(std::span<const key_type> associations)
    requires std::same_as<TDev, alpaka::DevCpu>;
  template <concepts::accelerator TAcc,
            concepts::queue TQueue,
            concepts::allocator TAllocator = DefaultAllocator>
  ALPAKA_FN_HOST void fill(std::span<const key_type> associations,
                           TQueue& queue,
                           const TAllocator& allocator = TAllocator{});
  template <concepts::accelerator TAcc,
            concepts::queue TQueue,
            typename TFunc,
            concepts::allocator TAllocator = DefaultAllocator>
  ALPAKA_FN_HOST void fill_batch(TQueue& queue,
                                 size_type size,
                                 TFunc func,
                                 const auto& event_offsets,
                                 std::size_t max_event_size,
                                 const TAllocator& allocator = TAllocator{});

  // Sorts the values of each bin in increasing order, with one thread per value that counts the
  // smaller values of its bin: for small bins only
  template <concepts::accelerator TAcc,
            concepts::queue TQueue,
            concepts::allocator TAllocator = DefaultAllocator>
  ALPAKA_FN_HOST void sort_bins(TQueue& queue, const TAllocator& allocator = TAllocator{});

  ALPAKA_FN_HOST const auto& indexes() const;
  ALPAKA_FN_HOST auto& indexes();

  ALPAKA_FN_HOST const device_buffer<TDev, int32_t[]>& offsets() const;
  ALPAKA_FN_HOST device_buffer<TDev, int32_t[]>& offsets();

#ifndef CLUE_BUILD_DOXYGEN
  template <std::size_t Ndim, std::floating_point TData, concepts::device _TDev>
  friend class internal::Tiles;

  template <concepts::queue _TQueue, concepts::allocator _TAllocator>
  friend auto clue::internal::make_associator(_TQueue&,
                                              std::span<const int32_t>,
                                              const _TAllocator&);
  friend auto clue::internal::make_associator(std::span<const int32_t>)
      -> AssociationMap<alpaka::DevCpu>;
#endif
};

using AssociationMapHost = AssociationMap<alpaka::DevCpu>;

CLUE_NAMESPACE_END

#include "CLUEstering/data_structures/detail/AssociationMap.hpp"
