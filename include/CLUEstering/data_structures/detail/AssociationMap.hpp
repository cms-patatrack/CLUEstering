
#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/internal/alpaka/devices.hpp"
#include "CLUEstering/data_structures/AssociationMap.hpp"
#include "CLUEstering/data_structures/AssociationMapView.hpp"
#include "CLUEstering/detail/concepts.hpp"
#include "CLUEstering/internal/alpaka/buffer.hpp"
#include "CLUEstering/internal/alpaka/work_division.hpp"
#include "CLUEstering/internal/algorithm/scan/scan.hpp"
#include "CLUEstering/internal/algorithm/sort/sort.hpp"

#include <alpaka/alpaka.hpp>
#include <cassert>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

CLUE_NAMESPACE_BEGIN

namespace detail {

  template <typename TFunc>
  struct KernelComputeAssociations {
    template <typename TAcc>
      requires(alpaka::Dim<TAcc>::value == 1)
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  size_t size,
                                  int32_t* associations,
                                  TFunc func) const {
      for (auto i : alpaka::uniformElements(acc, size)) {
        associations[i] = func(i);
      }
    }
    template <typename TAcc>
      requires(alpaka::Dim<TAcc>::value == 2)
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  int32_t* associations,
                                  TFunc func,
                                  const auto* event_offsets,
                                  std::size_t max_event_size,
                                  std::size_t /* blocks_per_event */) const {
      for (auto event : alpaka::uniformElementsAlong<0u>(acc)) {
        for (auto local_idx : alpaka::uniformElementsAlong<1u>(acc, max_event_size)) {
          auto global_idx = event_offsets[event] + local_idx;
          if (global_idx < event_offsets[event + 1])
            associations[global_idx] = func(global_idx, event);
        }
      }
    }
  };

  struct KernelComputeAssociationSizes {
    template <typename TAcc>
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  const int32_t* associations,
                                  int32_t* bin_sizes,
                                  size_t size) const {
      for (auto i : alpaka::uniformElements(acc, size)) {
        if (associations[i] >= 0)
          alpaka::atomicAdd(acc, &bin_sizes[associations[i]], 1);
      }
    }
  };

  struct KernelFillAssociator {
    template <typename TAcc>
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  int32_t* indexes,
                                  const int32_t* point_bin_map,
                                  int32_t* temp_offsets,
                                  [[maybe_unused]] std::size_t nbins,
                                  std::size_t npoints) const {
      for (auto i : alpaka::uniformElements(acc, npoints)) {
        const auto binId = point_bin_map[i];
        if (binId >= 0) {
          assert(static_cast<std::size_t>(binId) < nbins);
          auto prev = alpaka::atomicAdd(acc, &temp_offsets[binId], 1);
          assert(static_cast<std::size_t>(prev) < npoints);
          indexes[prev] = i;
        }
      }
    }
  };

  // The bin b with offsets[b] <= slot < offsets[b + 1], for a slot before offsets[nbins]
  ALPAKA_FN_ACC inline std::size_t bin_of_slot(const int32_t* offsets,
                                               std::size_t nbins,
                                               std::size_t slot) {
    std::size_t lo = 0;
    std::size_t hi = nbins;
    while (hi - lo > 1) {
      const auto mid = lo + (hi - lo) / 2;
      if (static_cast<std::size_t>(offsets[mid]) <= slot)
        lo = mid;
      else
        hi = mid;
    }
    return lo;
  }

  // Per value slot: writes its value to sorted at the position of its rank in its bin, the number
  // of smaller values in the same bin. Equal values are ranked by slot, so every position is
  // written once. The slots after the last bin are copied unchanged. One thread reads its whole bin, so the depth grows as the size of the
  // largest bin and the work as the sum of the squares of the bin sizes: for small bins only.
  struct KernelRankSortBins {
    template <typename TAcc>
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  const int32_t* indexes,
                                  const int32_t* offsets,
                                  std::size_t nbins,
                                  std::size_t nvalues,
                                  int32_t* sorted) const {
      const auto filled = static_cast<std::size_t>(offsets[nbins]);
      for (auto slot : alpaka::uniformElements(acc, nvalues)) {
        const auto value = indexes[slot];
        if (slot >= filled) {
          sorted[slot] = value;
          continue;
        }
        const auto bin = bin_of_slot(offsets, nbins, slot);
        const auto begin = offsets[bin];
        const auto end = offsets[bin + 1];
        int32_t rank = 0;
        for (auto k = begin; k < end; ++k) {
          const auto other = indexes[k];
          rank += other < value || (other == value && static_cast<std::size_t>(k) < slot);
        }
        sorted[begin + rank] = value;
      }
    }
  };

  // Per value slot: the key (bin << 32 | value) of the value in the slot, or the largest key for the
  // slots after the last bin, so that the sort keeps them at the end.
  struct KernelBinValueKeys {
    template <typename TAcc>
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  const int32_t* indexes,
                                  const int32_t* offsets,
                                  std::size_t nbins,
                                  std::size_t nvalues,
                                  uint64_t* keys) const {
      const auto filled = static_cast<std::size_t>(offsets[nbins]);
      for (auto slot : alpaka::uniformElements(acc, nvalues)) {
        if (slot >= filled) {
          keys[slot] = std::numeric_limits<uint64_t>::max();
          continue;
        }
        const auto bin = bin_of_slot(offsets, nbins, slot);
        keys[slot] = (static_cast<uint64_t>(bin) << 32) | static_cast<uint32_t>(indexes[slot]);
      }
    }
  };

  // Per filled value slot: the value of the sorted key
  struct KernelValuesFromKeys {
    template <typename TAcc>
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  int32_t* indexes,
                                  const int32_t* offsets,
                                  std::size_t nbins,
                                  const uint64_t* keys) const {
      const auto filled = static_cast<std::size_t>(offsets[nbins]);
      for (auto slot : alpaka::uniformElements(acc, filled)) {
        indexes[slot] = static_cast<int32_t>(keys[slot] & 0xffffffffu);
      }
    }
  };

}  // namespace detail

template <concepts::device TDev>
inline AssociationMap<TDev>::AssociationMap(size_type nelements, size_type nbins)
  requires std::same_as<TDev, alpaka::DevCpu>
    : m_indexes{alpaka::allocMappedBuf<mapped_type>(host, alpaka::PlatformCpu{}, nelements)},
      m_offsets{alpaka::allocMappedBuf<key_type>(host, alpaka::PlatformCpu{}, nbins + 1)},
      m_view{},
      m_extents{nbins, nelements} {
  m_view.m_indexes = m_indexes.data();
  m_view.m_offsets = m_offsets.data();
  m_view.m_extents = {nbins, nelements};

  std::memset(m_offsets.data(), 0, (nbins + 1) * sizeof(key_type));
}

template <concepts::device TDev>
template <concepts::queue TQueue, concepts::allocator TAllocator>
inline AssociationMap<TDev>::AssociationMap(size_type nelements,
                                            size_type nbins,
                                            TQueue& queue,
                                            const TAllocator& allocator)
    : m_indexes{internal::alloc_device_buffer<mapped_type>(queue, nelements, allocator)},
      m_offsets{internal::alloc_device_buffer<key_type>(queue, nbins + 1, allocator)},
      m_view{},
      m_extents{nbins, nelements} {
  m_view.m_indexes = m_indexes.data();
  m_view.m_offsets = m_offsets.data();
  m_view.m_extents = {nbins, nelements};

  alpaka::memset(queue, m_indexes, 0);
  alpaka::memset(queue, m_offsets, 0);
}

template <concepts::device TDev>
inline auto AssociationMap<TDev>::extents() const {
  return m_extents;
}

template <concepts::device TDev>
ALPAKA_FN_HOST inline const auto& AssociationMap<TDev>::indexes() const {
  return m_indexes;
}

template <concepts::device TDev>
AssociationMap<TDev>::iterator AssociationMap<TDev>::begin() {
  return iterator{m_indexes.data()};
}
template <concepts::device TDev>
AssociationMap<TDev>::const_iterator AssociationMap<TDev>::begin() const {
  return const_iterator{m_indexes.data()};
}
template <concepts::device TDev>
AssociationMap<TDev>::const_iterator AssociationMap<TDev>::cbegin() const {
  return const_iterator{m_indexes.data()};
}

template <concepts::device TDev>
AssociationMap<TDev>::iterator AssociationMap<TDev>::end() {
  return iterator{m_indexes.data() + m_offsets[m_extents.keys]};
}
template <concepts::device TDev>
AssociationMap<TDev>::const_iterator AssociationMap<TDev>::end() const {
  return const_iterator{m_indexes.data() + m_offsets[m_extents.keys]};
}
template <concepts::device TDev>
AssociationMap<TDev>::const_iterator AssociationMap<TDev>::cend() const {
  return const_iterator{m_indexes.data() + m_offsets[m_extents.keys]};
}

template <concepts::device TDev>
std::span<typename AssociationMap<TDev>::mapped_type> AssociationMap<TDev>::operator[](
    key_type key) {
  if (key < 0 || key >= static_cast<key_type>(m_extents.keys)) {
    throw std::out_of_range("Key out of range in call to AssociationMap::operator[].");
  }
  return std::span<typename AssociationMap<TDev>::mapped_type>{
      m_indexes.data() + m_offsets[key],
      static_cast<std::size_t>(m_offsets[key + 1] - m_offsets[key])};
}
template <concepts::device TDev>
std::span<const typename AssociationMap<TDev>::mapped_type> AssociationMap<TDev>::operator[](
    key_type key) const {
  if (key < 0 || key >= static_cast<key_type>(m_extents.keys)) {
    throw std::out_of_range("Key out of range in call to AssociationMap::operator[].");
  }
  return std::span<const typename AssociationMap<TDev>::mapped_type>{
      m_indexes.data() + m_offsets[key],
      static_cast<std::size_t>(m_offsets[key + 1] - m_offsets[key])};
}

template <concepts::device TDev>
AssociationMap<TDev>::size_type AssociationMap<TDev>::count(key_type key) const {
  if (key < 0 || key >= static_cast<key_type>(m_extents.keys)) {
    throw std::out_of_range("Key out of range in call to AssociationMap::count.");
  }
  return m_offsets[key + 1] - m_offsets[key];
}

template <concepts::device TDev>
bool AssociationMap<TDev>::empty() const {
  return m_extents.keys == 0;
}

template <concepts::device TDev>
bool AssociationMap<TDev>::empty(key_type key) const {
  if (key < 0 || key >= static_cast<key_type>(m_extents.keys)) {
    throw std::out_of_range("Key out of range in call to AssociationMap::empty.");
  }
  return m_offsets[key + 1] == m_offsets[key];
}

template <concepts::device TDev>
bool AssociationMap<TDev>::contains(key_type key) const {
  if (key < 0 || key >= static_cast<key_type>(m_extents.keys)) {
    throw std::out_of_range("Key out of range in call to AssociationMap::contains.");
  }
  return m_offsets[key + 1] > m_offsets[key];
}

template <concepts::device TDev>
AssociationMap<TDev>::iterator AssociationMap<TDev>::lower_bound(key_type key) {
  if (key < 0 || key >= static_cast<key_type>(m_extents.keys)) {
    throw std::out_of_range("Key out of range in call to AssociationMap::lower_bound.");
  }
  return iterator{m_indexes.data() + m_offsets[key]};
}
template <concepts::device TDev>
AssociationMap<TDev>::const_iterator AssociationMap<TDev>::lower_bound(key_type key) const {
  if (key < 0 || key >= static_cast<key_type>(m_extents.keys)) {
    throw std::out_of_range("Key out of range in call to AssociationMap::lower_bound.");
  }
  return const_iterator{m_indexes.data() + m_offsets[key]};
}

template <concepts::device TDev>
AssociationMap<TDev>::iterator AssociationMap<TDev>::upper_bound(key_type key) {
  if (key < 0 || key >= static_cast<key_type>(m_extents.keys)) {
    throw std::out_of_range("Key out of range in call to AssociationMap::upper_bound.");
  }
  return iterator{m_indexes.data() + m_offsets[key + 1]};
}
template <concepts::device TDev>
AssociationMap<TDev>::const_iterator AssociationMap<TDev>::upper_bound(key_type key) const {
  if (key < 0 || key >= static_cast<key_type>(m_extents.keys)) {
    throw std::out_of_range("Key out of range in call to AssociationMap::upper_bound.");
  }
  return const_iterator{m_indexes.data() + m_offsets[key + 1]};
}

template <concepts::device TDev>
std::pair<typename AssociationMap<TDev>::iterator, typename AssociationMap<TDev>::iterator>
AssociationMap<TDev>::equal_range(key_type key) {
  if (key < 0 || key >= static_cast<key_type>(m_extents.keys)) {
    throw std::out_of_range("Key out of range in call to AssociationMap::equal_range.");
  }
  return {iterator{m_indexes.data() + m_offsets[key]},
          iterator{m_indexes.data() + m_offsets[key + 1]}};
}
template <concepts::device TDev>
std::pair<typename AssociationMap<TDev>::const_iterator,
          typename AssociationMap<TDev>::const_iterator>
AssociationMap<TDev>::equal_range(key_type key) const {
  if (key < 0 || key >= static_cast<key_type>(m_extents.keys)) {
    throw std::out_of_range("Key out of range in call to AssociationMap::equal_range.");
  }
  return {const_iterator{m_indexes.data() + m_offsets[key]},
          const_iterator{m_indexes.data() + m_offsets[key + 1]}};
}

template <concepts::device TDev>
inline AssociationMap<TDev>::Containers AssociationMap<TDev>::extract() const {
  return Containers{m_offsets, m_indexes};
}

template <concepts::device TDev>
inline const AssociationMapView& AssociationMap<TDev>::view() const {
  return m_view;
}

template <concepts::device TDev>
inline AssociationMapView& AssociationMap<TDev>::view() {
  return m_view;
}

template <concepts::device TDev>
inline ALPAKA_FN_HOST void AssociationMap<TDev>::initialize(size_type nelements, size_type nbins)
  requires std::same_as<TDev, alpaka::DevCpu>
{
  m_indexes = alpaka::allocMappedBuf<int32_t>(host, alpaka::PlatformCpu{}, nelements);
  m_offsets = alpaka::allocMappedBuf<int32_t>(host, alpaka::PlatformCpu{}, nbins + 1);
  m_extents = {nbins, nelements};

  m_view.m_indexes = m_indexes.data();
  m_view.m_offsets = m_offsets.data();
  m_view.m_extents = {nbins, nelements};
}

template <concepts::device TDev>
template <concepts::queue TQueue, concepts::allocator TAllocator>
inline ALPAKA_FN_HOST void AssociationMap<TDev>::initialize(size_type nelements,
                                                            size_type nbins,
                                                            TQueue& queue,
                                                            const TAllocator& allocator) {
  m_indexes = internal::alloc_device_buffer<int32_t>(queue, nelements, allocator);
  m_offsets = internal::alloc_device_buffer<int32_t>(queue, nbins + 1, allocator);
  m_extents = {nbins, nelements};

  m_view.m_indexes = m_indexes.data();
  m_view.m_offsets = m_offsets.data();
  m_view.m_extents = {nbins, nelements};
}

template <concepts::device TDev>
inline ALPAKA_FN_HOST void AssociationMap<TDev>::reset(size_type nelements, size_type nbins) {
  m_extents = {nbins, nelements};
  m_view.m_extents = {nbins, nelements};
}

template <concepts::device TDev>
inline auto AssociationMap<TDev>::size() const {
  return m_extents.keys;
}

template <concepts::device TDev>
ALPAKA_FN_HOST inline auto& AssociationMap<TDev>::indexes() {
  return m_indexes;
}

template <concepts::device TDev>
ALPAKA_FN_HOST inline const device_buffer<TDev, int32_t[]>& AssociationMap<TDev>::offsets() const {
  return m_offsets;
}
template <concepts::device TDev>
ALPAKA_FN_HOST inline device_buffer<TDev, int32_t[]>& AssociationMap<TDev>::offsets() {
  return m_offsets;
}

template <concepts::device TDev>
template <concepts::accelerator TAcc,
          typename TFunc,
          concepts::queue TQueue,
          concepts::allocator TAllocator>
ALPAKA_FN_HOST inline void AssociationMap<TDev>::fill(size_type npoints,
                                                      TFunc func,
                                                      TQueue& queue,
                                                      const TAllocator& allocator) {
  if (m_extents.keys == 0)
    return;

  auto point_bin_map = internal::alloc_device_buffer<int32_t>(queue, npoints, allocator);

  const auto blocksize = 512;
  const auto gridsize = divide_up_by(npoints, blocksize);
  const auto workdiv = make_workdiv<TAcc>(gridsize, blocksize);
  alpaka::exec<TAcc>(queue,
                     workdiv,
                     detail::KernelComputeAssociations<TFunc>{},
                     npoints,
                     point_bin_map.data(),
                     func);

  auto sizes_buffer = internal::alloc_device_buffer<int32_t>(queue, m_extents.keys, allocator);
  alpaka::memset(queue, sizes_buffer, 0);
  alpaka::exec<TAcc>(queue,
                     workdiv,
                     detail::KernelComputeAssociationSizes{},
                     point_bin_map.data(),
                     sizes_buffer.data(),
                     npoints);

  auto temp_offsets = internal::alloc_device_buffer<int32_t>(queue, m_extents.keys + 1, allocator);
  alpaka::memset(queue, temp_offsets, 0u, 1u);
  internal::algorithm::inclusive_scan(
      queue, sizes_buffer.data(), sizes_buffer.data() + m_extents.keys, temp_offsets.data() + 1);
  alpaka::memcpy(
      queue, alpaka::createView(queue, m_offsets.data(), m_extents.keys + 1), temp_offsets);
  alpaka::exec<TAcc>(queue,
                     workdiv,
                     detail::KernelFillAssociator{},
                     m_indexes.data(),
                     point_bin_map.data(),
                     temp_offsets.data(),
                     m_extents.keys,
                     npoints);
}

template <concepts::device TDev>
ALPAKA_FN_HOST void AssociationMap<TDev>::fill(std::span<const key_type> associations)
  requires std::same_as<TDev, alpaka::DevCpu>
{
  if (m_extents.keys == 0 || m_extents.values == 0)
    return;

  std::vector<key_type> sizes(m_extents.keys, 0);
  std::for_each(associations.begin(), associations.end(), [&](key_type key) {
    if (key >= 0) {
      sizes[key]++;
    }
  });

  std::vector<key_type> temporary_keys(m_extents.keys + 1);
  temporary_keys[0] = 0;
  std::inclusive_scan(sizes.begin(), sizes.end(), temporary_keys.begin() + 1);
  std::copy(temporary_keys.data(), temporary_keys.data() + m_extents.keys + 1, m_offsets.data());
  for (auto i = 0u; i < associations.size(); ++i) {
    if (associations[i] >= 0) {
      auto& offset = temporary_keys[associations[i]];
      m_indexes[offset] = i;
      ++offset;
    }
  }
}

template <concepts::device TDev>
template <concepts::accelerator TAcc, concepts::queue TQueue, concepts::allocator TAllocator>
ALPAKA_FN_HOST inline void AssociationMap<TDev>::fill(std::span<const key_type> associations,
                                                      TQueue& queue,
                                                      const TAllocator& allocator) {
  if (m_extents.keys == 0 || m_extents.values == 0)
    return;
  const auto blocksize = 512;
  const auto gridsize = divide_up_by(associations.size(), blocksize);
  const auto workdiv = make_workdiv<TAcc>(gridsize, blocksize);

  auto sizes_buffer = internal::alloc_device_buffer<key_type>(queue, m_extents.keys, allocator);
  alpaka::memset(queue, sizes_buffer, 0);
  alpaka::exec<TAcc>(queue,
                     workdiv,
                     detail::KernelComputeAssociationSizes{},
                     associations.data(),
                     sizes_buffer.data(),
                     associations.size());

  auto temp_offsets = internal::alloc_device_buffer<key_type>(queue, m_extents.keys + 1, allocator);
  alpaka::memset(queue, temp_offsets, 0u, 1u);

  internal::algorithm::inclusive_scan(
      queue, sizes_buffer.data(), sizes_buffer.data() + m_extents.keys, temp_offsets.data() + 1);

  alpaka::memcpy(
      queue, alpaka::createView(queue, m_offsets.data(), m_extents.keys + 1), temp_offsets);
  alpaka::exec<TAcc>(queue,
                     workdiv,
                     detail::KernelFillAssociator{},
                     m_indexes.data(),
                     associations.data(),
                     temp_offsets.data(),
                     m_extents.keys,
                     associations.size());
  alpaka::wait(queue);
}

template <concepts::device TDev>
template <concepts::accelerator TAcc,
          concepts::queue TQueue,
          typename TFunc,
          concepts::allocator TAllocator>
ALPAKA_FN_HOST inline void AssociationMap<TDev>::fill_batch(TQueue& queue,
                                                            size_type npoints,
                                                            TFunc func,
                                                            const auto& event_offsets,
                                                            std::size_t max_event_size,
                                                            const TAllocator& allocator) {
  if (m_extents.keys == 0 || m_extents.values == 0)
    return;

  auto point_bin_map = internal::alloc_device_buffer<int32_t>(queue, npoints, allocator);

  const auto blocksize = 256;
  const auto blocks_per_event = divide_up_by(max_event_size, blocksize);
  const auto batch_size = alpaka::getExtents(event_offsets)[0] - 1;
  const auto batch_workdiv =
      make_workdiv<internal::Acc2D>({batch_size, blocks_per_event}, {1, blocksize});
  alpaka::exec<internal::Acc2D>(queue,
                                batch_workdiv,
                                detail::KernelComputeAssociations<TFunc>{},
                                point_bin_map.data(),
                                func,
                                event_offsets.data(),
                                max_event_size,
                                blocks_per_event);

  auto bin_sizes_buffer = internal::alloc_device_buffer<int32_t>(queue, m_extents.keys, allocator);
  const auto workdiv = make_workdiv<TAcc>(divide_up_by(npoints, blocksize), blocksize);
  alpaka::memset(queue, bin_sizes_buffer, 0);
  alpaka::exec<TAcc>(queue,
                     workdiv,
                     detail::KernelComputeAssociationSizes{},
                     point_bin_map.data(),
                     bin_sizes_buffer.data(),
                     npoints);

  auto temp_offsets = internal::alloc_device_buffer<int32_t>(queue, m_extents.keys + 1, allocator);
  alpaka::memset(queue, temp_offsets, 0u, 1u);

  internal::algorithm::inclusive_scan(queue,
                                      bin_sizes_buffer.data(),
                                      bin_sizes_buffer.data() + m_extents.keys,
                                      temp_offsets.data() + 1);

  alpaka::memcpy(
      queue, alpaka::createView(queue, m_offsets.data(), m_extents.keys + 1), temp_offsets);
  alpaka::exec<TAcc>(queue,
                     workdiv,
                     detail::KernelFillAssociator{},
                     m_indexes.data(),
                     point_bin_map.data(),
                     temp_offsets.data(),
                     m_extents.keys,
                     npoints);
  alpaka::wait(queue);
}

template <concepts::device TDev>
template <concepts::accelerator TAcc, concepts::queue TQueue, concepts::allocator TAllocator>
ALPAKA_FN_HOST inline void AssociationMap<TDev>::sort_values(TQueue& queue,
                                                             const TAllocator& allocator) {
  if (m_extents.keys == 0 || m_extents.values == 0)
    return;
  const auto nvalues = m_extents.values;
  auto keys = internal::alloc_device_buffer<uint64_t>(queue, nvalues, allocator);
  const auto blocksize = 256;
  const auto workdiv = make_workdiv<TAcc>(divide_up_by(nvalues, blocksize), blocksize);
  alpaka::exec<TAcc>(queue,
                     workdiv,
                     detail::KernelBinValueKeys{},
                     m_indexes.data(),
                     m_offsets.data(),
                     m_extents.keys,
                     nvalues,
                     keys.data());
  internal::algorithm::sort(queue, keys.data(), keys.data() + nvalues);
  alpaka::exec<TAcc>(queue,
                     workdiv,
                     detail::KernelValuesFromKeys{},
                     m_indexes.data(),
                     m_offsets.data(),
                     m_extents.keys,
                     keys.data());
}

template <concepts::device TDev>
template <concepts::accelerator TAcc, concepts::queue TQueue, concepts::allocator TAllocator>
ALPAKA_FN_HOST inline void AssociationMap<TDev>::sort_bins(TQueue& queue,
                                                           const TAllocator& allocator) {
  if (m_extents.keys == 0 || m_extents.values == 0)
    return;
  const auto nvalues = m_extents.values;
  auto sorted = internal::alloc_device_buffer<int32_t>(queue, nvalues, allocator);
  const auto blocksize = 256;
  const auto workdiv = make_workdiv<TAcc>(divide_up_by(nvalues, blocksize), blocksize);
  alpaka::exec<TAcc>(queue,
                     workdiv,
                     detail::KernelRankSortBins{},
                     m_indexes.data(),
                     m_offsets.data(),
                     m_extents.keys,
                     nvalues,
                     sorted.data());
  alpaka::memcpy(queue,
                 alpaka::createView(alpaka::getDev(queue), m_indexes.data(), nvalues),
                 alpaka::createView(alpaka::getDev(queue), sorted.data(), nvalues));
}

CLUE_NAMESPACE_END
