
#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/internal/alpaka/devices.hpp"
#include "CLUEstering/core/ConvolutionalKernel.hpp"
#include "CLUEstering/core/DistanceMetrics.hpp"
#include "CLUEstering/data_structures/PointsDevice.hpp"
#include "CLUEstering/data_structures/internal/PointsCommon.hpp"
#include "CLUEstering/data_structures/internal/SearchBox.hpp"
#include "CLUEstering/data_structures/internal/TilesView.hpp"
#include "CLUEstering/detail/make_array.hpp"
#include "CLUEstering/detail/concepts.hpp"
#include "CLUEstering/internal/algorithm/scan/scan.hpp"
#include "CLUEstering/internal/alpaka/buffer.hpp"
#include "CLUEstering/internal/alpaka/default_allocator.hpp"
#include "CLUEstering/internal/alpaka/work_division.hpp"
#include "CLUEstering/internal/nostd/ceil_div.hpp"
#include "CLUEstering/internal/math/math.hpp"

#include <alpaka/alpaka.hpp>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

CLUE_NAMESPACE_BEGIN
namespace detail {

  template <typename TAcc,
            std::size_t Ndim,
            std::size_t N_,
            std::floating_point TData,
            concepts::convolutional_kernel KernelType,
            concepts::distance_metric<Ndim> DistanceMetric,
            std::floating_point TPointsData = TData>
    requires std::same_as<std::remove_cv_t<TPointsData>, std::remove_cv_t<TData>>
  ALPAKA_FN_ACC void for_recursion(const TAcc& acc,
                                   std::array<int32_t, Ndim>& base_vec,
                                   const clue::SearchBoxBins<Ndim>& search_box,
                                   internal::TilesView<Ndim, TData>& tiles,
                                   PointsView<Ndim, TPointsData>& points,
                                   const KernelType& kernel,
                                   const std::array<TData, Ndim + 1>& coords_i,
                                   TData& rho_i,
                                   TData density_radius,
                                   const DistanceMetric& metric,
                                   int32_t point_id,
                                   std::size_t event = 0) {
    if constexpr (N_ == 0) {
      auto tile_idx = tiles.getGlobalBinByBin(base_vec, event);
      auto tile_size = tiles[tile_idx].size();

      for (auto tile_it = 0u; tile_it < tile_size; ++tile_it) {
        auto j = tiles[tile_idx][tile_it];
        assert(j >= 0 && j < points.size());

        const auto distance = [&]() -> TData {
          if constexpr (concepts::detail::view_distance_metric<DistanceMetric, Ndim>) {
            return metric(points, static_cast<std::size_t>(point_id), static_cast<std::size_t>(j));
          } else {
            return metric(coords_i, points[j]);
          }
        }();
        assert(distance >= TData{0});

        auto k = kernel(distance, point_id, j);
        assert(k >= TData{0});
        rho_i += static_cast<int>(distance <= density_radius) * k * points.weights()[j];
      }
      return;
    } else {
      for (auto i = search_box[search_box.size() - N_][0];
           i <= search_box[search_box.size() - N_][1];
           ++i) {
        base_vec[Ndim - N_] = i;
        for_recursion<TAcc, Ndim, N_ - 1>(acc,
                                          base_vec,
                                          search_box,
                                          tiles,
                                          points,
                                          kernel,
                                          coords_i,
                                          rho_i,
                                          density_radius,
                                          metric,
                                          point_id,
                                          event);
      }
    }
  }

  struct KernelCalculateLocalDensity {
    template <typename TAcc,
              std::size_t Ndim,
              std::floating_point TData,
              concepts::convolutional_kernel KernelType,
              concepts::distance_metric<Ndim> DistanceMetric,
              std::floating_point TPointsData = TData>
      requires(alpaka::Dim<TAcc>::value == 1 &&
               std::same_as<std::remove_cv_t<TPointsData>, std::remove_cv_t<TData>>)
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  internal::TilesView<Ndim, TData> tiles,
                                  PointsView<Ndim, TPointsData> points,
                                  const KernelType& kernel,
                                  TData density_radius,
                                  DistanceMetric metric) const {
      for (auto i : alpaka::uniformElements(acc, points.size())) {
        auto rho_i = static_cast<TData>(0.);
        auto coords_i = points[i];

        clue::SearchBoxExtremes<Ndim, TData> searchbox_extremes;
        for (auto dim = 0u; dim != Ndim; ++dim) {
          const auto sigma_i = points.has_sigma(dim) ? points.sigma(dim)[i] : TData{0};
          const auto box_radius =
              math::max(density_radius, density_radius * sigma_i * math::sqrt(TData{2}));
          searchbox_extremes[dim] =
              clue::nostd::make_array(coords_i[dim] - box_radius, coords_i[dim] + box_radius);
        }

        clue::SearchBoxBins<Ndim> searchbox_bins;
        tiles.searchBox(searchbox_extremes, searchbox_bins);

        std::array<int32_t, Ndim> base_vec;
        for_recursion<TAcc, Ndim, Ndim>(acc,
                                        base_vec,
                                        searchbox_bins,
                                        tiles,
                                        points,
                                        kernel,
                                        coords_i,
                                        rho_i,
                                        density_radius,
                                        metric,
                                        i);

        assert(rho_i >= TData{0});
        points.rho()[i] = rho_i;
      }
    }
  };

  // The order of two points with the same value of a compared quantity: by tag when the points
  // have tags, and by index when they have none or the same tag. It is a total order, so the
  // result of a tie does not depend on the order in which the points are visited.
  template <std::size_t Ndim, std::floating_point TData>
  ALPAKA_FN_HOST_ACC inline bool ranks_higher(const PointsView<Ndim, TData>& points,
                                              int32_t j,
                                              int32_t i) {
    if (points.has_tags()) {
      const auto tag_j = points.tags()[j];
      const auto tag_i = points.tags()[i];
      if (tag_j != tag_i)
        return tag_j > tag_i;
    }
    return j > i;
  }

  template <typename TAcc,
            std::size_t Ndim,
            std::size_t N_,
            std::floating_point TData,
            concepts::distance_metric<Ndim> DistanceMetric,
            std::floating_point TPointsData = TData>
    requires std::same_as<std::remove_cv_t<TPointsData>, std::remove_cv_t<TData>>
  ALPAKA_FN_ACC void for_recursion_nearest_higher(const TAcc& acc,
                                                  std::array<int32_t, Ndim>& base_vec,
                                                  const clue::SearchBoxBins<Ndim>& search_box,
                                                  internal::TilesView<Ndim, TData>& tiles,
                                                  PointsView<Ndim, TPointsData>& points,
                                                  const std::array<TData, Ndim + 1>& coords_i,
                                                  TData rho_i,
                                                  TData& delta_i,
                                                  int& nh_i,
                                                  TData threshold_distance,
                                                  const DistanceMetric& metric,
                                                  int32_t point_id,
                                                  std::size_t event = 0) {
    if constexpr (N_ == 0) {
      auto tile_idx = tiles.getGlobalBinByBin(base_vec, event);
      auto tile_size = tiles[tile_idx].size();

      for (auto tile_it = 0u; tile_it < tile_size; ++tile_it) {
        const auto j = tiles[tile_idx][tile_it];
        assert(j >= 0 && j < points.size());
        auto rho_j = points.rho()[j];
        bool found_higher_in_tile = (rho_j > rho_i);
        found_higher_in_tile =
            found_higher_in_tile || ((rho_j == rho_i) && (rho_j > TData{0}) &&
                                     ranks_higher(points, static_cast<int32_t>(j), point_id));

        if (found_higher_in_tile) {
          const auto distance = [&]() -> TData {
            if constexpr (concepts::detail::view_distance_metric<DistanceMetric, Ndim>) {
              return metric(
                  points, static_cast<std::size_t>(point_id), static_cast<std::size_t>(j));
            } else {
              return metric(coords_i, points[j]);
            }
          }();
          assert(distance >= TData{0});

          if (distance <= threshold_distance &&
              ((distance < delta_i) || ((distance == delta_i) && (nh_i >= 0) &&
                                        ((rho_j > points.rho()[nh_i]) ||
                                         ((rho_j == points.rho()[nh_i]) &&
                                          ranks_higher(points, static_cast<int32_t>(j), nh_i)))))) {
            delta_i = distance;
            nh_i = j;
          }
        }
      }

      return;
    } else {
      for (auto i = search_box[search_box.size() - N_][0];
           i <= search_box[search_box.size() - N_][1];
           ++i) {
        base_vec[Ndim - N_] = i;
        for_recursion_nearest_higher<TAcc, Ndim, N_ - 1>(acc,
                                                         base_vec,
                                                         search_box,
                                                         tiles,
                                                         points,
                                                         coords_i,
                                                         rho_i,
                                                         delta_i,
                                                         nh_i,
                                                         threshold_distance,
                                                         metric,
                                                         point_id,
                                                         event);
      }
    }
  }

  struct KernelCalculateNearestHigher {
    template <typename TAcc,
              std::size_t Ndim,
              std::floating_point TData,
              concepts::distance_metric<Ndim> DistanceMetric,
              std::floating_point TPointsData = TData>
      requires(alpaka::Dim<TAcc>::value == 1 &&
               std::same_as<std::remove_cv_t<TPointsData>, std::remove_cv_t<TData>>)
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  internal::TilesView<Ndim, TData> tiles,
                                  PointsView<Ndim, TPointsData> points,
                                  TData outlier_distance,
                                  TData seeding_distance,
                                  TData min_density,
                                  DistanceMetric metric,
                                  std::size_t* nclusters) const {
      for (auto i : alpaka::uniformElements(acc, points.size())) {
        auto delta_i = std::numeric_limits<TData>::max();
        int nh_i = -1;
        auto coords_i = points[i];
        auto rho_i = points.rho()[i];
        const auto density_uncertainty =
            points.has_uncertainty() ? points.density_uncertainty()[i] : TData{1.};
        const auto effective_min_density = min_density * density_uncertainty;
        const auto effective_distance =
            (rho_i >= effective_min_density) ? seeding_distance : outlier_distance;

        clue::SearchBoxExtremes<Ndim, TData> searchbox_extremes;
        for (auto dim = 0u; dim != Ndim; ++dim) {
          const auto sigma_i = points.has_sigma(dim) ? points.sigma(dim)[i] : TData{0};
          const auto box_radius =
              math::max(effective_distance, effective_distance * sigma_i * math::sqrt(TData{2}));
          searchbox_extremes[dim] =
              clue::nostd::make_array(coords_i[dim] - box_radius, coords_i[dim] + box_radius);
        }

        clue::SearchBoxBins<Ndim> searchbox_bins;
        tiles.searchBox(searchbox_extremes, searchbox_bins);

        std::array<int32_t, Ndim> base_vec{};
        for_recursion_nearest_higher<TAcc, Ndim, Ndim>(acc,
                                                       base_vec,
                                                       searchbox_bins,
                                                       tiles,
                                                       points,
                                                       coords_i,
                                                       rho_i,
                                                       delta_i,
                                                       nh_i,
                                                       effective_distance,
                                                       metric,
                                                       i);

        assert(nh_i == -1 || delta_i <= effective_distance);
        points.nearest_higher()[i] = nh_i;
        if (points.has_delta()) {
          points.delta()[i] = (nh_i == -1) ? std::numeric_limits<TData>::infinity() : delta_i;
        }

        const auto is_seed = (nh_i == -1) && (rho_i >= effective_min_density);

        if (is_seed) {
          points.is_seed()[i] = 1;
          auto slot = alpaka::atomicAdd(
              acc, nclusters, std::size_t{1});  // guarantees seed indices from 0 to Nseeds-1.
          points.cluster_index()[i] = static_cast<int>(slot);
        } else {
          points.is_seed()[i] = 0;
          points.cluster_index()[i] = -1;
        }
      }
    }
  };

  struct KernelAssignClusters {
    template <typename TAcc, std::size_t Ndim, std::floating_point TData>
    ALPAKA_FN_ACC void operator()(const TAcc& acc, PointsView<Ndim, TData> points) const {
      for (auto idx : alpaka::uniformElements(acc, points.size())) {
        if (points.is_seed()[idx] || points.nearest_higher()[idx] == -1)
          continue;

        auto current = idx;
        while (!points.is_seed()[current] && points.nearest_higher()[current] != -1)
          current = points.nearest_higher()[current];

        points.cluster_index()[idx] = points.cluster_index()[current];
      }
    }
  };

  // Per seed: its cluster index is its rank among the seeds in point order. seed_end is the
  // inclusive scan of is_seed.
  struct KernelRankSeeds {
    template <typename TAcc, std::size_t Ndim, std::floating_point TData>
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  PointsView<Ndim, TData> points,
                                  const int32_t* seed_end) const {
      for (auto i : alpaka::uniformElements(acc, points.size())) {
        if (points.is_seed()[i]) {
          points.cluster_index()[i] = seed_end[i] - 1;
        }
      }
    }
  };

  // Calls f(cluster, point) for every seed point: cluster is the cluster id of the seed and point
  // is the index of the seed point. The cluster ids of the seeds are distinct slots in
  // [0, n_clusters), so concurrent writes indexed by cluster never conflict.
  template <typename TAcc, std::size_t Ndim, std::floating_point TData, typename TFunc>
  ALPAKA_FN_ACC void forEachSeed(const TAcc& acc, PointsView<Ndim, TData> points, TFunc&& f) {
    for (auto i : alpaka::uniformElements(acc, points.size())) {
      if (points.is_seed()[i]) {
        f(points.cluster_index()[i], i);
      }
    }
  }

  struct KernelCollectSeeds {
    template <typename TAcc, std::size_t Ndim, std::floating_point TData>
      requires(alpaka::Dim<TAcc>::value == 1)
    ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                  PointsView<Ndim, TData> points,
                                  int32_t* seeds) const {
      forEachSeed(acc, points, [&](auto c, auto i) { seeds[c] = static_cast<int32_t>(i); });
    }
  };

  using WorkDiv = clue::WorkDiv<clue::Dim1D>;

  template <concepts::accelerator TAcc,
            concepts::queue TQueue,
            std::size_t Ndim,
            std::floating_point TData,
            concepts::convolutional_kernel KernelType,
            concepts::distance_metric<Ndim> DistanceMetric,
            std::floating_point TPointsData = TData>
    requires std::same_as<std::remove_cv_t<TPointsData>, std::remove_cv_t<TData>>
  inline void computeLocalDensity(TQueue& queue,
                                  const WorkDiv& work_division,
                                  internal::TilesView<Ndim, TData>& tiles,
                                  PointsView<Ndim, TPointsData>& points,
                                  KernelType&& kernel,
                                  TData density_radius,
                                  const DistanceMetric& metric) {
    alpaka::exec<TAcc>(queue,
                       work_division,
                       KernelCalculateLocalDensity{},
                       tiles,
                       points,
                       std::forward<KernelType>(kernel),
                       density_radius,
                       metric);
  }

  template <concepts::accelerator TAcc,
            concepts::queue TQueue,
            std::size_t Ndim,
            std::floating_point TData,
            concepts::distance_metric<Ndim> DistanceMetric,
            std::floating_point TPointsData = TData,
            concepts::allocator TAllocator = DefaultAllocator>
    requires(alpaka::Dim<TAcc>::value == 1 &&
             std::same_as<std::remove_cv_t<TPointsData>, std::remove_cv_t<TData>>)
  inline void computeNearestHighers(TQueue& queue,
                                    const WorkDiv& work_division,
                                    internal::TilesView<Ndim, TData>& tiles,
                                    PointsView<Ndim, TPointsData>& points,
                                    TData outlier_distance,
                                    TData seeding_distance,
                                    TData min_density,
                                    const DistanceMetric& metric,
                                    std::size_t* d_nclusters) {
    alpaka::exec<TAcc>(queue,
                       work_division,
                       KernelCalculateNearestHigher{},
                       tiles,
                       points,
                       outlier_distance,
                       seeding_distance,
                       min_density,
                       metric,
                       d_nclusters);
  }

  // Numbers the clusters by the order of their seeds in the points, so that the cluster indexes
  // do not depend on the order in which the threads find the seeds. It must run before the
  // points are assigned to the clusters.
  template <concepts::accelerator TAcc,
            concepts::queue TQueue,
            std::size_t Ndim,
            std::floating_point TData,
            concepts::allocator TAllocator = DefaultAllocator>
  inline void rankSeeds(TQueue& queue,
                        std::size_t block_size,
                        PointsView<Ndim, TData> points,
                        const TAllocator& allocator = TAllocator{}) {
    const auto npoints = static_cast<std::size_t>(points.size());
    if (npoints == 0)
      return;
    auto seed_end = internal::alloc_device_buffer<int32_t>(queue, npoints, allocator);
    const auto* is_seed = points.is_seed().data();
    internal::algorithm::inclusive_scan(queue, is_seed, is_seed + npoints, seed_end.data());
    const Idx grid_size = nostd::ceil_div(npoints, block_size);
    alpaka::exec<TAcc>(queue,
                       clue::make_workdiv<TAcc>(grid_size, block_size),
                       KernelRankSeeds{},
                       points,
                       seed_end.data());
    // seed_end is released at the end of the scope: the kernel must have finished
    alpaka::wait(queue);
  }

  template <concepts::accelerator TAcc,
            concepts::queue TQueue,
            std::size_t Ndim,
            std::floating_point TData>
  inline void assignPointsToClusters(TQueue& queue,
                                     std::size_t block_size,
                                     PointsView<Ndim, TData> points) {
    const Idx point_grid = nostd::ceil_div(points.size(), block_size);
    alpaka::exec<TAcc>(
        queue, clue::make_workdiv<TAcc>(point_grid, block_size), KernelAssignClusters{}, points);
  }

  template <concepts::accelerator TAcc,
            concepts::queue TQueue,
            std::size_t Ndim,
            std::floating_point TData>
    requires(alpaka::Dim<TAcc>::value == 1)
  inline void collectSeeds(TQueue& queue,
                           std::size_t block_size,
                           PointsView<Ndim, TData> points,
                           int32_t* seeds) {
    const Idx grid_size = nostd::ceil_div(points.size(), block_size);
    alpaka::exec<TAcc>(
        queue, clue::make_workdiv<TAcc>(grid_size, block_size), KernelCollectSeeds{}, points, seeds);
  }

}  // namespace detail
CLUE_NAMESPACE_END
