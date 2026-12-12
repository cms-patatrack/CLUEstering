/// @file Clusterer.hpp
/// @brief Implements the Clusterer class, which is the interface for running the clustering algorithm.
/// @authors Simone Balducci, Felice Pantaleo, Marco Rovere, Wahid Redjeb, Aurora Perego, Francesco Giacomini

#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/core/DistanceMetrics.hpp"
#include "CLUEstering/core/ConvolutionalKernel.hpp"
#include "CLUEstering/core/detail/ClusteringKernels.hpp"
#include "CLUEstering/core/detail/MergeClusters.hpp"
#include "CLUEstering/core/detail/SetupTiles.hpp"
#include "CLUEstering/core/detail/defines.hpp"
#include "CLUEstering/data_structures/AssociationMap.hpp"
#include "CLUEstering/data_structures/PointsHost.hpp"
#include "CLUEstering/data_structures/PointsDevice.hpp"
#include "CLUEstering/data_structures/PointsConversion.hpp"
#include "CLUEstering/data_structures/SpatialGrid.hpp"
#include "CLUEstering/data_structures/internal/CoordinateExtremes.hpp"
#include "CLUEstering/data_structures/internal/Tiles.hpp"
#include "CLUEstering/internal/alpaka/default_allocator.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

CLUE_NAMESPACE_BEGIN

/// @brief The Clusterer class is the interface for running the clustering algorithm.
/// It provides methods to set up the clustering parameters, initializes the internal buffers
/// and runs the clustering algorithm on host or device points.
///
/// @tparam Ndim The number of dimensions of the points to cluster
/// @tparam DataType The data type for the point coordinates and weights, which must be a
/// floating-point type. By default, it is set to `float`.
/// @tparam AllocatorType The allocator used for the internal device buffers. By default,
/// the buffers are allocated directly through alpaka.
/// @tparam Reproducible If true, the results are bit-identical between runs on the same input and
/// backend: the points of each tile are visited in index order, so the densities are summed in the
/// same order, and the clusters are numbered by the order of their seeds in the points. On a
/// Tesla T4, make_clusters on 1e5 and 1e6 points in dense and sparse blobs took between 0.85 and
/// 1.03 times the time of the default mode. By default it is false, and the order of these steps
/// depends on the scheduling of the threads.
template <std::size_t Ndim,
          std::floating_point DataType = float,
          concepts::allocator AllocatorType = DefaultAllocator,
          bool Reproducible = false>
class Clusterer {
public:
  using value_type = std::remove_cvref_t<DataType>;
  using extremes_type = std::pair<value_type, value_type>[Ndim];

private:
  value_type m_density_radius;
  value_type m_seeding_distance;
  value_type m_min_density;
  value_type m_outlier_distance;
  std::optional<value_type> m_merge_threshold;
  std::array<uint8_t, Ndim> m_wrappedCoordinates;

  AllocatorType m_allocator;

  std::optional<host_buffer<internal::CoordinateExtremes<Ndim, value_type>>> m_extremes;
  bool m_extremes_set = false;
  std::optional<host_buffer<value_type[Ndim]>> m_tile_size;
  std::optional<internal::Tiles<Ndim, value_type, clue::Device>> m_tiles;
  std::optional<clue::device_buffer<Device, std::size_t>> m_nclusters;
  std::optional<clue::device_buffer<Device, std::size_t[]>> m_event_offsets;
  std::size_t m_batch_size = 0;

  template <std::floating_point InputType>
  void setup(Queue& queue,
             const clue::PointsHost<Ndim, InputType>& h_points,
             const std::array<value_type, Ndim>& periods) {
    detail::setup_tiles(queue,
                        h_points,
                        m_extremes,
                        !m_extremes_set,
                        m_tile_size,
                        m_tiles,
                        detail::tile_edge(m_density_radius, m_outlier_distance),
                        m_wrappedCoordinates,
                        periods,
                        1,
                        m_allocator);
  }

  template <std::floating_point InputType>
  void setup_batch(Queue& queue,
                   const clue::PointsHost<Ndim, InputType>& h_points,
                   std::size_t batch_size,
                   const std::array<value_type, Ndim>& periods) {
    if (batch_size == 0) {
      throw std::invalid_argument("Invalid batch selected: the batch size must be greater than 0");
    }
    detail::setup_tiles(queue,
                        h_points,
                        m_extremes,
                        !m_extremes_set,
                        m_tile_size,
                        m_tiles,
                        detail::tile_edge(m_density_radius, m_outlier_distance),
                        m_wrappedCoordinates,
                        periods,
                        batch_size,
                        m_allocator);
  }

  template <std::floating_point InputType>
  void setup_batch(Queue& queue,
                   clue::PointsDevice<Ndim, InputType>& dev_points,
                   std::size_t batch_size,
                   const std::array<value_type, Ndim>& periods) {
    if (batch_size == 0) {
      throw std::invalid_argument("Invalid batch selected: the batch size must be greater than 0");
    }
    detail::setup_tiles(queue,
                        dev_points,
                        m_extremes,
                        !m_extremes_set,
                        m_tile_size,
                        m_tiles,
                        detail::tile_edge(m_density_radius, m_outlier_distance),
                        m_wrappedCoordinates,
                        periods,
                        batch_size,
                        m_allocator);
  }

  template <std::floating_point InputType,
            concepts::convolutional_kernel Kernel = FlatKernel<value_type>,
            concepts::distance_metric<Ndim> DistanceMetric = clue::EuclideanMetric<Ndim, value_type>>
  void make_clusters_impl(clue::PointsDevice<Ndim, InputType>& dev_points,
                          const DistanceMetric& metric,
                          const Kernel& kernel,
                          Queue& queue);
  template <std::floating_point InputType,
            concepts::convolutional_kernel Kernel = FlatKernel<value_type>,
            concepts::distance_metric<Ndim> DistanceMetric = clue::EuclideanMetric<Ndim, value_type>>
  void make_clusters_batched(clue::PointsDevice<Ndim, InputType>& dev_points,
                             std::span<const uint32_t> batch_item_sizes,
                             const DistanceMetric& metric,
                             const Kernel& kernel,
                             Queue& queue);

public:
  /// @brief Constuct a Clusterer object
  ///
  /// @param density_radius Distance threshold for clustering.
  /// @param min_density Density threshold for clustering
  /// @param outlier_distance Minimum distance between clusters. This parameter is optional and by default density_radius is used.
  /// @param seeding_distance Distance threshold for seed points. This parameter is optional and by default dc is used.
  Clusterer(value_type density_radius,
            value_type min_density,
            std::optional<value_type> outlier_distance = std::nullopt,
            std::optional<value_type> seeding_distance = std::nullopt)
    requires std::default_initializable<AllocatorType>;
  /// @brief Constuct a Clusterer object
  ///
  /// @param allocator The allocator to use for the internal device buffers
  /// @param density_radius Distance threshold for clustering.
  /// @param min_density Density threshold for clustering
  /// @param outlier_distance Minimum distance between clusters. This parameter is optional and by default density_radius is used.
  /// @param seeding_distance Distance threshold for seed points. This parameter is optional and by default dc is used.
  Clusterer(AllocatorType allocator,
            value_type density_radius,
            value_type min_density,
            std::optional<value_type> outlier_distance = std::nullopt,
            std::optional<value_type> seeding_distance = std::nullopt);

  /// @brief Set the parameters for the clustering algorithm
  ///
  /// @param density_radius Distance threshold for clustering
  /// @param min_density Density threshold for clustering
  /// @param outlier_distance Minimum distance between clusters. This parameter is optional and by default density_radius is used.
  /// @param seeding_distance Distance threshold for seed points. This parameter is optional and by default dc is used.
  void setParameters(value_type density_radius,
                     value_type min_density,
                     std::optional<value_type> outlier_distance = std::nullopt,
                     std::optional<value_type> seeding_distance = std::nullopt);

  /// @brief Enable or disable the merging of the clusters separated by a shallow density valley
  ///
  /// After the clustering, two neighbouring clusters a and b are merged when
  /// saddle(a, b) >= merge_threshold * min(peak_a, peak_b), where peak_c is the density of the
  /// seed of c and saddle(a, b) is the highest density at which a and b touch, i.e. the maximum
  /// of min(rho_i, rho_j) over the pairs of points i in a, j in b closer than density_radius.
  /// Lower values merge more. The merging is disabled by default.
  ///
  /// @param merge_threshold A value in (0, 1], or std::nullopt to disable the merging
  /// @note With the merging disabled the results are identical to the plain CLUE algorithm.
  /// @note The merging is not supported yet for batched clustering.
  void setMergeThreshold(std::optional<value_type> merge_threshold);

  /// @brief Set the extremes of the coordinates for the clustering space
  ///
  /// @tparam TRange A contiguous range of pairs of value_type representing the extremes of the coordinates for the clustering space
  /// @param extremes The extremes of the coordinates for the clustering space
  template <std::ranges::contiguous_range TRange>
  void setExtremes(const TRange& extremes)
    requires std::convertible_to<std::ranges::range_value_t<TRange>,
                                 std::pair<value_type, value_type>>;

  /// @brief Set the extremes of the coordinates for the clustering space
  ///
  /// @param extremes The extremes of the coordinates for the clustering space
  void setExtremes(const extremes_type& extremes);

  /// @brief Construct the clusters from host points
  ///
  /// @tparam InputType The data type of the input points, which must be a floating-point type.
  /// By default, it is set to `float`.
  /// @tparam Kernel The type of convolutional kernel to use
  /// @tparam DistanceMetric The type of distance metric to use
  /// @param queue The queue to use for the device operations
  /// @param h_points Host points to cluster
  /// @param metric The distance metric to use for clustering, default is EuclideanMetric
  /// @param kernel The convolutional kernel to use for computing the local densities,
  /// default is FlatKernel with height 0.5
  template <std::floating_point InputType,
            concepts::convolutional_kernel Kernel = FlatKernel<value_type>,
            concepts::distance_metric<Ndim> DistanceMetric = clue::EuclideanMetric<Ndim, value_type>>
  void make_clusters(Queue& queue,
                     clue::PointsHost<Ndim, InputType>& h_points,
                     const DistanceMetric& metric = clue::EuclideanMetric<Ndim, value_type>{},
                     const Kernel& kernel = FlatKernel<value_type>{.5f});
  /// @brief Construct the clusters from host and device points
  ///
  /// @tparam InputType The data type of the input points, which must be a floating-point type.
  /// By default, it is set to `float`.
  /// @tparam Kernel The type of convolutional kernel to use
  /// @tparam DistanceMetric The type of distance metric to use
  /// @param queue The queue to use for the device operations
  /// @param h_points Host points to cluster
  /// @param dev_points Device points to cluster
  /// @param metric The distance metric to use for clustering, default is EuclideanMetric
  /// @param kernel The convolutional kernel to use for computing the local densities,
  /// default is FlatKernel with height 0.5
  /// @throws std::invalid_argument If h_points and dev_points have different sizes
  template <std::floating_point InputType,
            concepts::convolutional_kernel Kernel = FlatKernel<value_type>,
            concepts::distance_metric<Ndim> DistanceMetric = clue::EuclideanMetric<Ndim, value_type>>
  void make_clusters(Queue& queue,
                     clue::PointsHost<Ndim, InputType>& h_points,
                     clue::PointsDevice<Ndim, value_type>& dev_points,
                     const DistanceMetric& metric = clue::EuclideanMetric<Ndim, value_type>{},
                     const Kernel& kernel = FlatKernel<value_type>{.5f});
  /// @brief Construct the clusters from device points
  ///
  /// @tparam InputType The data type of the input points, which must be a floating-point type.
  /// By default, it is set to `float`.
  /// @tparam Kernel The type of convolutional kernel to use
  /// @tparam DistanceMetric The type of distance metric to use
  /// @param queue The queue to use for the device operations
  /// @param dev_points Device points to cluster
  /// @param metric The distance metric to use for clustering, default is EuclideanMetric
  /// @param kernel The convolutional kernel to use for computing the local densities,
  /// default is FlatKernel with height 0.5
  template <std::floating_point InputType,
            concepts::convolutional_kernel Kernel = FlatKernel<value_type>,
            concepts::distance_metric<Ndim> DistanceMetric = clue::EuclideanMetric<Ndim, value_type>>
  void make_clusters(Queue& queue,
                     clue::PointsDevice<Ndim, InputType>& dev_points,
                     const DistanceMetric& metric = clue::EuclideanMetric<Ndim, value_type>{},
                     const Kernel& kernel = FlatKernel<value_type>{.5f});

  /// @brief Construct the clusters from batched host and device points
  ///
  /// @tparam InputType The data type of the input points, which must be a floating-point type.
  /// By default, it is set to `float`.
  /// @tparam Kernel The type of convolutional kernel to use
  /// @tparam DistanceMetric The type of distance metric to use
  /// @param queue The queue to use for the device operations
  /// @param h_points Host points to cluster
  /// @param dev_points Device points to cluster
  /// @param batch_item_sizes Sizes of each batch item
  /// @param metric The distance metric to use for clustering, default is EuclideanMetric
  /// @param kernel The convolutional kernel to use for computing the local densities,
  /// default is FlatKernel with height 0.5
  /// @note The total size of h_points and dev_points must be equal to the sum of batch_item_sizes
  /// @throws std::invalid_argument If h_points and dev_points have different sizes
  template <std::floating_point InputType,
            concepts::convolutional_kernel Kernel = FlatKernel<value_type>,
            concepts::distance_metric<Ndim> DistanceMetric = clue::EuclideanMetric<Ndim, value_type>>
  void make_clusters(Queue& queue,
                     clue::PointsHost<Ndim, InputType>& h_points,
                     clue::PointsDevice<Ndim, value_type>& dev_points,
                     std::span<const uint32_t> batch_item_sizes,
                     const DistanceMetric& metric = clue::EuclideanMetric<Ndim, value_type>{},
                     const Kernel& kernel = FlatKernel<value_type>{.5f});

  /// @brief Construct the clusters from batched host points
  ///
  /// @tparam InputType The data type of the input points, which must be a floating-point type.
  /// By default, it is set to `float`.
  /// @tparam Kernel The type of convolutional kernel to use
  /// @tparam DistanceMetric The type of distance metric to use
  /// @param queue The queue to use for the device operations
  /// @param h_points Host points to cluster
  /// @param batch_item_sizes Sizes of each batch item
  /// @param metric The distance metric to use for clustering, default is EuclideanMetric
  /// @param kernel The convolutional kernel to use for computing the local densities,
  /// default is FlatKernel with height 0.5
  /// @note The total size of h_points must be equal to the sum of batch_item_sizes
  template <std::floating_point InputType,
            concepts::convolutional_kernel Kernel = FlatKernel<value_type>,
            concepts::distance_metric<Ndim> DistanceMetric = clue::EuclideanMetric<Ndim, value_type>>
  void make_clusters(Queue& queue,
                     clue::PointsHost<Ndim, InputType>& h_points,
                     std::span<const uint32_t> batch_item_sizes,
                     const DistanceMetric& metric = clue::EuclideanMetric<Ndim, value_type>{},
                     const Kernel& kernel = FlatKernel<value_type>{.5f});

  /// @brief Construct the clusters from batched device points
  ///
  /// @tparam InputType The data type of the input points, which must be a floating-point type.
  /// By default, it is set to `float`.
  /// @tparam Kernel The type of convolutional kernel to use
  /// @tparam DistanceMetric The type of distance metric to use
  /// @param queue The queue to use for the device operations
  /// @param dev_points Device points to cluster
  /// @param batch_item_sizes Sizes of each batch item
  /// @param metric The distance metric to use for clustering, default is EuclideanMetric
  /// @param kernel The convolutional kernel to use for computing the local densities,
  /// default is FlatKernel with height 0.5
  /// @note The total size of h_points and dev_points must be equal to the sum of batch_item_sizes
  template <std::floating_point InputType,
            concepts::convolutional_kernel Kernel = FlatKernel<value_type>,
            concepts::distance_metric<Ndim> DistanceMetric = clue::EuclideanMetric<Ndim, value_type>>
  void make_clusters(Queue& queue,
                     clue::PointsDevice<Ndim, InputType>& dev_points,
                     std::span<const uint32_t> batch_item_sizes,
                     const DistanceMetric& metric = clue::EuclideanMetric<Ndim, value_type>{},
                     const Kernel& kernel = FlatKernel<value_type>{.5f});

  /// @brief Specify which coordinates are periodic
  ///
  /// @param wrappedCoordinates Array of wrapped coordinates, where 1 means periodic and 0 means non-periodic
  /// @note The period of a wrapped coordinate comes from the metric, for example
  /// PeriodicEuclideanMetric. make_clusters throws std::invalid_argument when the metric gives no
  /// positive period for a wrapped coordinate.
  template <std::ranges::contiguous_range TRange>
    requires std::integral<std::ranges::range_value_t<TRange>>
  void setWrappedCoordinates(const TRange& wrapped_coordinates);
  /// @brief Specify which coordinates are periodic
  ///
  /// @tparam TArgs Types of the wrapped coordinates, should be convertible to uint8_t
  /// @param wrappedCoordinates Wrapped coordinates, where 1 means periodic and 0 means non-periodic
  template <std::integral... TArgs>
  void setWrappedCoordinates(TArgs... wrapped_coordinates);

  /// @brief Get a read-only description of the spatial grid built in the last clustering run
  ///
  /// @return The cell-to-points associations and the geometry of the grid, see SpatialGrid
  /// @throws std::runtime_error If make_clusters has not been run yet
  /// @note The cells refer to the internal buffers, which are overwritten at each
  /// clustering run
  SpatialGrid<Ndim, value_type, Device> getSpatialGrid() const;

  /// @brief Get the seeds of the clusters found by the last clustering run on the device points
  ///
  /// @param queue The queue used for the computation
  /// @param d_points The clustered device points
  /// @return A device buffer of size n_clusters(), where element c is the index of the seed of cluster c
  /// @note The operation is asynchronous with respect to the queue
  template <std::floating_point InputType>
  auto getSeeds(Queue& queue, clue::PointsDevice<Ndim, InputType>& d_points);

  /// @brief Get the seeds of the clusters from the host points
  ///
  /// @param h_points The clustered host points. `store_seeds()` must have been called on them before clustering
  /// @return A vector of size n_clusters, where element c is the index of the seed of cluster c
  /// @throws std::runtime_error if the points are not clustered or `store_seeds()` was not called
  template <std::floating_point InputType>
  std::vector<int32_t> getSeeds(const clue::PointsHost<Ndim, InputType>& h_points);

  /// @brief Get the clusters from the host points
  ///
  /// @tparam InputType The data type of the input points, which must be a floating-point type.
  /// By default, it is set to `float`.
  /// @param h_points Host points
  /// @return An associator mapping clusters and points
  template <std::floating_point InputType>
  AssociationMapHost getClusters(const clue::PointsHost<Ndim, InputType>& h_points);
  /// @brief Get the clusters from the device points
  /// This function returns an associator object mapping the clusters to the points they contain.
  ///
  /// @tparam InputType The data type of the input points, which must be a floating-point type.
  /// By default, it is set to `float`.
  /// @param d_points Device points
  /// @return An associator mapping clusters and points
  template <std::floating_point InputType>
  AssociationMap<Device> getClusters(Queue& queue,
                                     const clue::PointsDevice<Ndim, InputType>& d_points);

  /// @brief Get the sample-to-cluster associations for batched clustering
  ///
  /// @tparam InputType The data type of the input points, which must be a floating-point type.
  /// By default, it is set to `float`.
  /// @param queue The queue to use for the device operations
  /// @param h_points The clustered host points
  /// @return An associator in a host buffer mapping each batch item to the clusters it contains
  /// @note The result refers to the last batched run of this Clusterer
  /// @throws std::runtime_error If the points are not clustered or if no batched clustering was run
  template <std::floating_point InputType>
  AssociationMapHost getSampleAssociations(Queue& queue,
                                           clue::PointsHost<Ndim, InputType>& h_points);
  /// @brief Get the sample-to-cluster associations for batched clustering
  ///
  /// @tparam InputType The data type of the input points, which must be a floating-point type.
  /// By default, it is set to `float`.
  /// @param queue The queue to use for the device operations
  /// @param d_points The clustered device points
  /// @return An associator in a device buffer mapping each batch item to the clusters it contains
  /// @note The result refers to the last batched run of this Clusterer
  /// @throws std::runtime_error If the points are not clustered or if no batched clustering was run
  template <std::floating_point InputType>
  AssociationMap<Device> getSampleAssociations(Queue& queue,
                                               clue::PointsDevice<Ndim, InputType>& d_points);
};

/// @brief A Clusterer whose results are bit-identical between runs on the same input and backend
///
/// @tparam Ndim The number of dimensions of the points to cluster
/// @tparam DataType The data type for the point coordinates and weights
/// @tparam AllocatorType The allocator used for the internal device buffers
template <std::size_t Ndim,
          std::floating_point DataType = float,
          concepts::allocator AllocatorType = DefaultAllocator>
using ReproducibleClusterer = Clusterer<Ndim, DataType, AllocatorType, true>;

CLUE_NAMESPACE_END

#include "CLUEstering/core/detail/Clusterer.hpp"
