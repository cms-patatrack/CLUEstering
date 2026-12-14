#include "CLUEstering/CLUEstering.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

namespace {

  constexpr int kRuns = 20;

  // Dense blobs with weights of very different size, so that the order of the density sums
  // changes their rounding, plus copies of some points, so that some densities are exactly equal.
  template <std::size_t Ndim>
  struct Dataset {
    std::vector<float> coordinates;  // Ndim columns of n values
    std::vector<float> weights;
    std::vector<std::uint32_t> tags;
    int32_t n = 0;
  };

  template <std::size_t Ndim>
  Dataset<Ndim> make_dataset(int32_t n_blob_points, int32_t n_copies) {
    std::mt19937 generator(12345u);
    std::normal_distribution<float> spread(0.f, 1.f);
    std::uniform_real_distribution<float> log_weight(-3.f, 3.f);
    const float centres[4] = {0.f, 3.f, 6.f, 20.f};

    std::vector<std::array<float, Ndim>> points;
    std::vector<float> weights;
    for (auto i = 0; i < n_blob_points; ++i) {
      std::array<float, Ndim> p;
      for (auto dim = 0u; dim < Ndim; ++dim) {
        p[dim] = centres[i % 4] + spread(generator);
      }
      points.push_back(p);
      weights.push_back(std::exp(log_weight(generator)));
    }
    for (auto i = 0; i < n_copies; ++i) {
      points.push_back(points[i]);
      weights.push_back(weights[i]);
    }

    Dataset<Ndim> data;
    data.n = static_cast<int32_t>(points.size());
    data.coordinates.resize(Ndim * points.size());
    for (auto dim = 0u; dim < Ndim; ++dim) {
      for (auto i = 0u; i < points.size(); ++i) {
        data.coordinates[dim * points.size() + i] = points[i][dim];
      }
    }
    data.weights = weights;
    // the tags are a permutation of the indexes, as the identifiers of the points in a detector
    data.tags.resize(points.size());
    for (auto i = 0u; i < points.size(); ++i) {
      data.tags[i] = static_cast<std::uint32_t>((i * 7919u) % points.size());
    }
    return data;
  }

  struct Result {
    std::vector<float> rho;
    std::vector<int> nearest_higher;
    std::vector<std::int32_t> is_seed;
    std::vector<int> cluster_index;

    bool operator==(const Result&) const = default;
  };

  template <typename TSpan>
  auto to_vector(TSpan span) {
    return std::vector<std::remove_cv_t<typename TSpan::element_type>>(span.begin(), span.end());
  }

  template <std::size_t Ndim, typename TClusterer>
  Result run_once(clue::Queue& queue,
                  TClusterer& algo,
                  Dataset<Ndim>& data,
                  bool use_tags,
                  std::span<const uint32_t> batch_item_sizes = {}) {
    auto coordinates = data.coordinates;
    auto weights = data.weights;
    std::vector<int> output(data.n);
    clue::PointsHost<Ndim> h_points(queue,
                                    data.n,
                                    std::span<float>(coordinates),
                                    std::span<float>(weights),
                                    std::span<int>(output));
    if (use_tags) {
      h_points.set_tags(std::span<const std::uint32_t>(data.tags));
    }
    h_points.store_details();
    h_points.store_seeds();
    if (batch_item_sizes.empty()) {
      algo.make_clusters(queue, h_points);
    } else {
      algo.make_clusters(queue, h_points, batch_item_sizes);
    }
    return Result{to_vector(h_points.rho()),
                  to_vector(h_points.nearest_higher()),
                  to_vector(h_points.seed_flags()),
                  to_vector(h_points.clusterIndexes())};
  }

  // The number of runs whose result differs from the first one
  template <std::size_t Ndim, typename TClusterer>
  int count_differing_runs(clue::Queue& queue,
                           TClusterer& algo,
                           Dataset<Ndim>& data,
                           bool use_tags,
                           std::span<const uint32_t> batch_item_sizes = {}) {
    const auto reference = run_once(queue, algo, data, use_tags, batch_item_sizes);
    REQUIRE(reference.rho.size() == static_cast<std::size_t>(data.n));
    int differing = 0;
    for (auto run = 1; run < kRuns; ++run) {
      differing += !(run_once(queue, algo, data, use_tags, batch_item_sizes) == reference);
    }
    return differing;
  }

  // The keys (bin offsets) and the filled values of a device association map, on the host
  template <typename TMap>
  std::pair<std::vector<int32_t>, std::vector<int32_t>> map_to_host(clue::Queue& queue,
                                                                    const TMap& map) {
    const auto extents = map.extents();
    const auto containers = map.extract();
    std::vector<int32_t> keys(extents.keys + 1);
    alpaka::memcpy(queue,
                   alpaka::createView(clue::host, keys.data(), keys.size()),
                   alpaka::createView(alpaka::getDev(queue), containers.keys.data(), keys.size()));
    alpaka::wait(queue);
    std::vector<int32_t> values(keys.back());
    if (!values.empty()) {
      alpaka::memcpy(
          queue,
          alpaka::createView(clue::host, values.data(), values.size()),
          alpaka::createView(alpaka::getDev(queue), containers.values.data(), values.size()));
      alpaka::wait(queue);
    }
    return {keys, values};
  }

  // The n values of the device buffer that starts at data
  std::vector<int32_t> to_host(clue::Queue& queue, const int32_t* data, std::size_t n) {
    std::vector<int32_t> values(n);
    if (n > 0) {
      alpaka::memcpy(queue,
                     alpaka::createView(clue::host, values.data(), n),
                     alpaka::createView(alpaka::getDev(queue), data, n));
      alpaka::wait(queue);
    }
    return values;
  }

  // Clusters a few points and returns the nearest higher, the seed flags and the cluster indexes
  struct Small {
    std::vector<int> nearest_higher;
    std::vector<std::int32_t> is_seed;
    std::vector<int> cluster_index;
  };

  template <typename TClusterer>
  Small cluster_small(clue::Queue& queue,
                      TClusterer& algo,
                      std::vector<float> x,
                      std::vector<float> y,
                      std::vector<float> w,
                      const std::vector<std::uint32_t>& tags) {
    const auto n = static_cast<int32_t>(w.size());
    std::vector<float> coordinates(x);
    coordinates.insert(coordinates.end(), y.begin(), y.end());
    std::vector<int> output(n);
    clue::PointsHost<2> h_points(
        queue, n, std::span<float>(coordinates), std::span<float>(w), std::span<int>(output));
    if (!tags.empty()) {
      h_points.set_tags(std::span<const std::uint32_t>(tags));
    }
    h_points.store_details();
    h_points.store_seeds();
    algo.make_clusters(queue, h_points);
    return Small{to_vector(h_points.nearest_higher()),
                 to_vector(h_points.seed_flags()),
                 to_vector(h_points.clusterIndexes())};
  }

  // Two points at the same position with the same weight have exactly the same density. The one
  // that ranks higher is the seed and the other one follows it.
  template <typename TClusterer>
  void check_density_tie(clue::Queue& queue, TClusterer& algo) {
    const auto run = [&](const std::vector<std::uint32_t>& tags) {
      return cluster_small(queue, algo, {0.f, 0.f}, {0.f, 0.f}, {1.f, 1.f}, tags);
    };
    // the higher tag wins
    auto r = run({5u, 9u});
    CHECK(r.is_seed == std::vector<std::int32_t>{0, 1});
    CHECK(r.nearest_higher[0] == 1);
    r = run({9u, 5u});
    CHECK(r.is_seed == std::vector<std::int32_t>{1, 0});
    CHECK(r.nearest_higher[1] == 0);
    // with equal tags, and with no tags, the higher index wins
    r = run({7u, 7u});
    CHECK(r.is_seed == std::vector<std::int32_t>{0, 1});
    CHECK(r.nearest_higher[0] == 1);
    r = run({});
    CHECK(r.is_seed == std::vector<std::int32_t>{0, 1});
    CHECK(r.nearest_higher[0] == 1);
  }

  // Point 0 has two higher neighbours, 1 and 2, at the same distance and with the same density. The
  // one that ranks higher is its nearest higher. The weights are powers of 2, so that the densities
  // are exact for any order of the sums.
  template <typename TClusterer>
  void check_distance_tie(clue::Queue& queue, TClusterer& algo) {
    const std::vector<float> x = {0.f, 1.f, -1.f, 2.25f, -2.25f};
    const std::vector<float> y(5, 0.f);
    const std::vector<float> w = {0.25f, 1.f, 1.f, 4.f, 4.f};
    const auto run = [&](const std::vector<std::uint32_t>& tags) {
      return cluster_small(queue, algo, x, y, w, tags);
    };
    CHECK(run({1u, 30u, 20u, 4u, 5u}).nearest_higher[0] == 1);
    CHECK(run({1u, 20u, 30u, 4u, 5u}).nearest_higher[0] == 2);
    CHECK(run({1u, 20u, 20u, 4u, 5u}).nearest_higher[0] == 2);
    CHECK(run({}).nearest_higher[0] == 2);
  }

}  // namespace

TEST_CASE("The reproducible mode gives the same result in every run") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  SUBCASE("2D, with and without tags") {
    auto data = make_dataset<2>(40000, 4000);
    clue::ReproducibleClusterer<2> algo(0.3f, 5.f, 0.6f);
    CHECK(count_differing_runs(queue, algo, data, true) == 0);
    CHECK(count_differing_runs(queue, algo, data, false) == 0);
  }

  SUBCASE("3D") {
    auto data = make_dataset<3>(40000, 4000);
    clue::ReproducibleClusterer<3> algo(0.5f, 5.f, 1.f);
    CHECK(count_differing_runs(queue, algo, data, true) == 0);
  }

  SUBCASE("2D, batched") {
    auto data = make_dataset<2>(40000, 4000);
    const std::vector<uint32_t> sizes = {20000u, static_cast<uint32_t>(data.n) - 20000u};
    clue::ReproducibleClusterer<2> algo(0.3f, 5.f, 0.6f);
    CHECK(count_differing_runs(queue, algo, data, true, std::span<const uint32_t>(sizes)) == 0);
  }

  SUBCASE("2D, with the merging of the clusters") {
    auto data = make_dataset<2>(40000, 4000);
    clue::ReproducibleClusterer<2> algo(0.3f, 5.f, 0.6f);
    algo.setMergeThreshold(0.5f);
    CHECK(count_differing_runs(queue, algo, data, true) == 0);
  }
}

TEST_CASE("The reproducible mode gives the clustering of the default mode") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);
  auto data = make_dataset<2>(40000, 4000);
  clue::ReproducibleClusterer<2> reproducible(0.3f, 5.f, 0.6f);
  clue::Clusterer<2> fast(0.3f, 5.f, 0.6f);
  const auto a = run_once(queue, reproducible, data, true);
  const auto b = run_once(queue, fast, data, true);
  // The partition into clusters is the same up to the numbering of the clusters and the rounding
  // of the densities, which can differ on parallel backends: compare the seeds and the outliers.
  int different_seeds = 0;
  int different_outliers = 0;
  for (auto i = 0; i < data.n; ++i) {
    different_seeds += a.is_seed[i] != b.is_seed[i];
    different_outliers += (a.cluster_index[i] == -1) != (b.cluster_index[i] == -1);
  }
  CHECK(different_seeds <= data.n / 1000);
  CHECK(different_outliers <= data.n / 1000);
}

TEST_CASE("In the reproducible mode the clusters are numbered in the order of their seeds") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);
  auto data = make_dataset<2>(40000, 4000);
  clue::ReproducibleClusterer<2> algo(0.3f, 5.f, 0.6f);
  const auto r = run_once(queue, algo, data, true);
  int next = 0;
  for (auto i = 0; i < data.n; ++i) {
    if (r.is_seed[i]) {
      CHECK(r.cluster_index[i] == next);
      ++next;
    }
  }
  CHECK(next > 1);
}

TEST_CASE("Exact ties are won by the tag, then by the index") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);
  clue::Clusterer<2> fast(1.5f, 0.1f, 1.5f);
  clue::ReproducibleClusterer<2> reproducible(1.5f, 0.1f, 1.5f);
  SUBCASE("Density tie, default mode") { check_density_tie(queue, fast); }
  SUBCASE("Density tie, reproducible mode") { check_density_tie(queue, reproducible); }
  SUBCASE("Distance tie, default mode") { check_distance_tie(queue, fast); }
  SUBCASE("Distance tie, reproducible mode") { check_distance_tie(queue, reproducible); }
  SUBCASE("Cluster numbering of the distance tie, reproducible mode") {
    const auto r = cluster_small(queue,
                                 reproducible,
                                 {0.f, 1.f, -1.f, 2.25f, -2.25f},
                                 {0.f, 0.f, 0.f, 0.f, 0.f},
                                 {0.25f, 1.f, 1.f, 4.f, 4.f},
                                 {});
    CHECK(r.is_seed == std::vector<std::int32_t>{0, 0, 0, 1, 1});
    CHECK(r.cluster_index == std::vector<int>{1, 0, 1, 0, 1});
  }
}

TEST_CASE("The association maps of the reproducible mode are sorted and the same in every run") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);
  auto data = make_dataset<2>(40000, 4000);
  const std::vector<uint32_t> sizes = {20000u, static_cast<uint32_t>(data.n) - 20000u};
  clue::ReproducibleClusterer<2> algo(0.3f, 5.f, 0.6f);

  using Map = std::pair<std::vector<int32_t>, std::vector<int32_t>>;
  // the clusters of each point and the batch item of each cluster
  const auto run = [&]() -> std::pair<Map, Map> {
    auto coordinates = data.coordinates;
    auto weights = data.weights;
    std::vector<int> output(data.n);
    clue::PointsHost<2> h_points(queue,
                                 data.n,
                                 std::span<float>(coordinates),
                                 std::span<float>(weights),
                                 std::span<int>(output));
    h_points.set_tags(std::span<const std::uint32_t>(data.tags));
    h_points.store_seeds();
    clue::PointsDevice<2> d_points(queue, data.n);
    algo.make_clusters(queue, h_points, d_points, std::span<const uint32_t>(sizes));
    auto clusters = map_to_host(queue, algo.getClusters(queue, d_points));
    auto items = map_to_host(queue, algo.getSampleAssociations(queue, d_points));

    // every bin is sorted and holds the points of its cluster
    const auto ids = h_points.clusterIndexes();
    const auto& [offsets, points] = clusters;
    for (auto c = 0u; c + 1 < offsets.size(); ++c) {
      for (auto k = offsets[c]; k < offsets[c + 1]; ++k) {
        CHECK(ids[points[k]] == static_cast<int>(c));
        if (k > offsets[c])
          CHECK(points[k - 1] < points[k]);
      }
    }
    // the clusters of batch item e are the next range of cluster indexes, and the seed of each
    // one is a point of item e
    const auto seed_flags = h_points.seed_flags();
    std::vector<int32_t> seed_of_cluster(offsets.size() - 1, -1);
    for (auto i = 0; i < data.n; ++i) {
      if (seed_flags[i]) {
        REQUIRE(ids[i] >= 0);
        REQUIRE(ids[i] < static_cast<int>(seed_of_cluster.size()));
        seed_of_cluster[ids[i]] = i;
      }
    }
    const auto& [item_offsets, item_clusters] = items;
    REQUIRE(item_offsets.size() == sizes.size() + 1);
    int32_t next_cluster = 0;
    int32_t first_point = 0;
    for (auto e = 0u; e < sizes.size(); ++e) {
      const auto end_point = first_point + static_cast<int32_t>(sizes[e]);
      for (auto k = item_offsets[e]; k < item_offsets[e + 1]; ++k) {
        CHECK(item_clusters[k] == next_cluster);
        REQUIRE(item_clusters[k] >= 0);
        REQUIRE(item_clusters[k] < static_cast<int32_t>(seed_of_cluster.size()));
        const auto seed = seed_of_cluster[item_clusters[k]];
        CHECK(seed >= first_point);
        CHECK(seed < end_point);
        ++next_cluster;
      }
      first_point = end_point;
    }
    CHECK(next_cluster == static_cast<int32_t>(offsets.size() - 1));
    return {clusters, items};
  };

  const auto reference = run();
  CHECK(reference.first.second.size() > 0);
  for (auto r = 1; r < kRuns; ++r) {
    CHECK(run() == reference);
  }
}

TEST_CASE("The sorts of the reproducible mode do not move the values after the last bin") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);
  // more values than one block of threads
  constexpr int32_t nvalues = 600;
  constexpr int32_t nbins = 4;

  SUBCASE("sort_values on a map whose bins hold no value") {
    clue::AssociationMap<clue::Device> map(nvalues, nbins, queue);
    map.template sort_values<clue::internal::Acc>(queue);
    alpaka::wait(queue);
    const auto containers = map.extract();
    CHECK(to_host(queue, containers.keys.data(), nbins + 1) == std::vector<int32_t>(nbins + 1, 0));
    CHECK(to_host(queue, containers.values.data(), nvalues) == std::vector<int32_t>(nvalues, 0));
  }
  SUBCASE("sort_tiles on tiles that hold no point") {
    const clue::internal::TileGrid<2, float> grid{{2, 2}, {1.f, 1.f}, nbins};
    clue::internal::Tiles<2, float, clue::Device> tiles(queue, nvalues, grid);
    // decreasing values, which a sort of a bin would change
    std::vector<int32_t> values(nvalues);
    std::iota(values.rbegin(), values.rend(), 0);
    alpaka::memcpy(queue,
                   alpaka::createView(device, tiles.view().indexes, nvalues),
                   alpaka::createView(clue::host, values.data(), nvalues));
    tiles.template sort_tiles<clue::internal::Acc>(queue);
    alpaka::wait(queue);
    CHECK(to_host(queue, tiles.view().indexes, nvalues) == values);
  }
}

TEST_CASE("The sorts of the reproducible mode accept a map without values") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);
  constexpr int32_t nbins = 4;

  SUBCASE("sort_values") {
    clue::AssociationMap<clue::Device> map(0, nbins, queue);
    map.template sort_values<clue::internal::Acc>(queue);
    alpaka::wait(queue);
    CHECK(map.extents().values == 0);
    CHECK(to_host(queue, map.extract().keys.data(), nbins + 1) ==
          std::vector<int32_t>(nbins + 1, 0));
  }
  SUBCASE("sort_tiles") {
    const clue::internal::TileGrid<2, float> grid{{2, 2}, {1.f, 1.f}, nbins};
    clue::internal::Tiles<2, float, clue::Device> tiles(queue, 0, grid);
    tiles.template sort_tiles<clue::internal::Acc>(queue);
    alpaka::wait(queue);
    CHECK(tiles.extents().values == 0);
  }
}
