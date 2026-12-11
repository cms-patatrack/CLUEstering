
#include "CLUEstering/CLUEstering.hpp"
#include "CLUEstering/utils/validation.hpp"

#include <cmath>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <vector>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

TEST_CASE("Test make_cluster interfaces") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const auto test_file_path = std::string(TEST_DATA_DIR) + "/data_32768.csv";
  clue::PointsHost<2> h_points = clue::read_csv<2, float>(queue, test_file_path);
  const auto n_points = h_points.size();
  clue::PointsDevice<2> d_points(queue, n_points);

  const float dc{1.3f}, rhoc{10.f}, outlier{1.3f};
  clue::Clusterer<2> algo(dc, rhoc, outlier);

  SUBCASE("Run clustering without passing device points") {
    algo.make_clusters(queue, h_points);

    CHECK(clue::silhouette(h_points) >= 0.9f);
  }

  SUBCASE("Run clustering from device points") {
    clue::copyToDevice(queue, d_points, h_points);
    algo.make_clusters(queue, d_points);
    clue::copyToHost(queue, h_points, d_points);

    CHECK(clue::silhouette(h_points) >= 0.9f);
  }
}

TEST_CASE("Test make_clusters with host and device points of different sizes") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const auto test_file_path = std::string(TEST_DATA_DIR) + "/data_32768.csv";
  clue::PointsHost<2> h_points = clue::read_csv<2, float>(queue, test_file_path);
  const auto n_points = h_points.size();

  clue::Clusterer<2> algo(1.3f, 10.f, 1.3f);
  const std::vector<uint32_t> batch_item_sizes{static_cast<uint32_t>(n_points / 2),
                                               static_cast<uint32_t>(n_points - n_points / 2)};

  SUBCASE("Fewer device points than host points") {
    clue::PointsDevice<2> d_points(queue, n_points - 1);
    CHECK_THROWS_AS(algo.make_clusters(queue, h_points, d_points), std::invalid_argument);
    CHECK_THROWS_AS(algo.make_clusters(queue, h_points, d_points, std::span{batch_item_sizes}),
                    std::invalid_argument);
  }

  SUBCASE("More device points than host points") {
    clue::PointsDevice<2> d_points(queue, n_points + 1);
    CHECK_THROWS_WITH_AS(algo.make_clusters(queue, h_points, d_points),
                         doctest::Contains("must have the same size"),
                         std::invalid_argument);
    CHECK_THROWS_AS(algo.make_clusters(queue, h_points, d_points, std::span{batch_item_sizes}),
                    std::invalid_argument);
  }
}

TEST_CASE("Test Clusterer constructors with invalid parameters") {
  CHECK_THROWS(clue::Clusterer<2>(-1.f, 10.f));
  CHECK_THROWS(clue::Clusterer<2>(1.f, -10.f));
  CHECK_THROWS(clue::Clusterer<2>(0.f, 10.f));
  CHECK_NOTHROW(clue::Clusterer<2>(1.f, 0.f));
  CHECK_THROWS_WITH_AS(
      clue::Clusterer<2>(1.f, -10.f), doctest::Contains("min_density"), std::invalid_argument);
}

TEST_CASE("Test Clusterer with non-finite parameters") {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  SUBCASE("Constructor") {
    for (const float value : {nan, inf, -inf}) {
      CHECK_THROWS_AS(clue::Clusterer<2>(value, 10.f), std::invalid_argument);
      CHECK_THROWS_AS(clue::Clusterer<2>(1.f, value), std::invalid_argument);
      CHECK_THROWS_AS(clue::Clusterer<2>(1.f, 10.f, value), std::invalid_argument);
      CHECK_THROWS_AS(clue::Clusterer<2>(1.f, 10.f, 1.f, value), std::invalid_argument);
    }
  }

  SUBCASE("setParameters") {
    clue::Clusterer<2> algo(1.f, 10.f);
    for (const float value : {nan, inf, -inf}) {
      CHECK_THROWS_AS(algo.setParameters(value, 10.f), std::invalid_argument);
      CHECK_THROWS_AS(algo.setParameters(1.f, value), std::invalid_argument);
      CHECK_THROWS_AS(algo.setParameters(1.f, 10.f, value), std::invalid_argument);
      CHECK_THROWS_AS(algo.setParameters(1.f, 10.f, 1.f, value), std::invalid_argument);
    }
  }
}

TEST_CASE("Test that a failed setParameters keeps the previous parameters") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const auto test_file_path = std::string(TEST_DATA_DIR) + "/data_32768.csv";
  clue::PointsHost<2> h_points = clue::read_csv<2, float>(queue, test_file_path);

  clue::Clusterer<2> algo(1.3f, 10.f, 1.3f);
  CHECK_THROWS_AS(algo.setParameters(std::numeric_limits<float>::quiet_NaN(), 10.f),
                  std::invalid_argument);
  algo.make_clusters(queue, h_points);

  CHECK(clue::silhouette(h_points) >= 0.9f);
}
