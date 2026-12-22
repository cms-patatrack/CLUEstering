
#include "CLUEstering/CLUEstering.hpp"

#include <algorithm>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <vector>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

TEST_CASE("Test host points with internal allocation") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  clue::PointsHost<2> h_points(queue, size);
  auto view = h_points.view();

  CHECK(view.size() == size);
  SUBCASE("Set from host span") {
    auto coords = h_points.coords(0);
    auto weights = h_points.weights();

    std::iota(coords.begin(), coords.end(), 0.f);
    std::ranges::fill(weights, 1.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, view.coords()[0]));
    CHECK(std::ranges::equal(weights, view.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(0) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 1.f); });
  }

  SUBCASE("Set from view") {
    auto coords = view.coords()[0];
    auto weights = view.weights();

    std::iota(coords.data(), coords.data() + 2 * size, 2000.f);
    std::ranges::fill(weights, 2.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, h_points.coords(0)));
    CHECK(std::ranges::equal(weights, h_points.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(2000) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 2.f); });
  }
}

TEST_CASE("Test host points with external allocation of whole buffer") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  std::vector<std::byte> buffer(clue::soa::host::computeSoASize<2, float>(size));

  clue::PointsHost<2> h_points(queue, size, std::span(buffer.data(), buffer.size()));
  auto view = h_points.view();

  CHECK(view.size() == size);
  SUBCASE("Set from host span") {
    auto coords = h_points.coords(0);
    auto weights = h_points.weights();

    std::iota(coords.begin(), coords.end(), 0.f);
    std::ranges::fill(weights, 1.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, view.coords()[0]));
    CHECK(std::ranges::equal(weights, view.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(0) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 1.f); });
  }

  SUBCASE("Set from view") {
    auto coords = view.coords()[0];
    auto weights = view.weights();

    std::iota(coords.data(), coords.data() + size, 2000.f);
    std::ranges::fill(weights, 2.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, h_points.coords(0)));
    CHECK(std::ranges::equal(weights, h_points.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(2000) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 2.f); });
  }
}

TEST_CASE("Test host points with external allocation passing two buffers as spans") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  std::vector<float> input(3 * size);
  std::vector<int> output(2 * size);

  clue::PointsHost<2> h_points(
      queue, size, std::span(input.data(), input.size()), std::span(output.data(), output.size()));
  auto view = h_points.view();

  CHECK(view.size() == size);
  SUBCASE("Set from host span") {
    auto coords = h_points.coords(0);
    auto weights = h_points.weights();

    std::iota(coords.begin(), coords.end(), 0.f);
    std::ranges::fill(weights, 1.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, view.coords()[0]));
    CHECK(std::ranges::equal(weights, view.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(0) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 1.f); });
  }

  SUBCASE("Set from view") {
    auto coords = view.coords()[0];
    auto weights = view.weights();

    std::iota(coords.data(), coords.data() + 2 * size, 2000.f);
    std::ranges::fill(weights, 2.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, h_points.coords(0)));
    CHECK(std::ranges::equal(weights, h_points.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(2000) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 2.f); });
  }
}

TEST_CASE("Test host points with external allocation passing two buffers as vectors") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  std::vector<float> input(3 * size);
  std::vector<int> output(2 * size);

  clue::PointsHost<2> h_points(queue, size, input, output);
  auto view = h_points.view();

  CHECK(view.size() == size);
  SUBCASE("Set from host span") {
    auto coords = h_points.coords(0);
    auto weights = h_points.weights();

    std::iota(coords.begin(), coords.end(), 0.f);
    std::ranges::fill(weights, 1.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, view.coords()[0]));
    CHECK(std::ranges::equal(weights, view.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(0) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 1.f); });
  }

  SUBCASE("Set from view") {
    auto coords = view.coords()[0];
    auto weights = view.weights();

    std::iota(coords.data(), coords.data() + 2 * size, 2000.f);
    std::ranges::fill(weights, 2.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, h_points.coords(0)));
    CHECK(std::ranges::equal(weights, h_points.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(2000) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 2.f); });
  }
}

TEST_CASE("Test host points with external allocation passing two buffers as pointers") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  std::vector<float> input(3 * size);
  std::vector<int> output(2 * size);

  clue::PointsHost<2> h_points(queue, size, input.data(), output.data());
  auto view = h_points.view();

  CHECK(view.size() == size);
  SUBCASE("Set from host span") {
    auto coords = h_points.coords(0);
    auto weights = h_points.weights();

    std::iota(coords.begin(), coords.end(), 0.f);
    std::ranges::fill(weights, 1.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, view.coords()[0]));
    CHECK(std::ranges::equal(weights, view.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(0) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 1.f); });
  }

  SUBCASE("Set from view") {
    auto coords = view.coords()[0];
    auto weights = view.weights();

    std::iota(coords.data(), coords.data() + 2 * size, 2000.f);
    std::ranges::fill(weights, 2.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, h_points.coords(0)));
    CHECK(std::ranges::equal(weights, h_points.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(2000) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 2.f); });
  }
}

TEST_CASE("Test host points with external allocation passing four buffers as spans") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  std::vector<float> coords_vector(2 * size);
  std::vector<float> weights_vector(size);
  std::vector<int> cluster_ids_vector(size);

  clue::PointsHost<2> h_points(queue,
                               size,
                               std::span(coords_vector.data(), coords_vector.size()),
                               std::span(weights_vector.data(), weights_vector.size()),
                               std::span(cluster_ids_vector.data(), cluster_ids_vector.size()));
  auto view = h_points.view();

  CHECK(view.size() == size);
  SUBCASE("Set from host span") {
    auto coords = h_points.coords(0);
    auto weights = h_points.weights();

    std::iota(coords.begin(), coords.end(), 0.f);
    std::ranges::fill(weights, 1.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, view.coords()[0]));
    CHECK(std::ranges::equal(weights, view.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(0) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 1.f); });
  }

  SUBCASE("Set from view") {
    auto coords = view.coords()[0];
    auto weights = view.weights();

    std::iota(coords.data(), coords.data() + 2 * size, 2000.f);
    std::ranges::fill(weights, 2.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, h_points.coords(0)));
    CHECK(std::ranges::equal(weights, h_points.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(2000) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 2.f); });
  }
}

TEST_CASE("Test host points with external allocation passing four buffers as vectors") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  std::vector<float> coords_vector(2 * size);
  std::vector<float> weights_vector(size);
  std::vector<int> cluster_ids_vector(size);

  clue::PointsHost<2> h_points(queue, size, coords_vector, weights_vector, cluster_ids_vector);
  auto view = h_points.view();

  CHECK(view.size() == size);
  SUBCASE("Set from host span") {
    auto coords = h_points.coords(0);
    auto weights = h_points.weights();

    std::iota(coords.begin(), coords.end(), 0.f);
    std::ranges::fill(weights, 1.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, view.coords()[0]));
    CHECK(std::ranges::equal(weights, view.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(0) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 1.f); });
  }

  SUBCASE("Set from view") {
    auto coords = view.coords()[0];
    auto weights = view.weights();

    std::iota(coords.data(), coords.data() + 2 * size, 2000.f);
    std::ranges::fill(weights, 2.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, h_points.coords(0)));
    CHECK(std::ranges::equal(weights, h_points.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(2000) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 2.f); });
  }
}

TEST_CASE("Test host points with external allocation passing four buffers as pointers") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  std::vector<float> coords_vector(2 * size);
  std::vector<float> weights_vector(size);
  std::vector<int> cluster_ids_vector(size);

  clue::PointsHost<2> h_points(
      queue, size, coords_vector.data(), weights_vector.data(), cluster_ids_vector.data());
  auto view = h_points.view();

  CHECK(view.size() == size);
  SUBCASE("Set from host span") {
    auto coords = h_points.coords(0);
    auto weights = h_points.weights();

    std::iota(coords.begin(), coords.end(), 0.f);
    std::ranges::fill(weights, 1.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, view.coords()[0]));
    CHECK(std::ranges::equal(weights, view.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(0) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 1.f); });
  }

  SUBCASE("Set from view") {
    auto coords = view.coords()[0];
    auto weights = view.weights();

    std::iota(coords.data(), coords.data() + 2 * size, 2000.f);
    std::ranges::fill(weights, 2.f);

    // compare with content of the view
    CHECK(std::ranges::equal(coords, h_points.coords(0)));
    CHECK(std::ranges::equal(weights, h_points.weights()));

    // check content
    auto to_float = [](int i) -> float { return static_cast<float>(i); };
    CHECK(std::ranges::equal(
        coords, std::views::iota(2000) | std::views::take(size) | std::views::transform(to_float)));
    std::ranges::for_each(weights, [](auto x) { CHECK(x == 2.f); });
  }
}

TEST_CASE("Test const device points") {
  auto queue = clue::get_queue(0u);

  const auto size = 1000u;
  SUBCASE("Two external buffers") {
    auto input =
        alpaka::allocMappedBuf<float>(clue::host, clue::platform<clue::Platform>(), 3 * size);
    auto output = alpaka::allocMappedBuf<int>(clue::host, clue::platform<clue::Platform>(), size);
    std::iota(input.data(), input.data() + 3 * size, 0.f);
    std::fill(output.data(), output.data() + size, 1);

    clue::ConstPointsHost<2> points_1(queue, size, input.data(), output.data());
    clue::ConstPointsHost<2> points_2(
        queue, size, std::span{input.data(), 3 * size}, std::span{output.data(), size});

    CHECK(true);
  }
  SUBCASE("Three external buffers") {
    auto coords =
        alpaka::allocMappedBuf<float>(clue::host, clue::platform<clue::Platform>(), 2 * size);
    auto weights =
        alpaka::allocMappedBuf<float>(clue::host, clue::platform<clue::Platform>(), size);
    auto cluster_ids =
        alpaka::allocMappedBuf<int>(clue::host, clue::platform<clue::Platform>(), size);
    std::iota(coords.data(), coords.data() + 2 * size, 0.f);
    std::fill(weights.data(), weights.data() + size, 1.f);
    std::fill(cluster_ids.data(), cluster_ids.data() + size, 1);

    clue::ConstPointsHost<2> points_1(
        queue, size, coords.data(), weights.data(), cluster_ids.data());
    clue::ConstPointsHost<2> points_2(queue,
                                      size,
                                      std::span{coords.data(), 2 * size},
                                      std::span{weights.data(), size},
                                      std::span{cluster_ids.data(), size});

    CHECK(true);
  }
  SUBCASE("Four external buffers") {
    auto x0 = alpaka::allocMappedBuf<float>(clue::host, clue::platform<clue::Platform>(), size);
    auto x1 = alpaka::allocMappedBuf<float>(clue::host, clue::platform<clue::Platform>(), size);
    auto weights =
        alpaka::allocMappedBuf<float>(clue::host, clue::platform<clue::Platform>(), size);
    auto cluster_ids =
        alpaka::allocMappedBuf<int>(clue::host, clue::platform<clue::Platform>(), size);
    std::iota(x0.data(), x0.data() + size, 0.f);
    std::iota(x1.data(), x1.data() + size, 1000.f);
    std::fill(weights.data(), weights.data() + size, 1.f);
    std::fill(cluster_ids.data(), cluster_ids.data() + size, -1);

    clue::ConstPointsHost<2> points_1(
        queue, size, x0.data(), x1.data(), weights.data(), cluster_ids.data());
    clue::ConstPointsHost<2> points_2(queue,
                                      size,
                                      std::span{x0.data(), size},
                                      std::span{x1.data(), size},
                                      std::span{weights.data(), size},
                                      std::span{cluster_ids.data(), size});

    CHECK(true);
  }
}

TEST_CASE("Test point accessor") {
  auto queue = clue::get_queue(0u);
  const uint32_t size = 1000;

  clue::PointsHost<2> points(queue, size);
  std::iota(points.coords(0).begin(), points.coords(1).end(), 0.f);
  std::fill(points.weights().begin(), points.weights().end(), 1.f);

  SUBCASE("Test point methods") {
    auto point = points[0];
    CHECK(point[0] == 0.f);
    CHECK(point[1] == 1000.f);
    CHECK(point.weight() == 1.f);

    auto point2 = points[999];
    CHECK(point2[0] == 999.f);
    CHECK(point2[1] == 1999.f);
    CHECK(point2.weight() == 1.f);
  }
}

TEST_CASE("Test constructor throwing conditions") {
  auto queue = clue::get_queue(0u);
  CHECK_THROWS(clue::PointsHost<2>(queue, 0));
  CHECK_THROWS(clue::PointsHost<2>(queue, -5));
}

TEST_CASE("Test coordinate getter throwing conditions") {
  SUBCASE("Non-const points") {
    const uint32_t size = 1000;
    auto queue = clue::get_queue(0u);
    clue::PointsHost<2> points(queue, size);
    CHECK_THROWS(points.coords(3));
    CHECK_THROWS(points.coords(10));
  }
  SUBCASE("Const points") {
    const uint32_t size = 1000;
    auto queue = clue::get_queue(0u);
    const clue::PointsHost<2> points(queue, size);
    CHECK_THROWS(points.coords(3));
    CHECK_THROWS(points.coords(10));
  }
}

TEST_CASE("Test point tags") {
  auto queue = clue::get_queue(0u);
  const uint32_t size = 1000;
  clue::PointsHost<2> points(queue, size);

  SUBCASE("Tags are unset by default") { CHECK_FALSE(points.view().has_tags()); }

  SUBCASE("Set and retrieve tags") {
    std::vector<std::uint32_t> tags(size);
    // reverse order, so the tags are distinct from the array index they replace
    std::iota(tags.rbegin(), tags.rend(), 0u);
    points.set_tags(tags);

    CHECK(points.view().has_tags());
    CHECK(std::ranges::equal(points.view().tags(), tags));
  }

  SUBCASE("Setting tags with the wrong size throws") {
    std::vector<std::uint32_t> tags(size - 1);
    CHECK_THROWS(points.set_tags(tags));
  }
}

TEST_CASE("Test cluster properties accessors") {
  auto queue = clue::get_queue(0u);

  clue::PointsHost<2> h_points = clue::read_csv<2, float>(queue, "../../../data/data_32768.csv");

  const auto dc{1.3f}, rhoc{10.f}, outlier{1.3f};
  clue::Clusterer<2> algo(dc, rhoc, outlier);
  algo.make_clusters(queue, h_points);

  SUBCASE("Test get number of clusters") {
    const auto n_clusters = h_points.n_clusters();
    CHECK(n_clusters == 20);
    const auto cached_n_clusters = h_points.n_clusters();
    CHECK(cached_n_clusters == n_clusters);
  }
  SUBCASE("Test get clusters") {
    const auto clusters = h_points.clusters();
    CHECK(clusters.size() == h_points.n_clusters());
    const auto cached_clusters = h_points.clusters();
    CHECK(cached_clusters.size() == clusters.size());
  }
  SUBCASE("Test get cluster sizes") {
    const auto cluster_sizes = h_points.cluster_sizes();
    CHECK(cluster_sizes.size() == h_points.n_clusters());
    const auto cached_cluster_sizes = h_points.cluster_sizes();
    CHECK(cached_cluster_sizes.size() == cluster_sizes.size());
  }
}

TEST_CASE("Test host points with external buffers that are too small") {
  auto queue = clue::get_queue(0u);
  const int32_t size = 1000;
  const auto n = static_cast<std::size_t>(size);

  SUBCASE("Whole buffer") {
    std::vector<std::byte> buffer(clue::soa::host::computeSoASize<2, float>(size));
    CHECK_NOTHROW(clue::PointsHost<2>(queue, size, std::span(buffer.data(), buffer.size())));
    CHECK_THROWS_AS(clue::PointsHost<2>(queue, size, std::span(buffer.data(), buffer.size() - 1)),
                    std::invalid_argument);
  }
  SUBCASE("Two buffers") {
    std::vector<float> input(3 * n);
    std::vector<int> output(n);
    CHECK_NOTHROW(clue::PointsHost<2>(queue, size, std::span(input), std::span(output)));
    CHECK_THROWS_AS(
        clue::PointsHost<2>(queue, size, std::span(input.data(), 3 * n - 1), std::span(output)),
        std::invalid_argument);
    CHECK_THROWS_AS(
        clue::PointsHost<2>(queue, size, std::span(input), std::span(output.data(), n - 1)),
        std::invalid_argument);
  }
  SUBCASE("Three buffers") {
    std::vector<float> coords(2 * n);
    std::vector<float> weights(n);
    std::vector<int> cluster_ids(n);
    CHECK_NOTHROW(clue::PointsHost<2>(queue, size, coords, weights, cluster_ids));
    CHECK_THROWS_AS(clue::PointsHost<2>(queue,
                                        size,
                                        std::span(coords.data(), 2 * n - 1),
                                        std::span(weights),
                                        std::span(cluster_ids)),
                    std::invalid_argument);
    CHECK_THROWS_AS(clue::PointsHost<2>(queue,
                                        size,
                                        std::span(coords),
                                        std::span(weights.data(), n - 1),
                                        std::span(cluster_ids)),
                    std::invalid_argument);
    CHECK_THROWS_AS(clue::PointsHost<2>(queue,
                                        size,
                                        std::span(coords),
                                        std::span(weights),
                                        std::span(cluster_ids.data(), n - 1)),
                    std::invalid_argument);
  }
  SUBCASE("One buffer per coordinate") {
    std::vector<float> x0(n), x1(n), weights(n);
    std::vector<int> cluster_ids(n);
    std::vector<float> short_buffer(n - 1);
    std::vector<int> short_ids(n - 1);
    CHECK_NOTHROW(clue::PointsHost<2>(queue, size, x0, x1, weights, cluster_ids));
    CHECK_THROWS_AS(clue::PointsHost<2>(queue, size, x0, short_buffer, weights, cluster_ids),
                    std::invalid_argument);
    CHECK_THROWS_AS(clue::PointsHost<2>(queue, size, x0, x1, short_buffer, cluster_ids),
                    std::invalid_argument);
    CHECK_THROWS_AS(clue::PointsHost<2>(queue, size, x0, x1, weights, short_ids),
                    std::invalid_argument);
  }
  SUBCASE("Negative number of points") {
    std::vector<float> input(3 * n);
    std::vector<int> output(n);
    CHECK_THROWS_AS(clue::PointsHost<2>(queue, -1, std::span(input), std::span(output)),
                    std::invalid_argument);
  }
  SUBCASE("Error message") {
    std::vector<float> input(3 * n);
    std::vector<int> output(n - 1);
    CHECK_THROWS_WITH(
        clue::PointsHost<2>(queue, size, std::span(input), std::span(output)),
        doctest::Contains("The output buffer passed to PointsHost constructor is too small"));
  }
}
