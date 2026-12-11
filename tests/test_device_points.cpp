
#include "CLUEstering/CLUEstering.hpp"

#include <numeric>
#include <ranges>
#include <span>
#include <vector>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

template <std::size_t Ndim>
struct KernelCompareDevicePoints {
  template <typename TAcc>
  ALPAKA_FN_ACC void operator()(const TAcc& acc,
                                clue::PointsView<Ndim> view,
                                float* d_input,
                                uint32_t size,
                                int* result) const {
    if (alpaka::oncePerGrid(acc))
      *result = 1;
    for (auto i : alpaka::uniformElements(acc, size)) {
      int comparison = 1;
      for (auto dim = 0u; dim < Ndim; ++dim) {
        comparison = (view.coords()[dim][i] == d_input[i + dim * size]);
      }
      comparison = (view.weights()[i] == d_input[i + Ndim * size]);

      alpaka::atomicAnd(acc, result, comparison);
    }
  }
};

template <std::ranges::range TRange, std::size_t Ndim, std::floating_point TData>
ALPAKA_FN_HOST bool compareDevicePoints(clue::Queue queue,
                                        TRange&& h_coords,
                                        TRange&& h_weights,
                                        clue::PointsDevice<Ndim, TData>& d_points,
                                        uint32_t size) {
  auto h_points = clue::PointsHost<Ndim>(queue, size);
  std::ranges::copy(h_coords, h_points.coords(0).begin());
  std::ranges::copy(h_weights, h_points.weights().begin());
  clue::copyToDevice(queue, d_points, h_points);

  // define buffers for comparison
  auto d_input = alpaka::allocAsyncBuf<float>(queue, (Ndim + 1) * size);
  alpaka::memcpy(
      queue, d_input, alpaka::createView(clue::host, h_points.coords(0).data(), (Ndim + 1) * size));

  auto d_comparison_result = alpaka::allocAsyncBuf<int>(queue, clue::Scalar{});
  const auto blocksize = 512;
  const auto gridsize = clue::divide_up_by(size, blocksize);
  auto work_division = clue::make_workdiv<clue::internal::Acc>(gridsize, blocksize);
  alpaka::exec<clue::internal::Acc>(queue,
                                    work_division,
                                    KernelCompareDevicePoints<Ndim>{},
                                    d_points.view(),
                                    d_input.data(),
                                    size,
                                    d_comparison_result.data());
  int comparison = 1;
  alpaka::memcpy(
      queue, alpaka::createView(clue::host, &comparison, clue::Scalar{}), d_comparison_result);
  alpaka::wait(queue);

  return static_cast<bool>(comparison);
}

TEST_CASE("Test device points with internal allocation") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  clue::PointsDevice<2> d_points(queue, size);

  auto to_float = [](int i) -> float { return static_cast<float>(i); };
  CHECK(compareDevicePoints(
      queue,
      std::views::iota(0) | std::views::take(2 * size) | std::views::transform(to_float),
      std::views::iota(0) | std::views::take(size) | std::views::transform(to_float),
      d_points,
      size));
}

TEST_CASE("Test device points with external allocation of whole buffer") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  const auto bytes = clue::soa::device::computeSoASize<2, float>(size);
  auto buffer = alpaka::allocAsyncBuf<std::byte>(queue, bytes);

  clue::PointsDevice<2> d_points(queue, size, std::span(buffer.data(), bytes));

  auto to_float = [](int i) -> float { return static_cast<float>(i); };
  CHECK(compareDevicePoints(
      queue,
      std::views::iota(0) | std::views::take(2 * size) | std::views::transform(to_float),
      std::views::iota(0) | std::views::take(size) | std::views::transform(to_float),
      d_points,
      size));
}

TEST_CASE("Test device points with external allocation passing the two buffers as spans") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  auto input = alpaka::allocAsyncBuf<float>(queue, 3 * size);
  auto output = alpaka::allocAsyncBuf<int>(queue, 2 * size);

  clue::PointsDevice<2> d_points(
      queue, size, std::span{input.data(), 3 * size}, std::span{output.data(), 2 * size});
  auto to_float = [](int i) -> float { return static_cast<float>(i); };
  CHECK(compareDevicePoints(
      queue,
      std::views::iota(0) | std::views::take(2 * size) | std::views::transform(to_float),
      std::views::iota(0) | std::views::take(size) | std::views::transform(to_float),
      d_points,
      size));
}

TEST_CASE("Test device points with external allocation passing the two buffers as pointers") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  auto input = alpaka::allocAsyncBuf<float>(queue, 3 * size);
  auto output = alpaka::allocAsyncBuf<int>(queue, 2 * size);

  clue::PointsDevice<2> d_points(queue, size, input.data(), output.data());
  auto to_float = [](int i) -> float { return static_cast<float>(i); };
  CHECK(compareDevicePoints(
      queue,
      std::views::iota(0) | std::views::take(2 * size) | std::views::transform(to_float),
      std::views::iota(0) | std::views::take(size) | std::views::transform(to_float),
      d_points,
      size));
}

TEST_CASE("Test device points with external allocation passing four buffers as spans") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  auto coords = alpaka::allocAsyncBuf<float>(queue, 2 * size);
  auto weights = alpaka::allocAsyncBuf<float>(queue, size);
  auto cluster_ids = alpaka::allocAsyncBuf<int>(queue, size);

  clue::PointsDevice<2> d_points(queue,
                                 size,
                                 std::span{coords.data(), 2 * size},
                                 std::span{weights.data(), size},
                                 std::span{cluster_ids.data(), size});
  auto to_float = [](int i) -> float { return static_cast<float>(i); };
  CHECK(compareDevicePoints(
      queue,
      std::views::iota(0) | std::views::take(2 * size) | std::views::transform(to_float),
      std::views::iota(0) | std::views::take(size) | std::views::transform(to_float),
      d_points,
      size));
}

TEST_CASE("Test device points with external allocation passing four buffers as pointers") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  auto coords = alpaka::allocAsyncBuf<float>(queue, 2 * size);
  auto weights = alpaka::allocAsyncBuf<float>(queue, size);
  auto cluster_ids = alpaka::allocAsyncBuf<int>(queue, size);

  clue::PointsDevice<2> d_points(queue, size, coords.data(), weights.data(), cluster_ids.data());
  auto to_float = [](int i) -> float { return static_cast<float>(i); };
  CHECK(compareDevicePoints(
      queue,
      std::views::iota(0) | std::views::take(2 * size) | std::views::transform(to_float),
      std::views::iota(0) | std::views::take(size) | std::views::transform(to_float),
      d_points,
      size));
}

TEST_CASE("Test const device points") {
  auto queue = clue::get_queue(0u);

  const auto size = 1000u;
  SUBCASE("Two external buffers") {
    auto h_input =
        alpaka::allocMappedBuf<float>(clue::host, clue::platform<clue::Platform>(), 3 * size);
    auto h_output = alpaka::allocMappedBuf<int>(clue::host, clue::platform<clue::Platform>(), size);
    std::iota(h_input.data(), h_input.data() + 3 * size, 0.f);
    std::fill(h_output.data(), h_output.data() + size, 1);

    auto d_input = alpaka::allocAsyncBuf<float>(queue, 3 * size);
    auto d_output = alpaka::allocAsyncBuf<int>(queue, size);
    alpaka::memcpy(queue, d_input, h_input);
    alpaka::memcpy(queue, d_output, h_output);
    alpaka::wait(queue);

    clue::ConstPointsDevice<2> points_1(queue, size, d_input.data(), d_output.data());
    clue::ConstPointsDevice<2> points_2(
        queue, size, std::span{d_input.data(), 3 * size}, std::span{d_output.data(), size});

    CHECK(true);
  }
  SUBCASE("Three external buffers") {
    auto h_coords =
        alpaka::allocMappedBuf<float>(clue::host, clue::platform<clue::Platform>(), 2 * size);
    auto h_weights =
        alpaka::allocMappedBuf<float>(clue::host, clue::platform<clue::Platform>(), size);
    auto h_cluster_ids =
        alpaka::allocMappedBuf<int>(clue::host, clue::platform<clue::Platform>(), size);
    std::iota(h_coords.data(), h_coords.data() + 2 * size, 0.f);
    std::fill(h_weights.data(), h_weights.data() + size, 1.f);
    std::fill(h_cluster_ids.data(), h_cluster_ids.data() + size, 1);

    auto d_coords = alpaka::allocAsyncBuf<float>(queue, 2 * size);
    auto d_weights = alpaka::allocAsyncBuf<float>(queue, size);
    auto d_cluster_ids = alpaka::allocAsyncBuf<int>(queue, size);
    alpaka::memcpy(queue, d_coords, h_coords);
    alpaka::memcpy(queue, d_weights, h_weights);
    alpaka::memcpy(queue, d_cluster_ids, h_cluster_ids);
    alpaka::wait(queue);

    clue::ConstPointsDevice<2> points_1(
        queue, size, d_coords.data(), d_weights.data(), d_cluster_ids.data());
    clue::ConstPointsDevice<2> points_2(queue,
                                        size,
                                        std::span{d_coords.data(), 2 * size},
                                        std::span{d_weights.data(), size},
                                        std::span{d_cluster_ids.data(), size});

    CHECK(true);
  }
  SUBCASE("Four external buffers") {
    auto h_x0 = alpaka::allocMappedBuf<float>(clue::host, clue::platform<clue::Platform>(), size);
    auto h_x1 = alpaka::allocMappedBuf<float>(clue::host, clue::platform<clue::Platform>(), size);
    auto h_weights =
        alpaka::allocMappedBuf<float>(clue::host, clue::platform<clue::Platform>(), size);
    auto h_cluster_ids =
        alpaka::allocMappedBuf<int>(clue::host, clue::platform<clue::Platform>(), size);
    std::iota(h_x0.data(), h_x0.data() + size, 0.f);
    std::iota(h_x1.data(), h_x1.data() + size, 1000.f);
    std::fill(h_weights.data(), h_weights.data() + size, 1.f);
    std::fill(h_cluster_ids.data(), h_cluster_ids.data() + size, -1);

    auto d_x0 = alpaka::allocAsyncBuf<float>(queue, size);
    auto d_x1 = alpaka::allocAsyncBuf<float>(queue, size);
    auto d_weights = alpaka::allocAsyncBuf<float>(queue, size);
    auto d_cluster_ids = alpaka::allocAsyncBuf<int>(queue, size);
    alpaka::memcpy(queue, d_x0, h_x0);
    alpaka::memcpy(queue, d_x1, h_x1);
    alpaka::memcpy(queue, d_weights, h_weights);
    alpaka::memcpy(queue, d_cluster_ids, h_cluster_ids);
    alpaka::wait(queue);

    clue::ConstPointsDevice<2> points_1(
        queue, size, d_x0.data(), d_x1.data(), d_weights.data(), d_cluster_ids.data());

    CHECK(true);
  }
}

TEST_CASE("Test extrema functions on device points column") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  std::vector<float> data(size);
  std::iota(data.begin(), data.end(), 0.0f);

  clue::PointsHost<2> h_points(queue, 1000);
  std::ranges::copy(data, h_points.coords(0).begin());
  std::ranges::copy(data, h_points.weights().begin());

  clue::PointsDevice<2> d_points(queue, size);
  clue::copyToDevice(queue, d_points, h_points);
  alpaka::wait(queue);

  // raw pointers instead of span iterators, which nvcc fails to compile with the libstdc++ of gcc 15
  auto weights = d_points.weights();
  auto max_it =
      clue::internal::algorithm::max_element(weights.data(), weights.data() + weights.size());
  auto max = 0.f;
  alpaka::memcpy(queue,
                 alpaka::createView(clue::host, &max, clue::Scalar{}),
                 alpaka::createView(queue, &(*max_it), clue::Scalar{}));
  alpaka::wait(queue);
  CHECK(max == static_cast<float>(size - 1));
}

TEST_CASE("Test reduction of device points column") {
  const auto device = clue::get_device(0u);
  clue::Queue queue(device);

  const uint32_t size = 1000;
  std::vector<float> data(size);
  std::iota(data.begin(), data.end(), 0.0f);

  clue::PointsHost<2> h_points(queue, 1000);
  std::ranges::copy(data, h_points.coords(0).begin());
  std::ranges::copy(data, h_points.weights().begin());

  clue::PointsDevice<2> d_points(queue, size);
  clue::copyToDevice(queue, d_points, h_points);
  alpaka::wait(queue);

  auto weights = d_points.weights();
  CHECK(clue::internal::algorithm::reduce(weights.data(), weights.data() + weights.size()) ==
        499500.0f);
}

TEST_CASE("Test constructor throwing conditions") {
  auto queue = clue::get_queue(0u);
  CHECK_THROWS(clue::PointsDevice<2>(queue, 0));
  CHECK_THROWS(clue::PointsDevice<2>(queue, -5));
}

TEST_CASE("Test constructors with external buffers that are too small") {
  auto queue = clue::get_queue(0u);
  const auto size = 100u;
  const auto bytes = clue::soa::host::computeSoASize<2, float>(size);
  auto buffer = alpaka::allocAsyncBuf<std::byte>(queue, bytes);
  auto input = alpaka::allocAsyncBuf<float>(queue, 3 * size);
  auto coords = alpaka::allocAsyncBuf<float>(queue, 2 * size);
  auto weights = alpaka::allocAsyncBuf<float>(queue, size);
  auto output = alpaka::allocAsyncBuf<int>(queue, size);

  SUBCASE("Whole buffer") {
    CHECK_NOTHROW(clue::PointsDevice<2>(queue, size, std::span(buffer.data(), bytes)));
    CHECK_THROWS_AS(clue::PointsDevice<2>(queue, size, std::span(buffer.data(), bytes - 1)),
                    std::invalid_argument);
  }

  SUBCASE("Input and output buffers") {
    CHECK_NOTHROW(clue::PointsDevice<2>(
        queue, size, std::span(input.data(), 3 * size), std::span(output.data(), size)));
    CHECK_THROWS_AS(
        clue::PointsDevice<2>(
            queue, size, std::span(input.data(), 3 * size - 1), std::span(output.data(), size)),
        std::invalid_argument);
    CHECK_THROWS_AS(
        clue::PointsDevice<2>(
            queue, size, std::span(input.data(), 3 * size), std::span(output.data(), size - 1)),
        std::invalid_argument);
  }

  SUBCASE("Coordinates, weights and output buffers") {
    CHECK_NOTHROW(clue::PointsDevice<2>(queue,
                                        size,
                                        std::span(coords.data(), 2 * size),
                                        std::span(weights.data(), size),
                                        std::span(output.data(), size)));
    CHECK_THROWS_WITH_AS(clue::PointsDevice<2>(queue,
                                               size,
                                               std::span(coords.data(), 2 * size - 1),
                                               std::span(weights.data(), size),
                                               std::span(output.data(), size)),
                         doctest::Contains("coordinates"),
                         std::invalid_argument);
    CHECK_THROWS_AS(clue::PointsDevice<2>(queue,
                                          size,
                                          std::span(coords.data(), 2 * size),
                                          std::span(weights.data(), size - 1),
                                          std::span(output.data(), size)),
                    std::invalid_argument);
    CHECK_THROWS_AS(clue::PointsDevice<2>(queue,
                                          size,
                                          std::span(coords.data(), 2 * size),
                                          std::span(weights.data(), size),
                                          std::span(output.data(), size - 1)),
                    std::invalid_argument);
  }
}

TEST_CASE("Test coordinate getter throwing conditions") {
  SUBCASE("Const points") {
    const uint32_t size = 1000;
    auto queue = clue::get_queue(0u);
    clue::PointsHost<2> points(queue, size);
    CHECK_THROWS(points.coords(3));
    CHECK_THROWS(points.coords(10));
  }
  SUBCASE("Non-const points") {
    const uint32_t size = 1000;
    auto queue = clue::get_queue(0u);
    const clue::PointsDevice<2> points(queue, size);
    CHECK_THROWS(points.coords(3));
    CHECK_THROWS(points.coords(10));
  }
}

TEST_CASE("Test point tags") {
  auto queue = clue::get_queue(0u);
  const uint32_t size = 1000;

  std::vector<std::uint32_t> h_tags(size);
  // reverse order, so the tags are distinct from the array index they replace
  std::iota(h_tags.rbegin(), h_tags.rend(), 0u);

  auto read_back_tags = [&](clue::PointsDevice<2>& d_points) {
    std::vector<std::uint32_t> readback(size);
    alpaka::memcpy(queue,
                   alpaka::createView(clue::host, readback.data(), size),
                   alpaka::createView(queue, d_points.view().tags().data(), size));
    alpaka::wait(queue);
    return readback;
  };

  SUBCASE("Tags are unset by default") {
    clue::PointsDevice<2> d_points(queue, size);
    CHECK_FALSE(d_points.view().has_tags());
  }

  SUBCASE("Set directly on device points") {
    clue::PointsDevice<2> d_points(queue, size);

    auto d_tags = alpaka::allocAsyncBuf<std::uint32_t>(queue, size);
    alpaka::memcpy(queue, d_tags, alpaka::createView(clue::host, h_tags.data(), size));
    alpaka::wait(queue);

    d_points.set_tags(std::span<std::uint32_t>{d_tags.data(), size});

    CHECK(d_points.view().has_tags());
    CHECK(std::ranges::equal(read_back_tags(d_points), h_tags));
  }

  SUBCASE("Tags propagate through copyToDevice") {
    clue::PointsHost<2> h_points(queue, size);
    h_points.set_tags(h_tags);

    clue::PointsDevice<2> d_points(queue, size);
    clue::copyToDevice(queue, d_points, h_points);
    alpaka::wait(queue);

    CHECK(d_points.view().has_tags());
    CHECK(std::ranges::equal(read_back_tags(d_points), h_tags));
  }
}

TEST_CASE("Test n_cluster getter") {
  auto queue = clue::get_queue(0u);

  clue::PointsHost<2> h_points = clue::read_csv<2, float>(queue, "../../../data/data_32768.csv");
  clue::PointsDevice<2> d_points(queue, h_points.size());

  const float dc{1.3f}, rhoc{10.f}, outlier{1.3f};
  clue::Clusterer<2> algo(dc, rhoc, outlier);
  algo.make_clusters(queue, h_points, d_points);

  SUBCASE("Check the number of clusters") {
    const auto n_clusters = d_points.n_clusters();
    CHECK(n_clusters == 20);
    const auto cached_n_clusters = d_points.n_clusters();
    CHECK(cached_n_clusters == n_clusters);
  }
}
