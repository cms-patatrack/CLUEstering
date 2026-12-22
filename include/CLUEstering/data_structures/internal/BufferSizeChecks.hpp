
#pragma once

#include "CLUEstering/core/detail/defines.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

CLUE_NAMESPACE_BEGIN
namespace internal {

  inline void check_n_points(std::int32_t n_points, std::string_view container) {
    if (n_points < 0) {
      throw std::invalid_argument("Number of points passed to " + std::string(container) +
                                  " constructor must not be negative.");
    }
  }

  inline void check_buffer_size(std::size_t buffer_size,
                                std::size_t required_size,
                                std::string_view buffer,
                                std::string_view container) {
    if (buffer_size < required_size) {
      throw std::invalid_argument(
          "The " + std::string(buffer) + " buffer passed to " + std::string(container) +
          " constructor is too small: it has size " + std::to_string(buffer_size) +
          ", but at least " + std::to_string(required_size) +
          " elements are needed for the declared number of points.");
    }
  }

  template <std::size_t Ndim, typename TValue>
  constexpr std::size_t external_soa_bytes(std::int32_t n_points) {
    return ((Ndim + 1) * sizeof(TValue) + sizeof(int)) * static_cast<std::size_t>(n_points);
  }

}  // namespace internal
CLUE_NAMESPACE_END
