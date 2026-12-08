
#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/detail/concepts.hpp"
#include "CLUEstering/internal/math/defines.hpp"
#include <alpaka/alpaka.hpp>

#if !defined(ALPAKA_ACC_GPU_CUDA_ENABLED) && !defined(ALPAKA_ACC_GPU_HIP_ENABLED) && \
    !defined(ALPAKA_ACC_SYCL_ENABLED)
#include <algorithm>
#endif

#if defined(CLUE_MATH_FLOAT16_ENABLED)
#include <stdfloat>
#endif

CLUE_NAMESPACE_BEGIN
namespace math {

  template <clue::concepts::Numeric T>
  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline T min(const T& a, const T& b) {
#if defined(CLUE_CUDA_DEVICE_FN)
    return ::min(a, b);
#elif defined(CLUE_HIP_DEVICE_FN)
    return ::min(a, b);
#elif defined(CLUE_SYCL_DEVICE_FN)
    return sycl::min(a, b);
#else
    return std::min(a, b);
#endif
  }

  template <clue::concepts::Numeric T, typename Compare>
  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline T min(const T& a, const T& b, Compare comp) {
#if defined(CLUE_CUDA_DEVICE_FN)
    return ::min(a, b, comp);
#elif defined(CLUE_HIP_DEVICE_FN)
    return ::min(a, b, comp);
#elif defined(CLUE_SYCL_DEVICE_FN)
    return sycl::min(a, b, comp);
#else
    return std::min(a, b, comp);
#endif
  }

#if defined(CLUE_MATH_FLOAT16_ENABLED)
  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline std::float16_t min(const std::float16_t& a,
                                                                 const std::float16_t& b) {
    const auto x = static_cast<float>(a);
    const auto y = static_cast<float>(b);
    return static_cast<std::float16_t>(std::min(x, y));
  }
#endif

}  // namespace math
CLUE_NAMESPACE_END
