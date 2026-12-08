#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include <concepts>
#include <cmath>
#include <alpaka/alpaka.hpp>

#include "CLUEstering/internal/math/defines.hpp"

#if defined(CLUE_MATH_FLOAT16_ENABLED)
#include <stdfloat>
#endif

CLUE_NAMESPACE_BEGIN
namespace math {

  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline float floor(float arg) {
#if defined(CLUE_CUDA_DEVICE_FN)
    return ::floorf(arg);
#elif defined(CLUE_HIP_DEVICE_FN)
    return ::floorf(arg);
#elif defined(CLUE_SYCL_DEVICE_FN)
    return sycl::floor(arg);
#else
    return ::floorf(arg);
#endif
  }

  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline double floor(double arg) {
#if defined(CLUE_CUDA_DEVICE_FN)
    return ::floor(arg);
#elif defined(CLUE_HIP_DEVICE_FN)
    return ::floor(arg);
#elif defined(CLUE_SYCL_DEVICE_FN)
    return sycl::floor(arg);
#else
    return ::floor(arg);
#endif
  }

#if defined(CLUE_MATH_FLOAT16_ENABLED)
  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline std::float16_t floor(std::float16_t arg) {
    const auto y = static_cast<float>(arg);
    return static_cast<std::float16_t>(::floorf(y));
  }
#endif

}  // namespace math
CLUE_NAMESPACE_END
