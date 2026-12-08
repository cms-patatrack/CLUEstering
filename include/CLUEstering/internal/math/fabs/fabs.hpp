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

  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline float fabs(float arg) {
#if defined(CLUE_CUDA_DEVICE_FN)
    return ::fabsf(arg);
#elif defined(CLUE_HIP_DEVICE_FN)
    return ::fabsf(arg);
#elif defined(CLUE_SYCL_DEVICE_FN)
    return sycl::fabs(arg);
#else
    return ::fabsf(arg);
#endif
  }

  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline double fabs(double arg) {
#if defined(CLUE_CUDA_DEVICE_FN)
    return ::fabs(arg);
#elif defined(CLUE_HIP_DEVICE_FN)
    return ::fabs(arg);
#elif defined(CLUE_SYCL_DEVICE_FN)
    return sycl::fabs(arg);
#else
    return ::fabs(arg);
#endif
  }

#if defined(CLUE_MATH_FLOAT16_ENABLED)
  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline std::float16_t fabs(std::float16_t arg) {
    const auto y = static_cast<float>(arg);
    return static_cast<std::float16_t>(::fabsf(y));
  }
#endif

}  // namespace math
CLUE_NAMESPACE_END
