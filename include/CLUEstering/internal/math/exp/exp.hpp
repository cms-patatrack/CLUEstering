
#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/internal/math/defines.hpp"
#include <concepts>
#include <alpaka/alpaka.hpp>

#if !defined(ALPAKA_ACC_GPU_CUDA_ENABLED) && !defined(ALPAKA_ACC_GPU_HIP_ENABLED) && \
    !defined(ALPAKA_ACC_SYCL_ENABLED)
#include <cmath>
#endif

#if defined(CLUE_MATH_FLOAT16_ENABLED)
#include <stdfloat>
#endif

CLUE_NAMESPACE_BEGIN
namespace math {

  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline float exp(float x) {
#if defined(CLUE_CUDA_DEVICE_FN)
    return ::exp(x);
#elif defined(CLUE_HIP_DEVICE_FN)
    return ::exp(x);
#elif defined(CLUE_SYCL_DEVICE_FN)
    return sycl::exp(x);
#else
    return std::exp(x);
#endif
  }

  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline double exp(double x) {
#if defined(CLUE_CUDA_DEVICE_FN)
    return ::exp(x);
#elif defined(CLUE_HIP_DEVICE_FN)
    return ::exp(x);
#elif defined(CLUE_SYCL_DEVICE_FN)
    return sycl::exp(x);
#else
    return std::exp(x);
#endif
  }

  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline float expf(float x) { return exp(x); }

  template <std::integral T>
  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline double exp(T x) {
    return exp(static_cast<double>(x));
  }

#if defined(CLUE_MATH_FLOAT16_ENABLED)
  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline std::float16_t exp(std::float16_t x) {
    const auto y = static_cast<float>(x);
    return static_cast<std::float16_t>(std::exp(y));
  }
#endif

}  // namespace math
CLUE_NAMESPACE_END
