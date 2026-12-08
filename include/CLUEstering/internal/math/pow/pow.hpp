
#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/internal/math/defines.hpp"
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

  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline float pow(float base, float exp) {
#if defined(CLUE_CUDA_DEVICE_FN)
    return ::pow(base, exp);
#elif defined(CLUE_HIP_DEVICE_FN)
    return ::pow(base, exp);
#elif defined(CLUE_SYCL_DEVICE_FN)
    return sycl::pow(base, exp);
#else
    return std::pow(base, exp);
#endif
  }

  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline double pow(double base, double exp) {
#if defined(CLUE_CUDA_DEVICE_FN)
    return ::pow(base, exp);
#elif defined(CLUE_HIP_DEVICE_FN)
    return ::pow(base, exp);
#elif defined(CLUE_SYCL_DEVICE_FN)
    return sycl::pow(base, exp);
#else
    return std::pow(base, exp);
#endif
  }

  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline float powf(float base, float exp) {
    return pow(base, exp);
  }

#if defined(CLUE_MATH_FLOAT16_ENABLED)
  ALPAKA_FN_ACC CLUE_MATH_FN_CONSTEXPR inline std::float16_t pow(std::float16_t base,
                                                                 std::float16_t exp) {
    const auto b = static_cast<float>(base);
    const auto e = static_cast<float>(exp);
    return static_cast<std::float16_t>(std::pow(b, e));
  }
#endif

}  // namespace math
CLUE_NAMESPACE_END
