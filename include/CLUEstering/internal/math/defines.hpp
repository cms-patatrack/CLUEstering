
#pragma once

#if defined(__CUDA_ARCH__)
#define CLUE_CUDA_DEVICE_FN
#elif defined(__HIP_DEVICE_COMPILE__)
#define CLUE_HIP_DEVICE_FN
#elif defined(__SYCL_DEVICE_ONLY__)
#define CLUE_SYCL_DEVICE_FN
#endif

#if defined(_MSC_VER)
#define CLUE_MATH_FN_CONSTEXPR
#else
#define CLUE_MATH_FN_CONSTEXPR constexpr
#endif

#if defined(CLUE_FLOAT16_EXPERIMENTAL) && defined(__STDCPP_FLOAT16_T__) &&       \
    __STDCPP_FLOAT16_T__ == 1 && !defined(ALPAKA_ACC_GPU_CUDA_ENABLED) &&        \
    !defined(ALPAKA_ACC_GPU_HIP_ENABLED) && !defined(ALPAKA_ACC_SYCL_ENABLED) && \
    !defined(__CUDACC__) && !defined(__HIPCC__)
#define CLUE_MATH_FLOAT16_ENABLED
#endif
