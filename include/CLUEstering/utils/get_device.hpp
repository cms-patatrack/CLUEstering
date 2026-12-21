/// @file get_device.hpp
/// @brief Provides a function to get an alpaka device by its index
/// @authors Simone Balducci, Felice Pantaleo, Marco Rovere, Wahid Redjeb, Aurora Perego, Francesco Giacomini

#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/core/detail/defines.hpp"
#include <alpaka/alpaka.hpp>
#include <cstdint>
#include <stdexcept>
#include <string>

CLUE_NAMESPACE_BEGIN

/// @brief Get the alpaka device corresponding to a given index
///
/// @param device_id The index of the device
/// @return The alpaka device corresponding to the given index
/// @throws std::runtime_error if no device with the given index is available
inline clue::Device get_device(uint32_t device_id) {
  const auto n_devices = alpaka::getDevCount(clue::Platform{});
  if (device_id >= n_devices)
    throw std::runtime_error("Invalid device index " + std::to_string(device_id) + ": only " +
                             std::to_string(n_devices) +
                             " devices are available for the selected backend.");

  return alpaka::getDevByIdx(clue::Platform{}, device_id);
}

CLUE_NAMESPACE_END
