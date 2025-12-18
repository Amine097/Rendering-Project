#pragma once
#include <algorithm>
#include <cstdint>
#include "vec3.h"

// alias: use Vec3 for RGB
using Color = Vec3;

inline uint8_t toByte(float x) {
    x = std::clamp(x, 0.0f, 1.0f);
    return static_cast<uint8_t>(std::round(x * 255.0f));
}
