#pragma once
#include "vec3.h"

// Shared camera parameters for GPU rendering
struct GpuCameraParams {
    Vec3 lookFrom;
    Vec3 lookAt;
    Vec3 up;
    float fovDegrees = 45.0f;
    float aspect = 1.0f;
};