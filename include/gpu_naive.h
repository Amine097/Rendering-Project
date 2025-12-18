#pragma once
#include <vector>
#include <string>
#include "triangle.h"
#include "color.h"
#include "stats.h"
#include "gpu_common.h"  // Use shared definition

// Render using GPU naive ray casting (no BVH).
// Returns true on success, false on CUDA error.
// Fills pixels and stats, and writes render time in ms.
bool renderImageNaiveGPU(const std::vector<Triangle>& tris,
    int width,
    int height,
    const GpuCameraParams& camParams,
    std::vector<Color>& outPixels,
    std::vector<RayStats>& outStats,
    double& outRenderMs);
