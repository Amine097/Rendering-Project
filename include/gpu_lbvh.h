#pragma once
#include <vector>
#include "triangle.h"
#include "color.h"
#include "stats.h"
#include "gpu_common.h"

// Build and render using complete GPU LBVH pipeline
// This builds the BVH entirely on GPU (unlike gpu_bvh which builds on CPU)
bool buildAndRenderGpuLBVH(
    const std::vector<Triangle>& tris,
    int width,
    int height,
    const GpuCameraParams& cam,
    std::vector<Color>& pixels,
    std::vector<RayStats>& stats,
    double& buildMs,
    double& renderMs);