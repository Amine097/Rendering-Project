
#pragma once
#include <vector>
#include "vec3.h"
#include "triangle.h"
#include "stats.h"
#include "bvh.h"
#include "color.h"
#include "gpu_common.h"  // Use shared definition

// Flat GPU-friendly node
struct GpuBVHNode {
    Vec3 bmin, bmax;
    int left = -1;
    int right = -1;
    int first = 0;   // index into primIndices
    int count = 0;   // number of prims in leaf
    int isLeaf = 0;
};

struct FlatBVH {
    std::vector<GpuBVHNode> nodes;
    std::vector<int> primIndices;
};

// Flatten BVH from CPU structure
FlatBVH flattenBVH(const BVHAccel& bvh);

// Create GPU camera params
GpuCameraParams makeGpuCamera(
    const Vec3& lookFrom,
    const Vec3& lookAt,
    const Vec3& up,
    float fovDegrees,
    float aspect);

// Render with GPU BVH
bool renderImageGpuBVH(
    const std::vector<Triangle>& tris,
    const FlatBVH& flat,
    int width,
    int height,
    const GpuCameraParams& cam,
    std::vector<Color>& pixels,
    std::vector<RayStats>& stats,
    double& renderMs);