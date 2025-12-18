#include "gpu_bvh.h"
#include "bvh.h"
#include "camera.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <iostream>
#include <vector>

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error in " << __FILE__ << ":" << __LINE__ \
                      << " - " << cudaGetErrorString(err) << "\n"; \
            return false; \
        } \
    } while(0)

// Device-side triangle structure
struct DevTriangle {
    float3 v0, v1, v2;
    float3 n0, n1, n2;
};

// Device-side BVH node
struct DevBVHNode {
    float3 bmin, bmax;
    int left, right;
    int first, count;
};

// Device intersection functions
__device__ inline float3 make_float3_from_vec(const Vec3& v) {
    return make_float3(v.x, v.y, v.z);
}

__device__ inline float3 operator-(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ inline float3 operator+(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ inline float3 operator*(float s, const float3& v) {
    return make_float3(s * v.x, s * v.y, s * v.z);
}

__device__ inline float3 operator*(const float3& v, float s) {
    return make_float3(s * v.x, s * v.y, s * v.z);
}

__device__ inline float dot(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ inline float3 cross(const float3& a, const float3& b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

__device__ inline float3 normalize(const float3& v) {
    float len = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len > 0.0f) {
        float inv = 1.0f / len;
        return make_float3(v.x * inv, v.y * inv, v.z * inv);
    }
    return make_float3(0.0f, 0.0f, 0.0f);
}

// Ray-AABB intersection (slab method)
__device__ bool intersectAABB(const float3& bmin, const float3& bmax,
                               const float3& origin, const float3& dir,
                               float tMin, float tMax) {
    float t0 = tMin;
    float t1 = tMax;

    for (int i = 0; i < 3; ++i) {
        float o = (i == 0) ? origin.x : (i == 1) ? origin.y : origin.z;
        float d = (i == 0) ? dir.x : (i == 1) ? dir.y : dir.z;
        float bmin_i = (i == 0) ? bmin.x : (i == 1) ? bmin.y : bmin.z;
        float bmax_i = (i == 0) ? bmax.x : (i == 1) ? bmax.y : bmax.z;

        if (fabsf(d) < 1e-8f) {
            if (o < bmin_i || o > bmax_i) return false;
            continue;
        }

        float invD = 1.0f / d;
        float t_near = (bmin_i - o) * invD;
        float t_far = (bmax_i - o) * invD;

        if (t_near > t_far) {
            float tmp = t_near;
            t_near = t_far;
            t_far = tmp;
        }

        t0 = fmaxf(t0, t_near);
        t1 = fminf(t1, t_far);

        if (t1 < t0) return false;
    }
    return true;
}

// Möller-Trumbore ray-triangle intersection
__device__ bool intersectTriangle(const float3& origin, const float3& dir,
                                   const DevTriangle& tri,
                                   float tMin, float& tHit,
                                   float3& normal) {
    const float EPS = 1e-7f;
    
    float3 edge1 = tri.v1 - tri.v0;
    float3 edge2 = tri.v2 - tri.v0;
    float3 h = cross(dir, edge2);
    float a = dot(edge1, h);

    if (fabsf(a) < EPS) return false;

    float f = 1.0f / a;
    float3 s = origin - tri.v0;
    float u = f * dot(s, h);

    if (u < 0.0f || u > 1.0f) return false;

    float3 q = cross(s, edge1);
    float v = f * dot(dir, q);

    if (v < 0.0f || u + v > 1.0f) return false;

    float t = f * dot(edge2, q);

    if (t > tMin && t < tHit) {
        tHit = t;
        // Interpolate normals
        float w = 1.0f - u - v;
        normal = normalize(w * tri.n0 + u * tri.n1 + v * tri.n2);
        return true;
    }

    return false;
}

// GPU BVH traversal kernel
__global__ void traceBVHKernel(
    const DevBVHNode* nodes,
    const int* primIndices,
    const DevTriangle* triangles,
    int rootIdx,
    int width,
    int height,
    float3 camOrigin,
    float3 camLowerLeft,
    float3 camHorizontal,
    float3 camVertical,
    float3* outColors,
    int* outNodeTests,
    int* outTriTests)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int pixelIdx = y * width + x;

    // Generate ray
    float u = float(x) / float(width - 1);
    float v = 1.0f - float(y) / float(height - 1);

    float3 rayDir = camLowerLeft + u * camHorizontal + v * camVertical - camOrigin;
    rayDir = normalize(rayDir);

    const float tMin = 0.001f;
    const float tMax = 1e30f;

    // Traversal
    bool hit = false;
    float tClosest = tMax;
    float3 hitNormal = make_float3(0.0f, 0.0f, 0.0f);

    int nodeTests = 0;
    int triTests = 0;

    // Stack-based traversal
    int stack[64];
    int sp = 0;
    stack[sp++] = rootIdx;

    while (sp > 0) {
        int nodeIdx = stack[--sp];
        const DevBVHNode& node = nodes[nodeIdx];

        nodeTests++;

        if (!intersectAABB(node.bmin, node.bmax, camOrigin, rayDir, tMin, tClosest))
            continue;

        // Leaf node
        if (node.count > 0) {
            for (int i = 0; i < node.count; ++i) {
                int primIdx = primIndices[node.first + i];
                const DevTriangle& tri = triangles[primIdx];

                triTests++;

                float3 normal;
                if (intersectTriangle(camOrigin, rayDir, tri, tMin, tClosest, normal)) {
                    hit = true;
                    hitNormal = normal;
                }
            }
        }
        else {
            // Internal node - push children
            if (node.left >= 0) stack[sp++] = node.left;
            if (node.right >= 0) stack[sp++] = node.right;
        }
    }

    // Shading
    float3 color;
    if (hit) {
        // Normal-based shading
        color = 0.5f * (hitNormal + make_float3(1.0f, 1.0f, 1.0f));
    } else {
        color = make_float3(0.0f, 0.0f, 0.0f);
    }

    outColors[pixelIdx] = color;
    outNodeTests[pixelIdx] = nodeTests;
    outTriTests[pixelIdx] = triTests;
}

// Host function: Flatten BVH from CPU structure
FlatBVH flattenBVH(const BVHAccel& bvh) {
    FlatBVH flat;
    
    const auto& cpuNodes = bvh.nodes();
    const auto& cpuPrimIndices = bvh.primIndices();
    
    flat.nodes.resize(cpuNodes.size());
    flat.primIndices = cpuPrimIndices;
    
    for (size_t i = 0; i < cpuNodes.size(); ++i) {
        const BVHNode& src = cpuNodes[i];
        GpuBVHNode& dst = flat.nodes[i];
        
        dst.bmin = src.bbox.min;
        dst.bmax = src.bbox.max;
        dst.left = src.left;
        dst.right = src.right;
        dst.first = src.start;
        dst.count = src.count;
        dst.isLeaf = src.isLeaf() ? 1 : 0;
    }
    
    return flat;
}

// Host function: Create GPU camera params
GpuCameraParams makeGpuCamera(
    const Vec3& lookFrom,
    const Vec3& lookAt,
    const Vec3& up,
    float fovDegrees,
    float aspect)
{
    GpuCameraParams cam;
    cam.lookFrom = lookFrom;
    cam.lookAt = lookAt;
    cam.up = up;
    cam.fovDegrees = fovDegrees;
    cam.aspect = aspect;
    return cam;
}

// Host function: Render with GPU BVH
bool renderImageGpuBVH(
    const std::vector<Triangle>& tris,
    const FlatBVH& flat,
    int width,
    int height,
    const GpuCameraParams& cam,
    std::vector<Color>& pixels,
    std::vector<RayStats>& stats,
    double& renderMs)
{
    // Setup camera (same as Camera class)
    float theta = cam.fovDegrees * 3.14159265f / 180.0f;
    float h = tanf(theta * 0.5f);
    float viewportHeight = 2.0f * h;
    float viewportWidth = cam.aspect * viewportHeight;

    Vec3 w = normalize(cam.lookFrom - cam.lookAt);
    Vec3 u = normalize(cross(cam.up, w));
    Vec3 v = cross(w, u);

    Vec3 origin = cam.lookFrom;
    Vec3 horizontal = viewportWidth * u;
    Vec3 vertical = viewportHeight * v;
    Vec3 lowerLeftCorner = origin - horizontal * 0.5f - vertical * 0.5f - w;

    // Convert to float3
    float3 camOrigin = make_float3(origin.x, origin.y, origin.z);
    float3 camLowerLeft = make_float3(lowerLeftCorner.x, lowerLeftCorner.y, lowerLeftCorner.z);
    float3 camHorizontal = make_float3(horizontal.x, horizontal.y, horizontal.z);
    float3 camVertical = make_float3(vertical.x, vertical.y, vertical.z);

    // Allocate device memory
    DevBVHNode* d_nodes = nullptr;
    int* d_primIndices = nullptr;
    DevTriangle* d_triangles = nullptr;
    float3* d_colors = nullptr;
    int* d_nodeTests = nullptr;
    int* d_triTests = nullptr;

    size_t nodeBytes = flat.nodes.size() * sizeof(DevBVHNode);
    size_t primBytes = flat.primIndices.size() * sizeof(int);
    size_t triBytes = tris.size() * sizeof(DevTriangle);
    size_t pixelBytes = width * height * sizeof(float3);
    size_t statsBytes = width * height * sizeof(int);

    CUDA_CHECK(cudaMalloc(&d_nodes, nodeBytes));
    CUDA_CHECK(cudaMalloc(&d_primIndices, primBytes));
    CUDA_CHECK(cudaMalloc(&d_triangles, triBytes));
    CUDA_CHECK(cudaMalloc(&d_colors, pixelBytes));
    CUDA_CHECK(cudaMalloc(&d_nodeTests, statsBytes));
    CUDA_CHECK(cudaMalloc(&d_triTests, statsBytes));

    // Convert and copy BVH nodes
    std::vector<DevBVHNode> devNodes(flat.nodes.size());
    for (size_t i = 0; i < flat.nodes.size(); ++i) {
        const GpuBVHNode& src = flat.nodes[i];
        DevBVHNode& dst = devNodes[i];
        dst.bmin = make_float3(src.bmin.x, src.bmin.y, src.bmin.z);
        dst.bmax = make_float3(src.bmax.x, src.bmax.y, src.bmax.z);
        dst.left = src.left;
        dst.right = src.right;
        dst.first = src.first;
        dst.count = src.count;
    }

    CUDA_CHECK(cudaMemcpy(d_nodes, devNodes.data(), nodeBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_primIndices, flat.primIndices.data(), primBytes, cudaMemcpyHostToDevice));

    // Convert and copy triangles
    std::vector<DevTriangle> devTris(tris.size());
    for (size_t i = 0; i < tris.size(); ++i) {
        const Triangle& src = tris[i];
        DevTriangle& dst = devTris[i];
        dst.v0 = make_float3(src.v0.x, src.v0.y, src.v0.z);
        dst.v1 = make_float3(src.v1.x, src.v1.y, src.v1.z);
        dst.v2 = make_float3(src.v2.x, src.v2.y, src.v2.z);
        dst.n0 = make_float3(src.n0.x, src.n0.y, src.n0.z);
        dst.n1 = make_float3(src.n1.x, src.n1.y, src.n1.z);
        dst.n2 = make_float3(src.n2.x, src.n2.y, src.n2.z);
    }

    CUDA_CHECK(cudaMemcpy(d_triangles, devTris.data(), triBytes, cudaMemcpyHostToDevice));

    // Launch kernel
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    traceBVHKernel<<<gridSize, blockSize>>>(
        d_nodes,
        d_primIndices,
        d_triangles,
        0, // root index
        width,
        height,
        camOrigin,
        camLowerLeft,
        camHorizontal,
        camVertical,
        d_colors,
        d_nodeTests,
        d_triTests
    );

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    renderMs = milliseconds;

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy results back
    std::vector<float3> h_colors(width * height);
    std::vector<int> h_nodeTests(width * height);
    std::vector<int> h_triTests(width * height);

    CUDA_CHECK(cudaMemcpy(h_colors.data(), d_colors, pixelBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nodeTests.data(), d_nodeTests, statsBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_triTests.data(), d_triTests, statsBytes, cudaMemcpyDeviceToHost));

    // Convert to output format
    pixels.resize(width * height);
    stats.resize(width * height);

    for (int i = 0; i < width * height; ++i) {
        pixels[i] = Color(h_colors[i].x, h_colors[i].y, h_colors[i].z);
        stats[i].nodeTests = h_nodeTests[i];
        stats[i].triTests = h_triTests[i];
    }

    // Cleanup
    cudaFree(d_nodes);
    cudaFree(d_primIndices);
    cudaFree(d_triangles);
    cudaFree(d_colors);
    cudaFree(d_nodeTests);
    cudaFree(d_triTests);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return true;
}