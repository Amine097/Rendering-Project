#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <iostream>
#include <vector>
#include <cmath>

#include "gpu_naive.h"
#include "triangle.h"
#include "vec3.h"
#include "color.h"
#include "stats.h"

// ---- Device-side basic math ----

struct float3x {
    float x, y, z;
};

__host__ __device__ inline float3x make_f3(float x, float y, float z) {
    float3x r; r.x = x; r.y = y; r.z = z; return r;
}

__host__ __device__ inline float3x f3_add(const float3x& a, const float3x& b) {
    return make_f3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__host__ __device__ inline float3x f3_sub(const float3x& a, const float3x& b) {
    return make_f3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__host__ __device__ inline float3x f3_mul(const float3x& a, float s) {
    return make_f3(a.x * s, a.y * s, a.z * s);
}

__host__ __device__ inline float f3_dot(const float3x& a, const float3x& b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

__host__ __device__ inline float3x f3_cross(const float3x& a, const float3x& b) {
    return make_f3(
        a.y*b.z - a.z*b.y,
        a.z*b.x - a.x*b.z,
        a.x*b.y - a.y*b.x
    );
}

__host__ __device__ inline float3x f3_normalize(const float3x& v) {
    float len2 = v.x*v.x + v.y*v.y + v.z*v.z;
    if (len2 <= 0.0f) return make_f3(0,0,0);
    float inv = rsqrtf(len2);
    return make_f3(v.x * inv, v.y * inv, v.z * inv);
}

// ---- GPU triangle struct ----

struct GpuTriangle {
    float3x v0, v1, v2;
    float3x n0, n1, n2;
};

struct GpuRay {
    float3x origin;
    float3x dir;
};

// ---- Camera params on device ----

struct GpuCamInternal {
    float3x origin;
    float3x lowerLeftCorner;
    float3x horizontal;
    float3x vertical;
};

__host__ GpuCamInternal makeGpuCamInternal(const GpuCameraParams& p) {
    float theta = p.fovDegrees * 3.14159265f / 180.0f;
    float h = std::tan(theta * 0.5f);
    float viewportHeight = 2.0f * h;
    float viewportWidth = p.aspect * viewportHeight;

    float3x lookFrom = make_f3(p.lookFrom.x, p.lookFrom.y, p.lookFrom.z);
    float3x lookAt   = make_f3(p.lookAt.x,   p.lookAt.y,   p.lookAt.z);
    float3x up       = make_f3(p.up.x,       p.up.y,       p.up.z);

    float3x w = f3_normalize(f3_sub(lookFrom, lookAt));
    float3x u = f3_normalize(f3_cross(up, w));
    float3x v = f3_cross(w, u);

    GpuCamInternal cam;
    cam.origin = lookFrom;
    cam.horizontal = f3_mul(u, viewportWidth);
    cam.vertical   = f3_mul(v, viewportHeight);
    cam.lowerLeftCorner = f3_sub(
        f3_sub(f3_sub(lookFrom, f3_mul(cam.horizontal, 0.5f)),
                          f3_mul(cam.vertical,   0.5f)),
        w);
    return cam;
}

// ---- Möller–Trumbore on GPU ----

__device__ bool intersectTriangleGPU(const GpuRay& ray,
                                     const GpuTriangle& tri,
                                     float& tClosest,
                                     float& outT,
                                     float3x& outNormal)
{
    const float EPS = 1e-7f;
    float3x edge1 = f3_sub(tri.v1, tri.v0);
    float3x edge2 = f3_sub(tri.v2, tri.v0);
    float3x h = f3_cross(ray.dir, edge2);
    float a = f3_dot(edge1, h);
    if (a > -EPS && a < EPS) return false;

    float f = 1.0f / a;
    float3x s = f3_sub(ray.origin, tri.v0);
    float u = f * f3_dot(s, h);
    if (u < 0.0f || u > 1.0f) return false;

    float3x q = f3_cross(s, edge1);
    float v = f * f3_dot(ray.dir, q);
    if (v < 0.0f || u + v > 1.0f) return false;

    float t = f * f3_dot(edge2, q);
    if (t > 0.001f && t < tClosest) {
        tClosest = t;
        outT = t;
        float3x n = f3_add(
            f3_add(f3_mul(tri.n0, (1.0f - u - v)),
                   f3_mul(tri.n1, u)),
            f3_mul(tri.n2, v));
        outNormal = f3_normalize(n);
        return true;
    }
    return false;
}

// ---- Shade on GPU (same as CPU: normal->color) ----

__device__ float3x shadeNormal(const float3x& n) {
    float3x nn = make_f3(0.5f * (n.x + 1.0f),
                         0.5f * (n.y + 1.0f),
                         0.5f * (n.z + 1.0f));
    return nn;
}

// ---- Kernel ----

__global__ void renderNaiveKernel(const GpuTriangle* tris,
                                  int numTris,
                                  int width,
                                  int height,
                                  GpuCamInternal cam,
                                  float3x* outPixels,
                                  int* outTriTests)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;

    int idx = py * width + px;

    float u = float(px) / float(width - 1);
    float v = 1.0f - float(py) / float(height - 1);

    float3x dir = f3_sub(
        f3_add(
            f3_add(cam.lowerLeftCorner, f3_mul(cam.horizontal, u)),
            f3_mul(cam.vertical, v)),
        cam.origin);
    dir = f3_normalize(dir);

    GpuRay ray;
    ray.origin = cam.origin;
    ray.dir = dir;

    float tClosest = 1e30f;
    float hitT = 0.0f;
    float3x hitN = make_f3(0,0,0);
    bool hit = false;

    int triTests = 0;

    for (int i = 0; i < numTris; ++i) {
        float tTmp = tClosest;
        float3x nTmp;
        if (intersectTriangleGPU(ray, tris[i], tTmp, hitT, nTmp)) {
            hit = true;
            tClosest = tTmp;
            hitN = nTmp;
        }
        triTests++;
    }

    outTriTests[idx] = triTests;

    if (hit) {
        outPixels[idx] = shadeNormal(hitN);
    } else {
        outPixels[idx] = make_f3(0,0,0);
    }
}

// ---- Host wrapper ----

bool renderImageNaiveGPU(const std::vector<Triangle>& tris,
                         int width,
                         int height,
                         const GpuCameraParams& camParams,
                         std::vector<Color>& outPixels,
                         std::vector<RayStats>& outStats,
                         double& outRenderMs)
{
    if (tris.empty()) {
        std::cerr << "GPU render: no triangles\n";
        return false;
    }

    int numTris = static_cast<int>(tris.size());
    size_t triBytes = sizeof(GpuTriangle) * numTris;
    size_t pixelBytes = sizeof(float3x) * width * height;
    size_t triTestsBytes = sizeof(int) * width * height;

    // Host -> device triangles
    GpuTriangle* d_tris = nullptr;
    float3x* d_pixels = nullptr;
    int* d_triTests = nullptr;

    cudaError_t err;

    err = cudaMalloc(&d_tris, triBytes);
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc d_tris failed: " << cudaGetErrorString(err) << "\n";
        return false;
    }

    err = cudaMalloc(&d_pixels, pixelBytes);
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc d_pixels failed: " << cudaGetErrorString(err) << "\n";
        cudaFree(d_tris);
        return false;
    }

    err = cudaMalloc(&d_triTests, triTestsBytes);
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc d_triTests failed: " << cudaGetErrorString(err) << "\n";
        cudaFree(d_tris);
        cudaFree(d_pixels);
        return false;
    }

    // Prepare host-side GPU triangles
    std::vector<GpuTriangle> h_tris(numTris);
    for (int i = 0; i < numTris; ++i) {
        const Triangle& t = tris[i];
        h_tris[i].v0 = make_f3(t.v0.x, t.v0.y, t.v0.z);
        h_tris[i].v1 = make_f3(t.v1.x, t.v1.y, t.v1.z);
        h_tris[i].v2 = make_f3(t.v2.x, t.v2.y, t.v2.z);
        h_tris[i].n0 = make_f3(t.n0.x, t.n0.y, t.n0.z);
        h_tris[i].n1 = make_f3(t.n1.x, t.n1.y, t.n1.z);
        h_tris[i].n2 = make_f3(t.n2.x, t.n2.y, t.n2.z);
    }

    err = cudaMemcpy(d_tris, h_tris.data(), triBytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy d_tris failed: " << cudaGetErrorString(err) << "\n";
        cudaFree(d_tris);
        cudaFree(d_pixels);
        cudaFree(d_triTests);
        return false;
    }

    // Camera
    GpuCamInternal camInt = makeGpuCamInternal(camParams);

    // Launch kernel
    dim3 blockDim(16, 16);
    dim3 gridDim((width  + blockDim.x - 1) / blockDim.x,
                 (height + blockDim.y - 1) / blockDim.y);

    cudaEvent_t evStart, evEnd;
    cudaEventCreate(&evStart);
    cudaEventCreate(&evEnd);

    cudaEventRecord(evStart);
    renderNaiveKernel<<<gridDim, blockDim>>>(d_tris, numTris, width, height, camInt, d_pixels, d_triTests);
    cudaEventRecord(evEnd);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "Kernel launch error: " << cudaGetErrorString(err) << "\n";
        cudaFree(d_tris);
        cudaFree(d_pixels);
        cudaFree(d_triTests);
        return false;
    }

    cudaEventSynchronize(evEnd);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, evStart, evEnd);
    outRenderMs = ms;

    cudaEventDestroy(evStart);
    cudaEventDestroy(evEnd);

    // Copy back pixels and tri tests
    std::vector<float3x> h_pixels(width * height);
    std::vector<int> h_triTests(width * height);

    cudaMemcpy(h_pixels.data(), d_pixels, pixelBytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_triTests.data(), d_triTests, triTestsBytes, cudaMemcpyDeviceToHost);

    cudaFree(d_tris);
    cudaFree(d_pixels);
    cudaFree(d_triTests);

    // Fill output
    outPixels.resize(width * height);
    outStats.resize(width * height);
    for (int i = 0; i < width * height; ++i) {
        outPixels[i] = Color(h_pixels[i].x, h_pixels[i].y, h_pixels[i].z);
        RayStats st;
        st.triTests = h_triTests[i];
        st.nodeTests = 0;
        outStats[i] = st;
    }

    return true;
}