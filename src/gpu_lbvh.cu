#include "gpu_lbvh.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/scan.h>
#include <iostream>
#include <algorithm>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                      << " - " << cudaGetErrorString(err) << "\n"; \
            return false; \
        } \
    } while(0)

// Device structures
struct DevTriangle {
    float3 v0, v1, v2;
    float3 n0, n1, n2;
};

struct DevLBVHNode {
    float3 bmin, bmax;
    int left, right;
    int primIdx;  // for leaves
    int isLeaf;
};

// Device helper functions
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

__device__ inline float3 fminf3(const float3& a, const float3& b) {
    return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z));
}

__device__ inline float3 fmaxf3(const float3& a, const float3& b) {
    return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z));
}

// Morton code generation
__device__ inline unsigned int expandBits(unsigned int v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

__device__ inline unsigned int morton3D(float x, float y, float z) {
    x = fminf(fmaxf(x, 0.0f), 0.999999f);
    y = fminf(fmaxf(y, 0.0f), 0.999999f);
    z = fminf(fmaxf(z, 0.0f), 0.999999f);
    
    unsigned int xx = expandBits((unsigned int)(x * 1024.0f));
    unsigned int yy = expandBits((unsigned int)(y * 1024.0f));
    unsigned int zz = expandBits((unsigned int)(z * 1024.0f));
    
    return (xx << 0) | (yy << 1) | (zz << 2);
}

// Compute triangle bounds and centroid
__global__ void computeBoundsAndCentroidsKernel(
    const DevTriangle* triangles,
    int numTris,
    float3* bounds_min,
    float3* bounds_max,
    float3* centroids)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numTris) return;
    
    const DevTriangle& tri = triangles[idx];
    
    float3 bmin = fminf3(tri.v0, fminf3(tri.v1, tri.v2));
    float3 bmax = fmaxf3(tri.v0, fmaxf3(tri.v1, tri.v2));
    
    bounds_min[idx] = bmin;
    bounds_max[idx] = bmax;
    centroids[idx] = (tri.v0 + tri.v1 + tri.v2) * (1.0f / 3.0f);
}

// Compute scene bounds (reduction)
__global__ void reduceSceneBoundsKernel(
    const float3* bounds_min,
    const float3* bounds_max,
    int numTris,
    float3* sceneBoundsMin,
    float3* sceneBoundsMax)
{
    __shared__ float3 smin[256];
    __shared__ float3 smax[256];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data
    if (idx < numTris) {
        smin[tid] = bounds_min[idx];
        smax[tid] = bounds_max[idx];
    } else {
        smin[tid] = make_float3(1e30f, 1e30f, 1e30f);
        smax[tid] = make_float3(-1e30f, -1e30f, -1e30f);
    }
    __syncthreads();
    
    // Reduce in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && idx + s < numTris) {
            smin[tid] = fminf3(smin[tid], smin[tid + s]);
            smax[tid] = fmaxf3(smax[tid], smax[tid + s]);
        }
        __syncthreads();
    }
    
    // Write result for this block
    if (tid == 0) {
        sceneBoundsMin[blockIdx.x] = smin[0];
        sceneBoundsMax[blockIdx.x] = smax[0];
    }
}

// Generate Morton codes
__global__ void generateMortonCodesKernel(
    const float3* centroids,
    int numTris,
    float3 sceneMin,
    float3 sceneMax,
    unsigned long long* mortonCodes)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numTris) return;
    
    float3 centroid = centroids[idx];
    float3 extent = sceneMax - sceneMin;
    
    // Avoid division by zero
    extent.x = fmaxf(extent.x, 1e-6f);
    extent.y = fmaxf(extent.y, 1e-6f);
    extent.z = fmaxf(extent.z, 1e-6f);
    
    // Normalize to [0,1]
    float nx = (centroid.x - sceneMin.x) / extent.x;
    float ny = (centroid.y - sceneMin.y) / extent.y;
    float nz = (centroid.z - sceneMin.z) / extent.z;
    
    unsigned int morton = morton3D(nx, ny, nz);
    
    // Extended key: morton in high bits, index in low bits
    mortonCodes[idx] = ((unsigned long long)morton << 32) | (unsigned long long)idx;
}

// Count leading zeros
__device__ inline int clz64(unsigned long long x) {
    if (x == 0) return 64;
    return __clzll(x);
}

// Compute delta between two keys
__device__ inline int delta(const unsigned long long* sortedKeys, int i, int j, int numKeys) {
    if (j < 0 || j >= numKeys) return -1;
    return clz64(sortedKeys[i] ^ sortedKeys[j]);
}

// Determine range for internal node
__device__ inline void determineRange(
    const unsigned long long* sortedKeys,
    int numLeaves,
    int i,
    int* first,
    int* last)
{
    // Direction
    int d = (delta(sortedKeys, i, i + 1, numLeaves) - 
             delta(sortedKeys, i, i - 1, numLeaves)) >= 0 ? 1 : -1;
    
    int deltaMin = delta(sortedKeys, i, i - d, numLeaves);
    
    // Binary search for range length
    int lmax = 2;
    while (delta(sortedKeys, i, i + lmax * d, numLeaves) > deltaMin) {
        lmax *= 2;
    }
    
    int l = 0;
    for (int t = lmax / 2; t >= 1; t /= 2) {
        if (delta(sortedKeys, i, i + (l + t) * d, numLeaves) > deltaMin) {
            l += t;
        }
    }
    
    int j = i + l * d;
    *first = min(i, j);
    *last = max(i, j);
}

// Find split position
__device__ inline int findSplit(
    const unsigned long long* sortedKeys,
    int first,
    int last)
{
    int commonPrefix = delta(sortedKeys, first, last, last + 1);
    
    int split = first;
    int step = last - first;
    
    do {
        step = (step + 1) >> 1;
        int newSplit = split + step;
        
        if (newSplit < last) {
            int splitPrefix = delta(sortedKeys, first, newSplit, last + 1);
            if (splitPrefix > commonPrefix) {
                split = newSplit;
            }
        }
    } while (step > 1);
    
    return split;
}

// Build BVH topology in parallel
__global__ void buildTopologyKernel(
    const unsigned long long* sortedKeys,
    int numLeaves,
    DevLBVHNode* nodes,
    int* parents)  // ← ADDED parent array
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Leaf nodes
    if (idx >= numLeaves && idx < 2 * numLeaves - 1) {
        int leafIdx = idx - numLeaves;
        unsigned int primIdx = (unsigned int)(sortedKeys[leafIdx] & 0xFFFFFFFFull);
        
        nodes[idx].left = -1;
        nodes[idx].right = -1;
        nodes[idx].primIdx = primIdx;
        nodes[idx].isLeaf = 1;
        return;
    }
    
    // Internal nodes
    if (idx < numLeaves - 1) {
        int first, last;
        determineRange(sortedKeys, numLeaves, idx, &first, &last);
        
        int split = findSplit(sortedKeys, first, last);
        
        int leftChild = (split == first) ? (numLeaves + split) : split;
        int rightChild = (split + 1 == last) ? (numLeaves + split + 1) : (split + 1);
        
        nodes[idx].left = leftChild;
        nodes[idx].right = rightChild;
        nodes[idx].isLeaf = 0;
        nodes[idx].primIdx = -1;
        
        // ← ADDED: Store parent pointers
        parents[leftChild] = idx;
        parents[rightChild] = idx;
    }
}

// Compute bounding boxes bottom-up using atomic flags
__global__ void computeBBoxesKernel(
    DevLBVHNode* nodes,
    const float3* primBoundsMin,
    const float3* primBoundsMax,
    int numLeaves,
    int* atomicFlags,
    const int* parents)  // ← ADDED parent array
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numLeaves) return;
    
    // Start from leaf
    int leafIdx = numLeaves + idx;
    
    // Set leaf bounds
    int primIdx = nodes[leafIdx].primIdx;
    nodes[leafIdx].bmin = primBoundsMin[primIdx];
    nodes[leafIdx].bmax = primBoundsMax[primIdx];
    
    // Traverse up to root
    int current = leafIdx;
    
    while (true) {
        // ← REPLACED: Use parent pointer instead of linear search
        int parent = parents[current];
        
        if (parent == -1) break; // Reached root
        
        // Atomic: check if we're the first child to arrive
        int oldVal = atomicAdd(&atomicFlags[parent], 1);
        
        if (oldVal == 0) {
            // First child - wait for sibling
            break;
        } else {
            // Second child - compute parent bounds
            int left = nodes[parent].left;
            int right = nodes[parent].right;
            
            float3 bmin = fminf3(nodes[left].bmin, nodes[right].bmin);
            float3 bmax = fmaxf3(nodes[left].bmax, nodes[right].bmax);
            
            nodes[parent].bmin = bmin;
            nodes[parent].bmax = bmax;
            
            current = parent;
        }
    }
}

// Ray-AABB intersection
static __device__ bool intersectAABB(const float3& bmin, const float3& bmax,
                               const float3& origin, const float3& dir,
                               float tMin, float tMax) {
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
        float t0 = (bmin_i - o) * invD;
        float t1 = (bmax_i - o) * invD;
        if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }

        tMin = fmaxf(tMin, t0);
        tMax = fminf(tMax, t1);
        if (tMax < tMin) return false;
    }
    return true;
}

// Ray-triangle intersection
static __device__ bool intersectTriangle(const float3& origin, const float3& dir,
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
        float w = 1.0f - u - v;
        normal = normalize(w * tri.n0 + u * tri.n1 + v * tri.n2);
        return true;
    }

    return false;
}

// Traversal kernel
__global__ void traceLBVHKernel(
    const DevLBVHNode* nodes,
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

    float u = float(x) / float(width - 1);
    float v = 1.0f - float(y) / float(height - 1);

    float3 rayDir = camLowerLeft + u * camHorizontal + v * camVertical - camOrigin;
    rayDir = normalize(rayDir);

    const float tMin = 0.001f;
    const float tMax = 1e30f;

    bool hit = false;
    float tClosest = tMax;
    float3 hitNormal = make_float3(0.0f, 0.0f, 0.0f);

    int nodeTests = 0;
    int triTests = 0;

    int stack[64];
    int sp = 0;
    stack[sp++] = rootIdx;

    while (sp > 0) {
        int nodeIdx = stack[--sp];
        const DevLBVHNode& node = nodes[nodeIdx];

        nodeTests++;

        if (!intersectAABB(node.bmin, node.bmax, camOrigin, rayDir, tMin, tClosest))
            continue;

        if (node.isLeaf) {
            const DevTriangle& tri = triangles[node.primIdx];
            triTests++;

            float3 normal;
            if (intersectTriangle(camOrigin, rayDir, tri, tMin, tClosest, normal)) {
                hit = true;
                hitNormal = normal;
            }
        } else {
            if (node.left >= 0) stack[sp++] = node.left;
            if (node.right >= 0) stack[sp++] = node.right;
        }
    }

    float3 color;
    if (hit) {
        color = 0.5f * (hitNormal + make_float3(1.0f, 1.0f, 1.0f));
    } else {
        color = make_float3(0.0f, 0.0f, 0.0f);
    }

    outColors[pixelIdx] = color;
    outNodeTests[pixelIdx] = nodeTests;
    outTriTests[pixelIdx] = triTests;
}

// Host function
bool buildAndRenderGpuLBVH(
    const std::vector<Triangle>& tris,
    int width,
    int height,
    const GpuCameraParams& cam,
    std::vector<Color>& pixels,
    std::vector<RayStats>& stats,
    double& buildMs,
    double& renderMs)
{
    cudaEvent_t buildStart, buildEnd, renderStart, renderEnd;
    cudaEventCreate(&buildStart);
    cudaEventCreate(&buildEnd);
    cudaEventCreate(&renderStart);
    cudaEventCreate(&renderEnd);

    int numTris = (int)tris.size();
    if (numTris == 0) return false;

    // ===== BUILD PHASE =====
    cudaEventRecord(buildStart);

    // Allocate device memory
    DevTriangle* d_triangles = nullptr;
    float3 *d_boundsMin = nullptr, *d_boundsMax = nullptr, *d_centroids = nullptr;
    unsigned long long* d_mortonCodes = nullptr;
    DevLBVHNode* d_nodes = nullptr;
    int* d_atomicFlags = nullptr;
    int* d_parents = nullptr;  // ← ADDED

    CUDA_CHECK(cudaMalloc(&d_triangles, numTris * sizeof(DevTriangle)));
    CUDA_CHECK(cudaMalloc(&d_boundsMin, numTris * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d_boundsMax, numTris * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d_centroids, numTris * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d_mortonCodes, numTris * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_nodes, (2 * numTris - 1) * sizeof(DevLBVHNode)));
    CUDA_CHECK(cudaMalloc(&d_atomicFlags, numTris * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_parents, (2 * numTris - 1) * sizeof(int)));  // ← ADDED
    CUDA_CHECK(cudaMemset(d_parents, -1, (2 * numTris - 1) * sizeof(int)));  // ← ADDED

    // Upload triangles
    std::vector<DevTriangle> h_tris(numTris);
    for (int i = 0; i < numTris; ++i) {
        h_tris[i].v0 = make_float3(tris[i].v0.x, tris[i].v0.y, tris[i].v0.z);
        h_tris[i].v1 = make_float3(tris[i].v1.x, tris[i].v1.y, tris[i].v1.z);
        h_tris[i].v2 = make_float3(tris[i].v2.x, tris[i].v2.y, tris[i].v2.z);
        h_tris[i].n0 = make_float3(tris[i].n0.x, tris[i].n0.y, tris[i].n0.z);
        h_tris[i].n1 = make_float3(tris[i].n1.x, tris[i].n1.y, tris[i].n1.z);
        h_tris[i].n2 = make_float3(tris[i].n2.x, tris[i].n2.y, tris[i].n2.z);
    }
    CUDA_CHECK(cudaMemcpy(d_triangles, h_tris.data(), numTris * sizeof(DevTriangle), cudaMemcpyHostToDevice));

    // Compute bounds and centroids
    int blockSize = 256;
    int numBlocks = (numTris + blockSize - 1) / blockSize;
    computeBoundsAndCentroidsKernel<<<numBlocks, blockSize>>>(d_triangles, numTris, d_boundsMin, d_boundsMax, d_centroids);
    CUDA_CHECK(cudaGetLastError());

    // Reduce to find scene bounds
    float3 *d_sceneMin = nullptr, *d_sceneMax = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sceneMin, numBlocks * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d_sceneMax, numBlocks * sizeof(float3)));

    reduceSceneBoundsKernel<<<numBlocks, blockSize>>>(d_boundsMin, d_boundsMax, numTris, d_sceneMin, d_sceneMax);
    CUDA_CHECK(cudaGetLastError());

    // Final reduction on CPU (simple for now)
    std::vector<float3> h_sceneMin(numBlocks), h_sceneMax(numBlocks);
    CUDA_CHECK(cudaMemcpy(h_sceneMin.data(), d_sceneMin, numBlocks * sizeof(float3), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sceneMax.data(), d_sceneMax, numBlocks * sizeof(float3), cudaMemcpyDeviceToHost));

    float3 sceneMin = h_sceneMin[0], sceneMax = h_sceneMax[0];
    for (int i = 1; i < numBlocks; ++i) {
        sceneMin.x = fminf(sceneMin.x, h_sceneMin[i].x);
        sceneMin.y = fminf(sceneMin.y, h_sceneMin[i].y);
        sceneMin.z = fminf(sceneMin.z, h_sceneMin[i].z);
        sceneMax.x = fmaxf(sceneMax.x, h_sceneMax[i].x);
        sceneMax.y = fmaxf(sceneMax.y, h_sceneMax[i].y);
        sceneMax.z = fmaxf(sceneMax.z, h_sceneMax[i].z);
    }

    // Generate Morton codes
    generateMortonCodesKernel<<<numBlocks, blockSize>>>(d_centroids, numTris, sceneMin, sceneMax, d_mortonCodes);
    CUDA_CHECK(cudaGetLastError());

    // Sort using Thrust
    thrust::device_ptr<unsigned long long> thrust_keys(d_mortonCodes);
    thrust::sort(thrust_keys, thrust_keys + numTris);

    // Build topology
    int numNodes = 2 * numTris - 1;
    buildTopologyKernel<<<(numNodes + blockSize - 1) / blockSize, blockSize>>>(
        d_mortonCodes, numTris, d_nodes, d_parents);  // ← ADDED d_parents
    CUDA_CHECK(cudaGetLastError());

    // Compute bounding boxes
    CUDA_CHECK(cudaMemset(d_atomicFlags, 0, numTris * sizeof(int)));
    computeBBoxesKernel<<<(numTris + blockSize - 1) / blockSize, blockSize>>>(
        d_nodes, d_boundsMin, d_boundsMax, numTris, d_atomicFlags, d_parents);  // ← ADDED d_parents
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEventRecord(buildEnd);
    cudaEventSynchronize(buildEnd);
    float buildTime = 0;
    cudaEventElapsedTime(&buildTime, buildStart, buildEnd);
    buildMs = buildTime;

    // ===== RENDER PHASE =====
    cudaEventRecord(renderStart);

    // Setup camera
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

    float3 camOrigin = make_float3(origin.x, origin.y, origin.z);
    float3 camLowerLeft = make_float3(lowerLeftCorner.x, lowerLeftCorner.y, lowerLeftCorner.z);
    float3 camHorizontal = make_float3(horizontal.x, horizontal.y, horizontal.z);
    float3 camVertical = make_float3(vertical.x, vertical.y, vertical.z);

    // Allocate output
    float3* d_colors = nullptr;
    int *d_nodeTests = nullptr, *d_triTests = nullptr;
    int numPixels = width * height;
    CUDA_CHECK(cudaMalloc(&d_colors, numPixels * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d_nodeTests, numPixels * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_triTests, numPixels * sizeof(int)));

    // Launch render kernel
    dim3 renderBlockSize(16, 16);
    dim3 renderGridSize((width + 15) / 16, (height + 15) / 16);
    traceLBVHKernel<<<renderGridSize, renderBlockSize>>>(
        d_nodes, d_triangles, 0, width, height,
        camOrigin, camLowerLeft, camHorizontal, camVertical,
        d_colors, d_nodeTests, d_triTests
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEventRecord(renderEnd);
    cudaEventSynchronize(renderEnd);
    float renderTime = 0;
    cudaEventElapsedTime(&renderTime, renderStart, renderEnd);
    renderMs = renderTime;

    // Copy results
    std::vector<float3> h_colors(numPixels);
    std::vector<int> h_nodeTests(numPixels), h_triTests(numPixels);
    CUDA_CHECK(cudaMemcpy(h_colors.data(), d_colors, numPixels * sizeof(float3), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_nodeTests.data(), d_nodeTests, numPixels * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_triTests.data(), d_triTests, numPixels * sizeof(int), cudaMemcpyDeviceToHost));

    pixels.resize(numPixels);
    stats.resize(numPixels);
    for (int i = 0; i < numPixels; ++i) {
        pixels[i] = Color(h_colors[i].x, h_colors[i].y, h_colors[i].z);
        stats[i].nodeTests = h_nodeTests[i];
        stats[i].triTests = h_triTests[i];
    }

    // Cleanup
    cudaFree(d_triangles);
    cudaFree(d_boundsMin);
    cudaFree(d_boundsMax);
    cudaFree(d_centroids);
    cudaFree(d_mortonCodes);
    cudaFree(d_nodes);
    cudaFree(d_atomicFlags);
    cudaFree(d_parents);
    cudaFree(d_sceneMin);
    cudaFree(d_sceneMax);
    cudaFree(d_colors);
    cudaFree(d_nodeTests);
    cudaFree(d_triTests);

    cudaEventDestroy(buildStart);
    cudaEventDestroy(buildEnd);
    cudaEventDestroy(renderStart);
    cudaEventDestroy(renderEnd);

    return true;
}