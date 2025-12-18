#include "lbvh.h"
#include <algorithm>
#include <cstdint>
#include <vector>
#include <limits>
#include <cmath>


// ======================= Morton (30-bit) =======================
static inline uint32_t expandBits(uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

static inline uint32_t morton3D(float x, float y, float z) {
    x = std::min(std::max(x, 0.0f), 0.999999f);
    y = std::min(std::max(y, 0.0f), 0.999999f);
    z = std::min(std::max(z, 0.0f), 0.999999f);

    const float scale = 1024.0f; // 10 bits
    uint32_t xi = (uint32_t)(x * scale);
    uint32_t yi = (uint32_t)(y * scale);
    uint32_t zi = (uint32_t)(z * scale);

    uint32_t xx = expandBits(xi);
    uint32_t yy = expandBits(yi);
    uint32_t zz = expandBits(zi);

    return (xx << 0) | (yy << 1) | (zz << 2);
}

static inline int clz32(uint32_t x) {
#if defined(_MSC_VER)
    unsigned long idx;
    if (_BitScanReverse(&idx, x)) return 31 - (int)idx;
    return 32;
#else
    return x ? __builtin_clz(x) : 32;
#endif
}

// “Extended key”: morton in high bits + index in low bits to break ties.
// This is a standard trick discussed in LBVH implementations. :contentReference[oaicite:3]{index=3}
static inline uint64_t makeKey(uint32_t morton, uint32_t idx) {
    return (uint64_t(morton) << 32) | uint64_t(idx);
}

// LCP length between keys[i] and keys[j] in sorted order.
static inline int lcp(const std::vector<uint64_t>& keys, int i, int j) {
    if (j < 0 || j >= (int)keys.size()) return -1;
    uint64_t a = keys[i], b = keys[j];
    if (a == b) return 64; // identical extended keys (shouldn’t happen with idx tie-break, but safe)
    uint64_t x = a ^ b;
    // count leading zeros in 64-bit
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx;
    if (_BitScanReverse64(&idx, x)) return 63 - (int)idx;
    return 64;
#else
    return x ? __builtin_clzll(x) : 64;
#endif
}

// ======================= LBVH helpers =======================
AABB LBVHAccel::triBoundsFromOrderSlot(int orderSlot) const {
    AABB b;
    const Triangle& t = m_tris[m_primOrder[orderSlot]];
    b.expand(t.v0); b.expand(t.v1); b.expand(t.v2);
    return b;
}

void LBVHAccel::build(const std::vector<Triangle>& triangles) {
    m_tris = triangles;
    m_nodes.clear();
    m_primOrder.clear();
    m_root = -1;

    const int n = (int)m_tris.size();
    if (n == 0) return;

    // ---- centroids bounds
    AABB cb;
    std::vector<Vec3> centroids(n);
    for (int i = 0; i < n; ++i) {
        Vec3 c = (m_tris[i].v0 + m_tris[i].v1 + m_tris[i].v2) / 3.0f;
        centroids[i] = c;
        cb.expand(c);
    }
    Vec3 diag = cb.max - cb.min;
    const float eps = 1e-6f;
    if (std::fabs(diag.x) < eps) diag.x = eps;
    if (std::fabs(diag.y) < eps) diag.y = eps;
    if (std::fabs(diag.z) < eps) diag.z = eps;

    struct Entry { uint64_t key; int prim; uint32_t morton; };
    std::vector<Entry> entries;
    entries.reserve(n);

    for (int i = 0; i < n; ++i) {
        const Vec3 c = centroids[i];
        float ux = (c.x - cb.min.x) / diag.x;
        float uy = (c.y - cb.min.y) / diag.y;
        float uz = (c.z - cb.min.z) / diag.z;
        uint32_t m = morton3D(ux, uy, uz);
        // idx tie-break will be applied *after sorting*, so use prim index for stable uniqueness
        entries.push_back({ makeKey(m, (uint32_t)i), i, m });
    }

    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.morton != b.morton) return a.morton < b.morton;
        return a.prim < b.prim;
        });

    // Build sorted arrays
    std::vector<uint64_t> keys(n);
    m_primOrder.resize(n);
    for (int i = 0; i < n; ++i) {
        // extend by sorted position index (NOT original prim index) to guarantee uniqueness in-order
        keys[i] = makeKey(entries[i].morton, (uint32_t)i);
        m_primOrder[i] = entries[i].prim;
    }

    // Nodes: internal [0..n-2], leaves [n-1..2n-2]
    m_nodes.resize(2 * n - 1);

    // Parent pointers to find root + compute bbox postorder robustly
    std::vector<int> parent(2 * n - 1, -1);

    // Fill leaves
    for (int i = 0; i < n; ++i) {
        int leafIdx = (n - 1) + i;
        LBVHNode& leaf = m_nodes[leafIdx];
        leaf.left = -1;
        leaf.right = -1;
        leaf.start = i;
        leaf.count = 1;
        leaf.bbox = triBoundsFromOrderSlot(i);
    }

    auto determineRange = [&](int i) -> std::pair<int, int> {
        int d = (lcp(keys, i, i + 1) - lcp(keys, i, i - 1)) >= 0 ? 1 : -1;
        int lcpMin = lcp(keys, i, i - d);

        int lmax = 2;
        while (lcp(keys, i, i + lmax * d) > lcpMin) lmax *= 2;

        int l = 0;
        for (int t = lmax / 2; t >= 1; t /= 2) {
            if (lcp(keys, i, i + (l + t) * d) > lcpMin) l += t;
        }

        int j = i + l * d;
        int first = std::min(i, j);
        int last = std::max(i, j);
        return { first, last };
        };

    auto findSplit = [&](int first, int last) -> int {
        int common = lcp(keys, first, last);
        int split = first;
        int step = last - first;

        do {
            step = (step + 1) >> 1;
            int newSplit = split + step;
            if (newSplit < last) {
                int splitPrefix = lcp(keys, first, newSplit);
                if (splitPrefix > common) split = newSplit;
            }
        } while (step > 1);

        return split;
        };

    // Build internal topology
    for (int i = 0; i < n - 1; ++i) {
        auto [first, last] = determineRange(i);
        int split = findSplit(first, last);

        int leftChild = (split == first) ? (n - 1 + split) : split;
        int rightChild = (split + 1 == last) ? (n - 1 + split + 1) : (split + 1);

        LBVHNode& node = m_nodes[i];
        node.left = leftChild;
        node.right = rightChild;
        node.start = -1;
        node.count = 0;

        parent[leftChild] = i;
        parent[rightChild] = i;
    }

    // Find the real root: the internal node with parent == -1
    int root = -1;
    for (int i = 0; i < n - 1; ++i) {
        if (parent[i] == -1) { root = i; break; }
    }
    if (root < 0) root = 0;
    m_root = root;

    // Postorder traversal to compute bboxes bottom-up (robust for any root)
    std::vector<int> order;
    order.reserve(2 * n - 1);
    std::vector<int> stack;
    stack.reserve(2 * n - 1);
    stack.push_back(m_root);

    while (!stack.empty()) {
        int ni = stack.back(); stack.pop_back();
        order.push_back(ni);
        const LBVHNode& node = m_nodes[ni];
        if (!node.isLeaf()) {
            stack.push_back(node.left);
            stack.push_back(node.right);
        }
    }

    for (int k = (int)order.size() - 1; k >= 0; --k) {
        int ni = order[k];
        LBVHNode& node = m_nodes[ni];
        if (node.isLeaf()) continue;
        const LBVHNode& L = m_nodes[node.left];
        const LBVHNode& R = m_nodes[node.right];
        node.bbox = L.bbox;
        node.bbox.expand(R.bbox.min);
        node.bbox.expand(R.bbox.max);
    }
}

bool LBVHAccel::intersect(const Ray& ray, Hit& hit) const {
    if (m_root < 0) return false;

    bool found = false;
    float tClosest = hit.t;

    int stack[256];
    int sp = 0;
    stack[sp++] = m_root;

    while (sp > 0) {
        int ni = stack[--sp];
        const LBVHNode& node = m_nodes[ni];

        if (ray.stats) ray.stats->nodeTests++;

        if (!intersectAABB(node.bbox, ray, tClosest)) continue;

        if (node.isLeaf()) {
            int orderSlot = node.start;
            int primIndex = m_primOrder[orderSlot];
            const Triangle& tri = m_tris[primIndex];

            if (ray.stats) ray.stats->triTests++;

            Hit tmp;
            tmp.t = tClosest;
            if (intersectTriangle(ray, tri, tClosest, tmp, primIndex)) {
                found = true;
                hit = tmp;
            }
        }
        else {
            // Simple push order (fast). BVH-quality comes from topology.
            // If you later want ordering: do a *cheap* major-axis tNear estimate (not two full AABB tests).
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }
    }

    return found;
}