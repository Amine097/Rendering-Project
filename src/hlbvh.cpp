#include "hlbvh.h"
#include "stats.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>

static inline Vec3 vmin3(const Vec3& a, const Vec3& b) {
    return Vec3(std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z));
}
static inline Vec3 vmax3(const Vec3& a, const Vec3& b) {
    return Vec3(std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z));
}
static inline Vec3 centerOf(const AABB& b) {
    return (b.min + b.max) * 0.5f;
}
static inline AABB unionAABB(const AABB& a, const AABB& b) {
    AABB out;
    out.min = vmin3(a.min, b.min);
    out.max = vmax3(a.max, b.max);
    return out;
}
static inline void expandAABB(AABB& b, const Vec3& p) {
    b.min = vmin3(b.min, p);
    b.max = vmax3(b.max, p);
}
static inline void expandAABB(AABB& b, const AABB& o) {
    b.min = vmin3(b.min, o.min);
    b.max = vmax3(b.max, o.max);
}

// --- Morton helpers (30-bit: 10 bits per axis) ---
static inline uint32_t expandBits(uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}
static inline uint32_t morton3D(float x, float y, float z) {
    x = std::min(std::max(x, 0.0f), 1.0f);
    y = std::min(std::max(y, 0.0f), 1.0f);
    z = std::min(std::max(z, 0.0f), 1.0f);
    uint32_t xx = (uint32_t)(x * 1023.0f);
    uint32_t yy = (uint32_t)(y * 1023.0f);
    uint32_t zz = (uint32_t)(z * 1023.0f);
    return (expandBits(xx) << 2) | (expandBits(yy) << 1) | (expandBits(zz));
}

float HLBVHAccel::surfaceArea(const AABB& b) {
    Vec3 e = b.max - b.min;
    float ex = std::max(0.0f, e.x);
    float ey = std::max(0.0f, e.y);
    float ez = std::max(0.0f, e.z);
    return 2.0f * (ex * ey + ey * ez + ez * ex);
}

void HLBVHAccel::build(const std::vector<Triangle>& tris) {
    m_tris = tris;
    m_nodes.clear();
    m_primIndices.clear();
    m_root = -1;

    const int N = (int)m_tris.size();
    if (N == 0) return;

    // per-triangle bounds + centroid
    std::vector<AABB> primBounds(N);
    std::vector<Vec3> primCentroids(N);
    AABB centroidBounds;
    for (int i = 0; i < N; ++i) {
        const Triangle& t = m_tris[i];
        AABB b;
        b.min = vmin3(t.v0, vmin3(t.v1, t.v2));
        b.max = vmax3(t.v0, vmax3(t.v1, t.v2));
        primBounds[i] = b;

        Vec3 c = (t.v0 + t.v1 + t.v2) * (1.0f / 3.0f);
        primCentroids[i] = c;
        expandAABB(centroidBounds, c);
    }

    Vec3 cmin = centroidBounds.min;
    Vec3 cmax = centroidBounds.max;
    Vec3 diag = cmax - cmin;
    // avoid div-by-zero
    diag.x = (diag.x == 0.0f) ? 1.0f : diag.x;
    diag.y = (diag.y == 0.0f) ? 1.0f : diag.y;
    diag.z = (diag.z == 0.0f) ? 1.0f : diag.z;

    struct MortonPrim { uint32_t code; int prim; };
    std::vector<MortonPrim> morton(N);
    for (int i = 0; i < N; ++i) {
        Vec3 c = primCentroids[i];
        float nx = (c.x - cmin.x) / diag.x;
        float ny = (c.y - cmin.y) / diag.y;
        float nz = (c.z - cmin.z) / diag.z;
        morton[i] = { morton3D(nx, ny, nz), i };
    }
    std::sort(morton.begin(), morton.end(),
        [](const MortonPrim& a, const MortonPrim& b) { return a.code < b.code; });

    // Treelets = contiguous chunks in Morton order
    const int T = std::max(1, m_treeletSize);
    int numTreelets = (N + T - 1) / T;

    std::vector<int> treeletRootNodeIdx;
    std::vector<AABB> treeletBounds;
    std::vector<Vec3> treeletCentroids;
    treeletRootNodeIdx.reserve(numTreelets);
    treeletBounds.reserve(numTreelets);
    treeletCentroids.reserve(numTreelets);

    // We build each treelet as a small SAH BVH over its primitives
    for (int t = 0; t < numTreelets; ++t) {
        int s = t * T;
        int e = std::min(N, (t + 1) * T);

        std::vector<int> primOrder(e - s);
        for (int i = s; i < e; ++i) primOrder[i - s] = morton[i].prim;

        int root = buildSAH(primBounds, primCentroids, primOrder, 0, (int)primOrder.size());
        treeletRootNodeIdx.push_back(root);

        // bounds of that root
        AABB rb = m_nodes[root].bbox;
        treeletBounds.push_back(rb);
        treeletCentroids.push_back(centerOf(rb));
    }

    // Top-level SAH BVH over treelet roots
    std::vector<int> rootOrder(numTreelets);
    std::iota(rootOrder.begin(), rootOrder.end(), 0);

    m_root = buildTopLevel(treeletBounds, treeletCentroids, rootOrder, treeletRootNodeIdx, 0, numTreelets);
}

int HLBVHAccel::buildSAH(const std::vector<AABB>& primBounds,
    const std::vector<Vec3>& primCentroids,
    std::vector<int>& primOrder,
    int start, int end)
{
    int count = end - start;

    // compute node bounds
    AABB nodeB;
    for (int i = start; i < end; ++i) expandAABB(nodeB, primBounds[primOrder[i]]);

    int nodeIdx = (int)m_nodes.size();
    m_nodes.push_back(Node{});
    m_nodes[nodeIdx].bbox = nodeB;

    if (count <= std::max(1, m_leafSize)) {
        m_nodes[nodeIdx].start = (int)m_primIndices.size();
        m_nodes[nodeIdx].count = count;
        for (int i = start; i < end; ++i) m_primIndices.push_back(primOrder[i]);
        return nodeIdx;
    }

    // centroid bounds
    AABB cb;
    for (int i = start; i < end; ++i) expandAABB(cb, primCentroids[primOrder[i]]);
    Vec3 extent = cb.max - cb.min;

    int axis = 0;
    if (extent.y > extent.x) axis = 1;
    if ((axis == 0 && extent.z > extent.x) || (axis == 1 && extent.z > extent.y)) axis = 2;

    // binning SAH
    const int BINS = 12;
    struct Bin { AABB b; int n = 0; };
    Bin bins[BINS];

    auto coord = [&](const Vec3& v)->float {
        return (axis == 0) ? v.x : (axis == 1) ? v.y : v.z;
        };

    float cmin = coord(cb.min);
    float cmax = coord(cb.max);
    float inv = (cmax > cmin) ? (float)BINS / (cmax - cmin) : 0.0f;

    for (int i = start; i < end; ++i) {
        int p = primOrder[i];
        float c = coord(primCentroids[p]);
        int b = (inv > 0.0f) ? int((c - cmin) * inv) : 0;
        b = std::min(std::max(b, 0), BINS - 1);
        bins[b].n++;
        expandAABB(bins[b].b, primBounds[p]);
    }

    // prefix/suffix costs
    AABB leftB[BINS];
    int leftN[BINS] = {};
    AABB rightB[BINS];
    int rightN[BINS] = {};

    AABB accB;
    int accN = 0;
    for (int i = 0; i < BINS; ++i) {
        accN += bins[i].n;
        if (bins[i].n) expandAABB(accB, bins[i].b);
        leftB[i] = accB;
        leftN[i] = accN;
    }

    accB = AABB();
    accN = 0;
    for (int i = BINS - 1; i >= 0; --i) {
        accN += bins[i].n;
        if (bins[i].n) expandAABB(accB, bins[i].b);
        rightB[i] = accB;
        rightN[i] = accN;
    }

    float parentSA = surfaceArea(nodeB);
    float bestCost = std::numeric_limits<float>::infinity();
    int bestSplit = -1;

    for (int i = 0; i < BINS - 1; ++i) {
        int nl = leftN[i];
        int nr = rightN[i + 1];
        if (nl == 0 || nr == 0) continue;

        float cost = 1.0f +
            (surfaceArea(leftB[i]) / parentSA) * nl +
            (surfaceArea(rightB[i + 1]) / parentSA) * nr;

        if (cost < bestCost) {
            bestCost = cost;
            bestSplit = i;
        }
    }

    // If binning fails, fallback to median split
    auto midIt = primOrder.begin() + (start + count / 2);
    if (bestSplit < 0 || inv == 0.0f) {
        std::nth_element(primOrder.begin() + start, midIt, primOrder.begin() + end,
            [&](int a, int b) { return coord(primCentroids[a]) < coord(primCentroids[b]); });
    }
    else {
        auto partIt = std::partition(primOrder.begin() + start, primOrder.begin() + end,
            [&](int p) {
                float c = coord(primCentroids[p]);
                int b = int((c - cmin) * inv);
                b = std::min(std::max(b, 0), BINS - 1);
                return b <= bestSplit;
            });
        if (partIt == primOrder.begin() + start || partIt == primOrder.begin() + end) {
            std::nth_element(primOrder.begin() + start, midIt, primOrder.begin() + end,
                [&](int a, int b) { return coord(primCentroids[a]) < coord(primCentroids[b]); });
        }
        else {
            midIt = partIt;
        }
    }

    int mid = (int)(midIt - primOrder.begin());
    int L = buildSAH(primBounds, primCentroids, primOrder, start, mid);
    int R = buildSAH(primBounds, primCentroids, primOrder, mid, end);

    m_nodes[nodeIdx].left = L;
    m_nodes[nodeIdx].right = R;
    return nodeIdx;
}

int HLBVHAccel::buildTopLevel(const std::vector<AABB>& rootBounds,
    const std::vector<Vec3>& rootCentroids,
    std::vector<int>& rootOrder,
    const std::vector<int>& rootNodeIdx,
    int start, int end)
{
    int count = end - start;
    if (count == 1) {
        return rootNodeIdx[rootOrder[start]];
    }

    // bounds over roots
    AABB nodeB;
    AABB cb;
    for (int i = start; i < end; ++i) {
        int r = rootOrder[i];
        expandAABB(nodeB, rootBounds[r]);
        expandAABB(cb, rootCentroids[r]);
    }

    Vec3 extent = cb.max - cb.min;
    int axis = 0;
    if (extent.y > extent.x) axis = 1;
    if ((axis == 0 && extent.z > extent.x) || (axis == 1 && extent.z > extent.y)) axis = 2;

    auto coord = [&](const Vec3& v)->float {
        return (axis == 0) ? v.x : (axis == 1) ? v.y : v.z;
        };

    int mid = start + count / 2;
    std::nth_element(rootOrder.begin() + start, rootOrder.begin() + mid, rootOrder.begin() + end,
        [&](int a, int b) { return coord(rootCentroids[a]) < coord(rootCentroids[b]); });

    int L = buildTopLevel(rootBounds, rootCentroids, rootOrder, rootNodeIdx, start, mid);
    int R = buildTopLevel(rootBounds, rootCentroids, rootOrder, rootNodeIdx, mid, end);

    int nodeIdx = (int)m_nodes.size();
    m_nodes.push_back(Node{});
    m_nodes[nodeIdx].left = L;
    m_nodes[nodeIdx].right = R;
    m_nodes[nodeIdx].bbox = unionAABB(m_nodes[L].bbox, m_nodes[R].bbox);
    return nodeIdx;
}

bool HLBVHAccel::intersect(const Ray& ray, Hit& hit) const {
    if (m_root < 0) return false;

    bool found = false;
    float tClosest = hit.t;

    int stack[64];
    int sp = 0;
    stack[sp++] = m_root;

    while (sp) {
        int ni = stack[--sp];
        const Node& n = m_nodes[ni];

        if (ray.stats) ray.stats->nodeTests++;
        if (!intersectAABB(n.bbox, ray, tClosest)) continue;

        if (n.isLeaf()) {
            for (int i = 0; i < n.count; ++i) {
                int primIndex = m_primIndices[n.start + i];
                if (ray.stats) ray.stats->triTests++;

                Hit tmp;
                tmp.t = tClosest;
                if (intersectTriangle(ray, m_tris[primIndex], tClosest, tmp, primIndex)) {
                    found = true;
                    hit = tmp;
                }
            }
        }
        else {
            // push both children
            stack[sp++] = n.left;
            stack[sp++] = n.right;
        }
    }

    return found;
}