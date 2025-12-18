#include "bvh.h"
#include <algorithm>
#include <limits>

static constexpr int SAH_BINS = 16;
static constexpr float TRAVERSAL_COST = 1.0f;
static constexpr float INTERSECT_COST = 1.0f;

BVHAccel::BVHAccel(int leafSize)
    : m_leafSize(leafSize), m_root(-1)
{
}

AABB BVHAccel::triangleBounds(int primIndex) const {
    const Triangle& t = m_tris[m_primIndices[primIndex]];
    AABB b;
    b.expand(t.v0);
    b.expand(t.v1);
    b.expand(t.v2);
    return b;
}

Vec3 BVHAccel::triangleCentroid(int primIndex) const {
    const Triangle& t = m_tris[m_primIndices[primIndex]];
    return (t.v0 + t.v1 + t.v2) / 3.0f;
}

AABB BVHAccel::computeBounds(int start, int end) const {
    AABB box;
    for (int i = start; i < end; ++i) {
        box.expand(triangleBounds(i));
    }
    return box;
}

int BVHAccel::buildRecursive(int start, int end) {
    BVHNode node;
    node.bbox = computeBounds(start, end);
    int count = end - start;

    // Leaf
    if (count <= m_leafSize) {
        node.left = -1;
        node.right = -1;
        node.start = start;
        node.count = count;
        int index = static_cast<int>(m_nodes.size());
        m_nodes.push_back(node);
        return index;
    }

    // Internal node: SAH split
    int axis = node.bbox.longestAxis();

    // Compute centroid bounds
    AABB centroidBounds;
    for (int i = start; i < end; ++i) {
        centroidBounds.expand(triangleCentroid(i));
    }

    float cmin = (axis == 0 ? centroidBounds.min.x :
        axis == 1 ? centroidBounds.min.y :
        centroidBounds.min.z);
    float cmax = (axis == 0 ? centroidBounds.max.x :
        axis == 1 ? centroidBounds.max.y :
        centroidBounds.max.z);

    // Fallback if degenerate
    if (cmax - cmin < 1e-5f) {
        int mid = (start + end) / 2;
        int nodeIndex = (int)m_nodes.size();
        m_nodes.push_back(node);

        int left = buildRecursive(start, mid);
        int right = buildRecursive(mid, end);

        m_nodes[nodeIndex].left = left;
        m_nodes[nodeIndex].right = right;
        m_nodes[nodeIndex].start = -1;
        m_nodes[nodeIndex].count = 0;
        return nodeIndex;
    }

    struct Bin {
        AABB bounds;
        int count = 0;
    };

    Bin bins[SAH_BINS];

    for (int i = start; i < end; ++i) {
        float c = (axis == 0 ? triangleCentroid(i).x :
            axis == 1 ? triangleCentroid(i).y :
            triangleCentroid(i).z);

        int b = (int)(SAH_BINS * ((c - cmin) / (cmax - cmin)));
        b = std::min(SAH_BINS - 1, std::max(0, b));

        bins[b].count++;
        bins[b].bounds.expand(triangleBounds(i));
    }


    float bestCost = std::numeric_limits<float>::infinity();
    int bestSplit = -1;

    AABB leftBounds[SAH_BINS];
    AABB rightBounds[SAH_BINS];
    int leftCount[SAH_BINS] = {};
    int rightCount[SAH_BINS] = {};

    // Prefix sums
    for (int i = 0; i < SAH_BINS; ++i) {
        if (i == 0) {
            leftBounds[i] = bins[i].bounds;
            leftCount[i] = bins[i].count;
        }
        else {
            leftBounds[i] = leftBounds[i - 1];
            leftBounds[i].expand(bins[i].bounds);
            leftCount[i] = leftCount[i - 1] + bins[i].count;
        }
    }

    // Suffix sums
    for (int i = SAH_BINS - 1; i >= 0; --i) {
        if (i == SAH_BINS - 1) {
            rightBounds[i] = bins[i].bounds;
            rightCount[i] = bins[i].count;
        }
        else {
            rightBounds[i] = rightBounds[i + 1];
            rightBounds[i].expand(bins[i].bounds);
            rightCount[i] = rightCount[i + 1] + bins[i].count;
        }
    }

    // Compute cost
    float parentArea = node.bbox.surfaceArea();

    for (int i = 0; i < SAH_BINS - 1; ++i) {
        if (leftCount[i] == 0 || rightCount[i + 1] == 0)
            continue;

        float cost =
            TRAVERSAL_COST +
            (leftBounds[i].surfaceArea() / parentArea) *
            leftCount[i] * INTERSECT_COST +
            (rightBounds[i + 1].surfaceArea() / parentArea) *
            rightCount[i + 1] * INTERSECT_COST;

        if (cost < bestCost) {
            bestCost = cost;
            bestSplit = i;
        }
    }


    auto midIt = std::partition(
        m_primIndices.begin() + start,
        m_primIndices.begin() + end,
        [&](int primIdx) {
            Vec3 c = (m_tris[primIdx].v0 +
                m_tris[primIdx].v1 +
                m_tris[primIdx].v2) / 3.0f;
            float v = (axis == 0 ? c.x : axis == 1 ? c.y : c.z);
            int b = (int)(SAH_BINS * ((v - cmin) / (cmax - cmin)));
            b = std::min(SAH_BINS - 1, std::max(0, b));
            return b <= bestSplit;
        }
    );

    int mid = (int)(midIt - m_primIndices.begin());

    int nodeIndex = (int)m_nodes.size();
    m_nodes.push_back(node);

    int left = buildRecursive(start, mid);
    int right = buildRecursive(mid, end);

    m_nodes[nodeIndex].left = left;
    m_nodes[nodeIndex].right = right;
    m_nodes[nodeIndex].start = -1;
    m_nodes[nodeIndex].count = 0;

    return nodeIndex;
}

void BVHAccel::build(const std::vector<Triangle>& triangles) {
    m_tris = triangles;
    m_primIndices.resize(static_cast<int>(m_tris.size()));
    for (int i = 0; i < static_cast<int>(m_tris.size()); ++i) {
        m_primIndices[i] = i;
    }
    m_nodes.clear();

    if (!m_tris.empty()) {
        m_root = buildRecursive(0, static_cast<int>(m_tris.size()));
    }
    else {
        m_root = -1;
    }
}

bool BVHAccel::intersect(const Ray& ray, Hit& hit) const {
    if (m_root == -1)
        return false;

    bool found = false;
    float tClosest = hit.t; // initially large (set by caller)

    // simple fixed-size stack
    int stack[64];
    int sp = 0;
    stack[sp++] = m_root;

    while (sp > 0) {
        int nodeIndex = stack[--sp];
        const BVHNode& node = m_nodes[nodeIndex];

        if (ray.stats) ray.stats->nodeTests++;

        if (!intersectAABB(node.bbox, ray, tClosest))
            continue;

        if (node.isLeaf()) {
            for (int i = 0; i < node.count; ++i) {
                int primIndex = m_primIndices[node.start + i];
                const Triangle& tri = m_tris[primIndex];

                if (ray.stats) ray.stats->triTests++;

                Hit tmp;
                tmp.t = tClosest;
                if (intersectTriangle(ray, tri, tClosest, tmp, primIndex)) {
                    found = true;
                    hit = tmp;
                }
            }
        }
        else {
            // push children
            stack[sp++] = node.left;
            stack[sp++] = node.right;
        }
    }

    return found;
}
