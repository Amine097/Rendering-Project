#pragma once
#include <vector>
#include "accel.h"
#include "aabb.h"
#include "triangle.h"
#include "stats.h"


struct BVHNode {
    AABB bbox;
    int left;   // child indices, or -1 for leaf
    int right;
    int start;  // start index in primIndices for leaf
    int count;  // number of primitives in leaf

    bool isLeaf() const { return count > 0; }
};

class BVHAccel : public Accel {
public:
    BVHAccel(int leafSize = 4);

    void build(const std::vector<Triangle>& triangles) override;
    bool intersect(const Ray& ray, Hit& hit) const override;

    // helpers for stats / debugging
    size_t nodeCount() const { return m_nodes.size(); }
    size_t primCount() const { return m_tris.size(); }

    // Expose built BVH for GPU upload / debugging
    const std::vector<BVHNode>& nodes() const { return m_nodes; }
    const std::vector<int>& primIndices() const { return m_primIndices; }
    int rootIndex() const { return m_root; }


private:
    int m_leafSize;
    std::vector<Triangle> m_tris;
    std::vector<int> m_primIndices;
    std::vector<BVHNode> m_nodes;
    int m_root;

    int buildRecursive(int start, int end);
    AABB computeBounds(int start, int end) const;
    AABB triangleBounds(int primIndex) const;
    Vec3  triangleCentroid(int primIndex) const;
};
