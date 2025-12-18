#pragma once
#include <vector>
#include <cstdint>
#include "accel.h"
#include "aabb.h"
#include "triangle.h"
#include "stats.h"

// A simple LBVH: sort primitives by Morton code of centroid,
// then build a binary tree by pairing neighbors bottom-up.
// (Fast build, slightly worse traversal than a good SAH BVH.)

struct LBVHNode {
    AABB bbox;
    int left = -1;
    int right = -1;

    // leaf data:
    int start = -1; // start in primOrder
    int count = 0;  // >0 => leaf

    bool isLeaf() const { return count > 0; }
};

class LBVHAccel : public Accel {
public:
    explicit LBVHAccel(int leafSize = 1) : m_leafSize(leafSize) {}
public:
    const std::vector<int>& primOrder() const { return m_primOrder; }

    void build(const std::vector<Triangle>& triangles) override;
    bool intersect(const Ray& ray, Hit& hit) const override;

private:
    int m_leafSize = 1;

    std::vector<Triangle> m_tris;
    std::vector<int>      m_primOrder; // indices into m_tris
    std::vector<LBVHNode> m_nodes;
    int m_root = -1;

    AABB triBoundsFromOrderSlot(int orderSlot) const;
};