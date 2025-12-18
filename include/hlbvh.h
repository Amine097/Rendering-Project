#pragma once
#include <vector>
#include "accel.h"
#include "aabb.h"
#include "triangle.h"

class HLBVHAccel : public Accel {
public:
    HLBVHAccel(int leafSize = 4, int treeletSize = 64)
        : m_leafSize(leafSize), m_treeletSize(treeletSize) {
    }

    void build(const std::vector<Triangle>& tris) override;
    bool intersect(const Ray& ray, Hit& hit) const override;

private:
    struct Node {
        AABB bbox;
        int left = -1;
        int right = -1;
        int start = 0;   // index into m_primIndices
        int count = 0;   // number of prims (leaf if >0)
        bool isLeaf() const { return count > 0; }
    };

    int buildSAH(const std::vector<AABB>& primBounds,
        const std::vector<Vec3>& primCentroids,
        std::vector<int>& primOrder,
        int start, int end);

    int buildTopLevel(const std::vector<AABB>& rootBounds,
        const std::vector<Vec3>& rootCentroids,
        std::vector<int>& rootOrder,
        const std::vector<int>& rootNodeIdx,
        int start, int end);

    static float surfaceArea(const AABB& b);

private:
    int m_leafSize = 4;
    int m_treeletSize = 64;

    std::vector<Triangle> m_tris;
    std::vector<int> m_primIndices;   // triangle indices in leaves
    std::vector<Node> m_nodes;
    int m_root = -1;
};