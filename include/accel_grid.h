#pragma once
#include <vector>
#include "accel.h"
#include "aabb.h"
#include "triangle.h"
#include "stats.h"

// Very simple uniform grid accelerator.
// Each cell stores a list of triangle indices,
// we traverse using a 3D DDA.

class GridAccel : public Accel {
public:
    // maxCellsPerAxis: soft upper bound for nx, ny, nz
    explicit GridAccel(int maxCellsPerAxis = 64)
        : m_maxCellsPerAxis(maxCellsPerAxis),
        m_nx(0), m_ny(0), m_nz(0)
    {
    }

    void build(const std::vector<Triangle>& triangles) override;
    bool intersect(const Ray& ray, Hit& hit) const override;

private:
    int index(int ix, int iy, int iz) const {
        return ix + m_nx * (iy + m_ny * iz);
    }

    AABB m_bounds;
    int  m_maxCellsPerAxis;
    int  m_nx, m_ny, m_nz;
    Vec3 m_cellSize;

    std::vector<Triangle> m_tris;
    std::vector<std::vector<int>> m_cells; // size = nx * ny * nz
};
