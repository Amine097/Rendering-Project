#include "accel_grid.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <iostream>

namespace {
    inline int clampInt(int v, int lo, int hi) {
        return std::max(lo, std::min(hi, v));
    }
}

// Build uniform grid
void GridAccel::build(const std::vector<Triangle>& triangles) {
    m_tris = triangles;
    m_nx = m_ny = m_nz = 0;
    m_cells.clear();

    if (m_tris.empty()) {
        return;
    }

    // 1) Compute overall bounds
    m_bounds = AABB();
    for (const auto& t : m_tris) {
        m_bounds.expand(t.v0);
        m_bounds.expand(t.v1);
        m_bounds.expand(t.v2);
    }

    Vec3 diag = m_bounds.max - m_bounds.min;
    float maxExtent = std::max({ std::abs(diag.x), std::abs(diag.y), std::abs(diag.z) });

    if (maxExtent <= 0.0f) {
        // Degenerate scene, fall back to 1 cell
        m_nx = m_ny = m_nz = 1;
        m_cellSize = Vec3(1.0f, 1.0f, 1.0f);
    }
    else {
        // 2) Decide grid resolution
        int nPrims = static_cast<int>(m_tris.size());
        float cubeRoot = std::cbrt(static_cast<float>(nPrims)); // ? 1 prim / cell

        auto axisCells = [&](float extent) -> int {
            float rel = (maxExtent > 0.0f) ? extent / maxExtent : 1.0f;
            rel = std::max(rel, 0.1f); // avoid zero
            int n = static_cast<int>(std::round(cubeRoot * rel));
            n = std::max(1, n);
            n = std::min(m_maxCellsPerAxis, n);
            return n;
            };

        m_nx = axisCells(diag.x);
        m_ny = axisCells(diag.y);
        m_nz = axisCells(diag.z);

        if (m_nx <= 0) m_nx = 1;
        if (m_ny <= 0) m_ny = 1;
        if (m_nz <= 0) m_nz = 1;

        m_cellSize = Vec3(
            (m_nx > 0 ? diag.x / static_cast<float>(m_nx) : 1.0f),
            (m_ny > 0 ? diag.y / static_cast<float>(m_ny) : 1.0f),
            (m_nz > 0 ? diag.z / static_cast<float>(m_nz) : 1.0f)
        );

        // Safety: avoid zeros
        if (std::abs(m_cellSize.x) < 1e-6f) m_cellSize.x = (diag.x >= 0 ? 1e-6f : -1e-6f);
        if (std::abs(m_cellSize.y) < 1e-6f) m_cellSize.y = (diag.y >= 0 ? 1e-6f : -1e-6f);
        if (std::abs(m_cellSize.z) < 1e-6f) m_cellSize.z = (diag.z >= 0 ? 1e-6f : -1e-6f);
    }

    int numCells = m_nx * m_ny * m_nz;
    if (numCells <= 0) {
        // Should never happen, but keep it safe
        m_nx = m_ny = m_nz = 1;
        numCells = 1;
    }

    m_cells.clear();
    m_cells.resize(numCells);

    auto toCell = [&](float x, float minX, float cellSize, int n) -> int {
        float u = (x - minX) / cellSize;
        int ix = static_cast<int>(std::floor(u));
        return clampInt(ix, 0, n - 1);
        };

    // 3) Insert triangles into overlapping cells
    for (int tIdx = 0; tIdx < static_cast<int>(m_tris.size()); ++tIdx) {
        const Triangle& tri = m_tris[tIdx];

        AABB tb;
        tb.expand(tri.v0);
        tb.expand(tri.v1);
        tb.expand(tri.v2);

        int ix0 = toCell(tb.min.x, m_bounds.min.x, m_cellSize.x, m_nx);
        int iy0 = toCell(tb.min.y, m_bounds.min.y, m_cellSize.y, m_ny);
        int iz0 = toCell(tb.min.z, m_bounds.min.z, m_cellSize.z, m_nz);

        int ix1 = toCell(tb.max.x, m_bounds.min.x, m_cellSize.x, m_nx);
        int iy1 = toCell(tb.max.y, m_bounds.min.y, m_cellSize.y, m_ny);
        int iz1 = toCell(tb.max.z, m_bounds.min.z, m_cellSize.z, m_nz);

        for (int iz = iz0; iz <= iz1; ++iz) {
            for (int iy = iy0; iy <= iy1; ++iy) {
                for (int ix = ix0; ix <= ix1; ++ix) {
                    int cidx = index(ix, iy, iz);
                    if (cidx < 0 || cidx >= static_cast<int>(m_cells.size())) {
                        // Safety guard; should never happen
                        continue;
                    }
                    m_cells[cidx].push_back(tIdx);
                }
            }
        }
    }

    std::cout << "GridAccel built: "
        << m_nx << "x" << m_ny << "x" << m_nz
        << " cells (" << m_cells.size() << ")\n";
}

// 3D DDA grid traversal
bool GridAccel::intersect(const Ray& ray, Hit& hit) const {
    if (m_tris.empty() || m_nx == 0 || m_ny == 0 || m_nz == 0) {
        return false;
    }

    const float INF = std::numeric_limits<float>::infinity();

    // Intersect ray with overall grid bounds to get entry/exit t
    float t0 = ray.tMin;
    float t1 = ray.tMax;

    for (int axis = 0; axis < 3; ++axis) {
        float origin = (axis == 0 ? ray.origin.x : (axis == 1 ? ray.origin.y : ray.origin.z));
        float dir = (axis == 0 ? ray.dir.x : (axis == 1 ? ray.dir.y : ray.dir.z));
        float bmin = (axis == 0 ? m_bounds.min.x : (axis == 1 ? m_bounds.min.y : m_bounds.min.z));
        float bmax = (axis == 0 ? m_bounds.max.x : (axis == 1 ? m_bounds.max.y : m_bounds.max.z));

        if (std::abs(dir) < 1e-8f) {
            // Parallel to slab
            if (origin < bmin || origin > bmax) {
                return false; // misses the grid
            }
            continue;
        }

        float invD = 1.0f / dir;
        float tNear = (bmin - origin) * invD;
        float tFar = (bmax - origin) * invD;
        if (tNear > tFar) std::swap(tNear, tFar);

        t0 = std::max(t0, tNear);
        t1 = std::min(t1, tFar);
        if (t1 < t0) {
            return false;
        }
    }

    // Starting point
    Vec3 startP = ray.origin + ray.dir * t0;

    auto toCell = [&](float x, float minX, float cellSize, int n) -> int {
        float u = (x - minX) / cellSize;
        int ix = static_cast<int>(std::floor(u));
        return clampInt(ix, 0, n - 1);
        };

    int ix = toCell(startP.x, m_bounds.min.x, m_cellSize.x, m_nx);
    int iy = toCell(startP.y, m_bounds.min.y, m_cellSize.y, m_ny);
    int iz = toCell(startP.z, m_bounds.min.z, m_cellSize.z, m_nz);

    auto setupAxis = [&](float origin, float dir, float minX, float cellSize, int i, int n,
        int& step, float& tMax, float& tDelta)
        {
            if (std::abs(dir) < 1e-8f) {
                step = 0;
                tMax = INF;
                tDelta = INF;
                return;
            }
            float invD = 1.0f / dir;

            if (dir > 0.0f) {
                step = 1;
                float nextBoundary = minX + (static_cast<float>(i + 1) * cellSize);
                tMax = (nextBoundary - origin) * invD;
                tDelta = cellSize * invD;
            }
            else {
                step = -1;
                float nextBoundary = minX + (static_cast<float>(i) * cellSize);
                tMax = (nextBoundary - origin) * invD;
                tDelta = -cellSize * invD;
            }
        };

    int stepX, stepY, stepZ;
    float tMaxX, tMaxY, tMaxZ;
    float tDeltaX, tDeltaY, tDeltaZ;

    setupAxis(ray.origin.x, ray.dir.x, m_bounds.min.x, m_cellSize.x, ix, m_nx, stepX, tMaxX, tDeltaX);
    setupAxis(ray.origin.y, ray.dir.y, m_bounds.min.y, m_cellSize.y, iy, m_ny, stepY, tMaxY, tDeltaY);
    setupAxis(ray.origin.z, ray.dir.z, m_bounds.min.z, m_cellSize.z, iz, m_nz, stepZ, tMaxZ, tDeltaZ);

    bool found = false;
    float tClosest = hit.t;

    while (true) {
        if (ix < 0 || ix >= m_nx || iy < 0 || iy >= m_ny || iz < 0 || iz >= m_nz) {
            break;
        }

        int cidx = index(ix, iy, iz);
        if (cidx < 0 || cidx >= static_cast<int>(m_cells.size())) {
            // Safety guard; should not happen, but prevents vector OOB
            break;
        }

        const auto& cellList = m_cells[cidx];

        if (ray.stats) {
            ray.stats->nodeTests++; // count one "node" per visited cell
        }

        for (int triIdx : cellList) {
            if (ray.stats) {
                ray.stats->triTests++;
            }

            const Triangle& tri = m_tris[triIdx];
            Hit tmp;
            tmp.t = tClosest;
            if (intersectTriangle(ray, tri, tClosest, tmp, triIdx)) {
                found = true;
                hit = tmp;
            }
        }

        float nextT = std::min({ tMaxX, tMaxY, tMaxZ });
        if (found && tClosest < nextT) {
            break;
        }

        // Step to next cell
        if (tMaxX < tMaxY) {
            if (tMaxX < tMaxZ) {
                ix += stepX;
                tMaxX += tDeltaX;
            }
            else {
                iz += stepZ;
                tMaxZ += tDeltaZ;
            }
        }
        else {
            if (tMaxY < tMaxZ) {
                iy += stepY;
                tMaxY += tDeltaY;
            }
            else {
                iz += stepZ;
                tMaxZ += tDeltaZ;
            }
        }

        if (std::min({ tMaxX, tMaxY, tMaxZ }) > t1) {
            break;
        }
    }

    return found;
}
