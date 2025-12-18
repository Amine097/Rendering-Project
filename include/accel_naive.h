#pragma once
#include "accel.h"
#include <vector>

class NaiveAccel : public Accel {
public:
    void build(const std::vector<Triangle>& triangles) override {
        m_triangles = triangles;
    }

    bool intersect(const Ray& ray, Hit& hit) const override;

    const std::vector<Triangle>& triangles() const { return m_triangles; }

private:
    std::vector<Triangle> m_triangles;
};
