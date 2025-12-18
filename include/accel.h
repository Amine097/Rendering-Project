#pragma once
#include <vector>
#include "triangle.h"
#include "ray.h"

class Accel {
public:
    virtual ~Accel() = default;

    virtual void build(const std::vector<Triangle>& triangles) = 0;

    // Return true if hit, and fill Hit with closest hit
    virtual bool intersect(const Ray& ray, Hit& hit) const = 0;
};
