#pragma once
#include "vec3.h"

struct RayStats; // forward declaration

struct Ray {
    Vec3 origin;
    Vec3 dir;
    float tMin;
    float tMax;
    RayStats* stats; // optional pointer for heatmap stats

    Ray() : origin(), dir(0,0,1), tMin(0.001f), tMax(1e30f), stats(nullptr) {}
    Ray(const Vec3& o, const Vec3& d, float tMin_ = 0.001f, float tMax_ = 1e30f)
        : origin(o), dir(d), tMin(tMin_), tMax(tMax_), stats(nullptr) {}
};
