#pragma once
#include "vec3.h"
#include "ray.h"

struct AABB {
    Vec3 min;
    Vec3 max;

    AABB()
        : min(1e30f), max(-1e30f) {
    }

    AABB(const Vec3& mi, const Vec3& ma)
        : min(mi), max(ma) {
    }

    void expand(const Vec3& p) {
        min = minVec(min, p);
        max = maxVec(max, p);
    }

    void expand(const AABB& b) {
        min = minVec(min, b.min);
        max = maxVec(max, b.max);
    }

    int longestAxis() const {
        Vec3 d = max - min;
        if (d.x >= d.y && d.x >= d.z) return 0;
        if (d.y >= d.z) return 1;
        return 2;
    }

    float surfaceArea() const {
        Vec3 e = max - min;
        return 2.0f * (e.x * e.y + e.x * e.z + e.y * e.z);
    }
};

// Slab intersection test
inline bool intersectAABB(const AABB& box, const Ray& ray, float tMaxCurrent) {
    float tmin = ray.tMin;
    float tmax = tMaxCurrent;

    for (int i = 0; i < 3; ++i) {
        float origin = (i == 0 ? ray.origin.x : (i == 1 ? ray.origin.y : ray.origin.z));
        float dir = (i == 0 ? ray.dir.x : (i == 1 ? ray.dir.y : ray.dir.z));
        float invD = 1.0f / dir;

        float bmin = (i == 0 ? box.min.x : (i == 1 ? box.min.y : box.min.z));
        float bmax = (i == 0 ? box.max.x : (i == 1 ? box.max.y : box.max.z));

        float t0 = (bmin - origin) * invD;
        float t1 = (bmax - origin) * invD;
        if (invD < 0.0f) std::swap(t0, t1);

        tmin = t0 > tmin ? t0 : tmin;
        tmax = t1 < tmax ? t1 : tmax;
        if (tmax < tmin)
            return false;
    }
    return true;
}

inline bool intersectAABB_TNear(const AABB& box, const Ray& ray, float tMaxCurrent, float& tNearOut) {
    float tmin = ray.tMin;
    float tmax = tMaxCurrent;

    for (int i = 0; i < 3; ++i) {
        float origin = (i == 0 ? ray.origin.x : (i == 1 ? ray.origin.y : ray.origin.z));
        float dir = (i == 0 ? ray.dir.x : (i == 1 ? ray.dir.y : ray.dir.z));

        // Handle near-zero dir (avoid inf/nan)
        if (std::abs(dir) < 1e-8f) {
            float bmin = (i == 0 ? box.min.x : (i == 1 ? box.min.y : box.min.z));
            float bmax = (i == 0 ? box.max.x : (i == 1 ? box.max.y : box.max.z));
            if (origin < bmin || origin > bmax) return false;
            continue;
        }

        float invD = 1.0f / dir;

        float bmin = (i == 0 ? box.min.x : (i == 1 ? box.min.y : box.min.z));
        float bmax = (i == 0 ? box.max.x : (i == 1 ? box.max.y : box.max.z));

        float t0 = (bmin - origin) * invD;
        float t1 = (bmax - origin) * invD;
        if (invD < 0.0f) std::swap(t0, t1);

        tmin = (t0 > tmin ? t0 : tmin);
        tmax = (t1 < tmax ? t1 : tmax);
        if (tmax < tmin) return false;
    }

    tNearOut = tmin;
    return true;
}