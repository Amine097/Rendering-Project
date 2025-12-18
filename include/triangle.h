#pragma once
#include "vec3.h"
#include "ray.h"

struct Triangle {
    Vec3 v0, v1, v2;
    Vec3 n0, n1, n2; // for shading, can be same as face normal if flat
};

struct Hit {
    bool hit = false;
    float t = 1e30f;
    Vec3 normal;
    int triIndex = -1;
};

inline bool intersectTriangle(const Ray& ray,
                              const Triangle& tri,
                              float& tClosest,
                              Hit& hitOut,
                              int triIndex)
{
    // Möller–Trumbore
    const float EPS = 1e-7f;
    Vec3 edge1 = tri.v1 - tri.v0;
    Vec3 edge2 = tri.v2 - tri.v0;
    Vec3 h = cross(ray.dir, edge2);
    float a = dot(edge1, h);
    if (a > -EPS && a < EPS) return false; // parallel

    float f = 1.0f / a;
    Vec3 s = ray.origin - tri.v0;
    float u = f * dot(s, h);
    if (u < 0.0f || u > 1.0f) return false;

    Vec3 q = cross(s, edge1);
    float v = f * dot(ray.dir, q);
    if (v < 0.0f || u + v > 1.0f) return false;

    float t = f * dot(edge2, q);
    if (t > ray.tMin && t < tClosest && t < ray.tMax) {
        tClosest = t;
        hitOut.hit = true;
        hitOut.t = t;
        hitOut.triIndex = triIndex;

        // interpolate normals (simple version)
        Vec3 n = normalize(tri.n0 * (1 - u - v) + tri.n1 * u + tri.n2 * v);
        hitOut.normal = n;

        return true;
    }
    return false;
}
