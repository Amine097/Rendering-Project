#pragma once
#include "vec3.h"
#include "ray.h"

class Camera {
public:
    Camera(const Vec3& lookFrom,
           const Vec3& lookAt,
           const Vec3& up,
           float fovDegrees,
           float aspect)
    {
        float theta = fovDegrees * 3.14159265f / 180.0f;
        float h = std::tan(theta * 0.5f);
        float viewportHeight = 2.0f * h;
        float viewportWidth = aspect * viewportHeight;

        w = normalize(lookFrom - lookAt);
        u = normalize(cross(up, w));
        v = cross(w, u);

        origin = lookFrom;
        horizontal = viewportWidth * u;
        vertical   = viewportHeight * v;
        lowerLeftCorner = origin - horizontal * 0.5f - vertical * 0.5f - w;
    }

    Ray getRay(float s, float t) const {
        Vec3 dir = lowerLeftCorner + s * horizontal + t * vertical - origin;
        return Ray(origin, normalize(dir));
    }

private:
    Vec3 origin;
    Vec3 lowerLeftCorner;
    Vec3 horizontal;
    Vec3 vertical;
    Vec3 u, v, w;
};
