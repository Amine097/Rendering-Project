#include "accel_naive.h"
#include "stats.h"

bool NaiveAccel::intersect(const Ray& ray, Hit& hit) const {
    bool found = false;
    float tClosest = hit.t; // start with whatever is in hit.t (usually big)

    for (int i = 0; i < static_cast<int>(m_triangles.size()); ++i) {
        if (ray.stats) {
            ray.stats->triTests++;
        }
        Hit tmp;
        tmp.t = tClosest;
        if (intersectTriangle(ray, m_triangles[i], tClosest, tmp, i)) {
            found = true;
            hit = tmp;
        }
    }

    return found;
}
