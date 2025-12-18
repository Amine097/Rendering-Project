#pragma once
#include <string>
#include <vector>
#include "triangle.h"

// Load a simple OBJ file with only triangles or polygons.
// Supports faces like: f v1 v2 v3  OR  f v1/... v2/... v3/...
// Returns true on success, false on failure.
bool loadOBJ(const std::string& filename, std::vector<Triangle>& outTris);
