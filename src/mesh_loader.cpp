#include "mesh_loader.h"
#include <fstream>
#include <sstream>
#include <iostream>

bool loadOBJ(const std::string& filename, std::vector<Triangle>& outTris) {
    std::ifstream ifs(filename);
    if (!ifs) {
        std::cerr << "Failed to open OBJ file: " << filename << "\n";
        return false;
    }

    std::vector<Vec3> positions;
    // (We ignore OBJ vertex normals for now and compute face normals)

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') continue;

        std::stringstream ss(line);
        std::string tag;
        ss >> tag;
        if (tag == "v") {
            float x, y, z;
            ss >> x >> y >> z;
            positions.emplace_back(x, y, z);
        }
        else if (tag == "f") {
            // Collect all vertex tokens for this face
            std::vector<std::string> tokens;
            std::string tok;
            while (ss >> tok) {
                tokens.push_back(tok);
            }
            if (tokens.size() < 3) {
                continue; // invalid face
            }

            auto parseIndex = [](const std::string& t) -> int {
                // handle: "idx" or "idx/..." or "idx//..."
                size_t slashPos = t.find('/');
                std::string num = (slashPos == std::string::npos)
                    ? t
                    : t.substr(0, slashPos);
                return std::stoi(num);
                };

            // Convert tokens to position indices (1-based to 0-based)
            std::vector<int> indices(tokens.size());
            for (size_t i = 0; i < tokens.size(); ++i) {
                int idx = parseIndex(tokens[i]);
                if (idx < 0) {
                    idx = static_cast<int>(positions.size()) + idx + 1; // negative indices
                }
                indices[i] = idx - 1; // to 0-based
            }

            // Triangulate polygon with a fan (v0, v[i], v[i+1])
            for (size_t i = 1; i + 1 < indices.size(); ++i) {
                int i0 = indices[0];
                int i1 = indices[i];
                int i2 = indices[i + 1];

                if (i0 < 0 || i0 >= (int)positions.size() ||
                    i1 < 0 || i1 >= (int)positions.size() ||
                    i2 < 0 || i2 >= (int)positions.size()) {
                    std::cerr << "OBJ face index out of range in " << filename << "\n";
                    continue;
                }

                Triangle tri;
                tri.v0 = positions[i0];
                tri.v1 = positions[i1];
                tri.v2 = positions[i2];

                // Face normal
                Vec3 n = normalize(cross(tri.v1 - tri.v0, tri.v2 - tri.v0));
                tri.n0 = tri.n1 = tri.n2 = n;

                outTris.push_back(tri);
            }
        }
    }

    std::cout << "Loaded OBJ: " << filename
        << " (" << positions.size() << " vertices, "
        << outTris.size() << " triangles)\n";

    if (outTris.empty()) {
        std::cerr << "Warning: no triangles loaded from OBJ " << filename << "\n";
        return false;
    }

    return true;
}
