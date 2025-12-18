#include <iostream>
#include <vector>
#include <cstdint>
#include <fstream>
#include <memory>
#include <chrono>
#include <iomanip>
#include <string>

#include "vec3.h"
#include "camera.h"
#include "triangle.h"
#include "accel_naive.h"
#include "bvh.h"
#include "stats.h"
#include "color.h"
#include "heatmap.h"
#include "mesh_loader.h"
#include "gpu_naive.h"
#include <filesystem>
#include "accel_grid.h"
#include "lbvh.h"
#include "hlbvh.h"
#include "gpu_bvh.h"
#include "gpu_common.h"
#include "gpu_lbvh.h"

// Simple PPM writer for now (we can switch to PNG via stb later)
void writePPM(const std::string& filename,
    int width,
    int height,
    const std::vector<Color>& pixels)
{
    std::ofstream ofs(filename, std::ios::binary);
    if (!ofs) {
        std::cerr << "Failed to open file for writing: " << filename << "\n";
        return;
    }

    ofs << "P6\n" << width << " " << height << "\n255\n";
    for (int i = 0; i < width * height; ++i) {
        uint8_t r = toByte(pixels[i].x);
        uint8_t g = toByte(pixels[i].y);
        uint8_t b = toByte(pixels[i].z);
        ofs << r << g << b;
    }
}

// Very simple test scene: one triangle
std::vector<Triangle> createTestScene() {
    std::vector<Triangle> tris;

    Triangle t;
    t.v0 = Vec3(-0.5f, -0.5f, -1.0f);
    t.v1 = Vec3(0.5f, -0.5f, -1.0f);
    t.v2 = Vec3(0.0f, 0.5f, -1.0f);

    Vec3 n = normalize(cross(t.v1 - t.v0, t.v2 - t.v0));
    t.n0 = t.n1 = t.n2 = n;

    tris.push_back(t);
    return tris;
}

// forward declaration of renderImage (implemented in renderer.cpp)
void renderImage(const Camera& camera,
    Accel& accel,
    int width,
    int height,
    std::vector<Color>& outPixels,
    std::vector<RayStats>* outStats,
    int threads,
    int tile);

// Simple options struct
struct Options {
    std::string accel = "bvh";   // "bvh" or "naive"
    std::string scenePath = R"(C:\Users\moami\OneDrive\Desktop\Projects\Rendering-Project\models\teapot.obj)";  // OBJ file, optional
    int width = 800;
    int height = 600;
    int threads = 0;   // 0 => auto
    int tile = 16;
    int treelet = 64;
    int leaf = 4;

    bool benchmark = false;

    std::string accelsList;   // "naive;bvh;lbvh;hlbvh;grid;gpu_naive;gpu_bvh"
    std::string scenesList;   // "path1;path2;path3"
    std::string resList;      // "512x512;800x600;1280x720"
    std::string outCsv = "results.csv";

    float alpha = 1.0f;       // combined cost weight for nodes
    bool appendCsv = true;    // append by default
};

static bool toBoolFlag(const std::string& a) {
    return (a == "--benchmark");
}

Options parseArgs(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];

        if (a == "--accel" && i + 1 < argc) {
            opt.accel = argv[++i];
        }
        else if (a == "--scene" && i + 1 < argc) {
            opt.scenePath = argv[++i];
        }
        else if (a == "--width" && i + 1 < argc) {
            opt.width = std::stoi(argv[++i]);
        }
        else if (a == "--height" && i + 1 < argc) {
            opt.height = std::stoi(argv[++i]);
        }
        else if (a == "--threads" && i + 1 < argc) {
            opt.threads = std::max(0, std::atoi(argv[++i]));
        }
        else if (a == "--tile" && i + 1 < argc) {
            opt.tile = std::stoi(argv[++i]);
        }
        else if (a == "--leaf" && i + 1 < argc) {
            opt.leaf = std::stoi(argv[++i]);
        }
        else if (a == "--treelet" && i + 1 < argc) {
            opt.treelet = std::stoi(argv[++i]);
        }
        else if (a == "--alpha" && i + 1 < argc) {
            opt.alpha = std::stof(argv[++i]);
        }
        else if (a == "--benchmark") {
            opt.benchmark = true;
        }
        else if (a == "--accels" && i + 1 < argc) {
            opt.accelsList = argv[++i];
        }
        else if (a == "--scenes" && i + 1 < argc) {
            opt.scenesList = argv[++i];
        }
        else if (a == "--res" && i + 1 < argc) {
            opt.resList = argv[++i];
        }
        else if (a == "--out" && i + 1 < argc) {
            opt.outCsv = argv[++i];
        }
        else if (a == "--no-append") {
            opt.appendCsv = false;
        }
        else {
            std::cout << "Unknown or incomplete argument: " << a << "\n";
        }
    }
    return opt;
}

#include <fstream>
#include <sstream>

static std::vector<std::string> splitSemi(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ';')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

static bool parseRes(const std::string& r, int& w, int& h) {
    auto x = r.find('x');
    if (x == std::string::npos) return false;
    w = std::stoi(r.substr(0, x));
    h = std::stoi(r.substr(x + 1));
    return true;
}

static void writeCsvHeaderIfNeeded(std::ofstream& f) {
    f << "accel,scene,width,height,num_triangles,leaf,treelet,build_ms,render_ms,avg_tri_tests,avg_node_tests, leaf, treelet, alpha, combined_cost\n";
}

std::string getSceneName(const std::string& path) {
    if (path.empty()) return "test_triangle";
    std::filesystem::path p(path);
    return p.filename().string();
}

void appendResultsCSV(const std::string& filename,
    const std::string& accelTag,
    const std::string& sceneName,
    int width,
    int height,
    int numTriangles,
    double buildMs,
    double renderMs,
    double avgTriTests,
    double avgNodeTests,
    int leaf,
    int treelet,
    double combinedCost,
    double alpha)
{
    bool fileExists = std::filesystem::exists(filename);

    std::ofstream ofs(filename, std::ios::app);
    if (!ofs) {
        std::cerr << "Failed to open results CSV: " << filename << "\n";
        return;
    }

    // Write header if new file
    if (!fileExists) {
        ofs << "accel,scene,width,height,num_triangles,build_ms,render_ms,"
            "avg_tri_tests,avg_node_tests\n";
    }

    ofs << accelTag << ","
        << sceneName <<","
        << width << "," << height << ","
        << numTriangles << ","
        << leaf << ","
        << treelet << ","
        << buildMs << ","
        << renderMs << ","
        << avgTriTests << ","
        << avgNodeTests << ","
        << alpha << ","
        << combinedCost
        << "\n";
}
struct RunStats {
    int numTris = 0;
    double buildMs = 0.0;
    double renderMs = 0.0;
    double avgTriTests = 0.0;
    double avgNodeTests = 0.0;
};

// Add this to your runOnce() function in main.cpp
// Replace the GPU handling section with this:

static RunStats runOnce(const Options& opt) {
    RunStats out;

    std::cout << "Accel: " << opt.accel
        << ", width=" << opt.width
        << ", height=" << opt.height << "\n";

    // ---- Load scene ----
    std::vector<Triangle> tris;
    if (!opt.scenePath.empty()) {
        if (!loadOBJ(opt.scenePath, tris)) {
            std::cerr << "Failed to load scene, falling back to test triangle.\n";
            tris = createTestScene();
        }
    }
    else {
        std::cout << "No --scene specified, using test triangle scene.\n";
        tris = createTestScene();
    }

    out.numTris = (int)tris.size();

    bool useGpuNaive = (opt.accel == "gpu_naive");
    bool useGpuBVH = (opt.accel == "gpu_bvh");
    bool useGpuLBVH = (opt.accel == "gpu_lbvh");

    using clock = std::chrono::high_resolution_clock;
    double buildMs = 0.0;
    double renderMs = 0.0;

    int width = opt.width;
    int height = opt.height;
    int threads = opt.threads;

    // ---- Camera params ----
    Vec3 lookFrom(0.0f, 0.5f, 2.0f);
    Vec3 lookAt(0.0f, 0.0f, 0.0f);
    Vec3 up(0.0f, 1.0f, 0.0f);
    float fov = 45.0f;
    float aspect = float(width) / float(height);

    Camera cam(lookFrom, lookAt, up, fov, aspect);

    std::vector<Color> pixels;
    std::vector<RayStats> stats;

    // In main.cpp, update the GPU path sections to properly initialize GpuCameraParams:

    if (useGpuNaive) {
        std::cout << "Using GPU Naive ray casting\n";

        GpuCameraParams gcam;
        gcam.lookFrom = lookFrom;
        gcam.lookAt = lookAt;
        gcam.up = up;
        gcam.fovDegrees = fov;      // Initialize this
        gcam.aspect = aspect;        // Initialize this

        if (!renderImageNaiveGPU(tris, width, height, gcam, pixels, stats, renderMs)) {
            std::cerr << "GPU rendering failed.\n";
            return out;
        }
        buildMs = 0.0; // No build for naive
    }
    else if (useGpuBVH) {
        std::cout << "Using GPU BVH ray tracing\n";

        // Build BVH on CPU first
        BVHAccel cpuBvh(opt.leaf);
        auto tBuildStart = clock::now();
        cpuBvh.build(tris);
        auto tBuildEnd = clock::now();
        buildMs = std::chrono::duration<double, std::milli>(tBuildEnd - tBuildStart).count();

        // Flatten for GPU
        FlatBVH flatBvh = flattenBVH(cpuBvh);

        // Setup camera - properly initialize all fields
        GpuCameraParams gcam;
        gcam.lookFrom = lookFrom;
        gcam.lookAt = lookAt;
        gcam.up = up;
        gcam.fovDegrees = fov;      // Initialize this
        gcam.aspect = aspect;        // Initialize this

        // Render on GPU
        if (!renderImageGpuBVH(tris, flatBvh, width, height, gcam, pixels, stats, renderMs)) {
            std::cerr << "GPU BVH rendering failed.\n";
            return out;
        }
    }
    else if (useGpuLBVH) {
        std::cout << "Using GPU LBVH (full GPU pipeline)\n";

        GpuCameraParams gcam;
        gcam.lookFrom = lookFrom;
        gcam.lookAt = lookAt;
        gcam.up = up;
        gcam.fovDegrees = fov;
        gcam.aspect = aspect;

        if (!buildAndRenderGpuLBVH(tris, width, height, gcam, pixels, stats, buildMs, renderMs)) {
            std::cerr << "GPU LBVH rendering failed.\n";
            return out;
        }
    }
    else {
        // CPU path (existing code)
        std::unique_ptr<Accel> accel;

        if (opt.accel == "naive") {
            accel = std::make_unique<NaiveAccel>();
            std::cout << "Using Naive accelerator\n";
        }
        else if (opt.accel == "grid") {
            accel = std::make_unique<GridAccel>();
            std::cout << "Using Grid accelerator\n";
        }
        else if (opt.accel == "lbvh") {
            accel = std::make_unique<LBVHAccel>(opt.leaf);
            std::cout << "Using LBVH accelerator (Morton order, leaf size " << opt.leaf << ")\n";
        }
        else if (opt.accel == "hlbvh") {
            accel = std::make_unique<HLBVHAccel>(opt.leaf, opt.treelet);
            std::cout << "Using HLBVH accelerator (treelet size " << opt.treelet
                << ", leaf size " << opt.leaf << ")\n";
        }
        else {
            accel = std::make_unique<BVHAccel>(opt.leaf);
            std::cout << "Using BVH accelerator (leaf size " << opt.leaf << ")\n";
        }

        auto tBuildStart = clock::now();
        accel->build(tris);
        auto tBuildEnd = clock::now();
        buildMs = std::chrono::duration<double, std::milli>(tBuildEnd - tBuildStart).count();

        auto tRenderStart = clock::now();
        renderImage(cam, *accel, width, height, pixels, &stats, threads, opt.tile);
        auto tRenderEnd = clock::now();
        renderMs = std::chrono::duration<double, std::milli>(tRenderEnd - tRenderStart).count();
    }

    // ---- Output images & heatmaps (existing code continues...) ----
    std::string accelTag = opt.accel;
    writePPM("output_" + accelTag + ".ppm", width, height, pixels);
    std::cout << "Rendered output_" << accelTag << ".ppm\n";

    long long totalTriTests = 0, totalNodeTests = 0;
    for (const auto& s : stats) {
        totalTriTests += s.triTests;
        totalNodeTests += s.nodeTests;
    }

    double avgTriTests = double(totalTriTests) / double(width * height);
    double avgNodeTests = double(totalNodeTests) / double(width * height);

    out.buildMs = buildMs;
    out.renderMs = renderMs;
    out.avgTriTests = avgTriTests;
    out.avgNodeTests = avgNodeTests;

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Build time:  " << buildMs << " ms\n";
    std::cout << "Render time: " << renderMs << " ms\n";
    std::cout << "Average triangle tests per ray: " << avgTriTests << "\n";
    std::cout << "Average node tests per ray:     " << avgNodeTests << "\n";

    writeHeatmapPPM("heat_tri_" + accelTag + ".ppm",
        width, height, stats, true, HeatmapScale::Log);

    writeHeatmapPPM("heat_node_" + accelTag + ".ppm",
        width, height, stats, false, HeatmapScale::Log);

    writeCombinedHeatmapPPM("heat_cost_" + accelTag + ".ppm",
        width, height, stats, opt.alpha, HeatmapScale::Log);

    float combinedCost = avgTriTests + opt.alpha * avgNodeTests;

    appendResultsCSV("results.csv",
        accelTag,
        getSceneName(opt.scenePath),
        width, height, (int)tris.size(),
        buildMs, renderMs, avgTriTests, avgNodeTests, opt.leaf, opt.treelet, combinedCost, opt.alpha);

    return out;
}

int main(int argc, char** argv) {
    Options opt = parseArgs(argc, argv);

    if (opt.benchmark) {
        std::cerr << "Benchmark mode temporarily disabled while implementing GPU BVH.\n";
        return 1;
    }



    RunStats stats = runOnce(opt);
    return 0;
}