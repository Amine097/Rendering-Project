#include <vector>
#include <iostream>   // 👈 add this
#include "camera.h"
#include "accel.h"
#include "color.h"
#include "stats.h"
#include <thread>
#include <atomic>
#include <mutex>
#include <chrono>
#include <algorithm>

Color shade(const Hit& hit) {
    if (!hit.hit) {
        return Color(0.0f, 0.0f, 0.0f); // background
    }
    // very simple: map normal to RGB
    Vec3 n = 0.5f * (hit.normal + Vec3(1.0f));
    return Color(n.x, n.y, n.z);
}

void renderImage(const Camera& camera,
    Accel& accel,
    int width,
    int height,
    std::vector<Color>& outPixels,
    std::vector<RayStats>* outStats,
    int threads,
    int tile)
{
    std::cout << "Rendering with " << threads << " threads (tile=16)\n";

    outPixels.resize(width * height);
    if (outStats) outStats->assign(width * height, RayStats{});

    // -------- threads (simple: env var, no CLI changes yet) --------
    if (threads <= 0) {
        threads = (int)std::thread::hardware_concurrency();
        if (threads <= 0) threads = 8;
    }

    // -------- tile config --------
    const int tilesX = (width + tile - 1) / tile;
    const int tilesY = (height + tile - 1) / tile;
    const int totalTiles = tilesX * tilesY;

    std::atomic<int> nextTile(0);
    std::atomic<int> doneTiles(0);

    std::mutex printMutex;
    auto lastPrint = std::chrono::steady_clock::now();

    auto worker = [&](int /*tid*/) {
        while (true) {
            int tIdx = nextTile.fetch_add(1);
            if (tIdx >= totalTiles) break;

            int ty = tIdx / tilesX;
            int tx = tIdx % tilesX;

            int x0 = tx * tile;
            int y0 = ty * tile;
            int x1 = std::min(x0 + tile, width);
            int y1 = std::min(y0 + tile, height);

            for (int y = y0; y < y1; ++y) {
                float v = float(y) / float(height - 1);
                for (int x = x0; x < x1; ++x) {
                    float u = float(x) / float(width - 1);
                    Ray ray = camera.getRay(u, 1.0f - v);

                    RayStats* statsPtr = nullptr;
                    if (outStats) {
                        statsPtr = &(*outStats)[y * width + x];
                    }
                    ray.stats = statsPtr;

                    Hit hit;
                    accel.intersect(ray, hit);
                    outPixels[y * width + x] = shade(hit);
                }
            }

            int finished = doneTiles.fetch_add(1) + 1;

            // Progress printing (throttled)
            auto now = std::chrono::steady_clock::now();
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastPrint).count();
            if (ms > 100) {
                std::lock_guard<std::mutex> lock(printMutex);
                now = std::chrono::steady_clock::now();
                ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastPrint).count();
                if (ms > 100) {
                    lastPrint = now;
                    int pct = (int)(100.0 * finished / totalTiles);
                    std::cout << "\rRendering: " << pct << "% (" << finished
                        << "/" << totalTiles << " tiles)" << std::flush;
                }
            }
        }
        };

    // Launch threads
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (int i = 0; i < threads; ++i) pool.emplace_back(worker, i);
    for (auto& th : pool) th.join();

    std::cout << "\rRendering: 100% (" << totalTiles << "/" << totalTiles
        << " tiles)" << std::endl;
}