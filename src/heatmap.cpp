#include "heatmap.h"
#include <fstream>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <cmath>
#include <numeric>

static void printStatsSummary(const std::string& label, const std::vector<int>& vals) {
    const int n = (int)vals.size();
    if (n == 0) return;

    long long sum = 0;
    int vmax = 0;
    for (int v : vals) { sum += v; vmax = std::max(vmax, v); }

    const double mean = (double)sum / (double)n;

    double var = 0.0;
    for (int v : vals) {
        double d = (double)v - mean;
        var += d * d;
    }
    var /= (double)n;
    const double stddev = std::sqrt(var);

    // percentile (copy + nth_element)
    std::vector<int> tmp = vals;
    int p95 = 0;
    if (n == 1) {
        p95 = tmp[0];
    }
    else {
        int k = (int)std::floor(0.95 * (n - 1));
        std::nth_element(tmp.begin(), tmp.begin() + k, tmp.end());
        p95 = tmp[k];
    }

    std::cout << label
        << ": mean=" << mean
        << "  std=" << stddev
        << "  p95=" << p95
        << "  max=" << vmax
        << "\n";
}

// Simple blue -> cyan -> green -> yellow -> red colormap
static Color colormap(float t) {
    t = std::clamp(t, 0.0f, 1.0f);

    // We'll split [0,1] into 4 segments
    if (t < 0.25f) {
        float u = t / 0.25f;          // 0 -> 1
        return Color(0.0f, u, 1.0f);  // blue -> cyan
    }
    else if (t < 0.5f) {
        float u = (t - 0.25f) / 0.25f;
        return Color(0.0f, 1.0f, 1.0f - u); // cyan -> green
    }
    else if (t < 0.75f) {
        float u = (t - 0.5f) / 0.25f;
        return Color(u, 1.0f, 0.0f);       // green -> yellow
    }
    else {
        float u = (t - 0.75f) / 0.25f;
        return Color(1.0f, 1.0f - u, 0.0f); // yellow -> red
    }
}

void writeHeatmapPPM(const std::string& filename,
    int width,
    int height,
    const std::vector<RayStats>& stats,
    bool useTriTests, 
    HeatmapScale scale)
{
    std::vector<int> values;
    values.reserve(width * height);

    if (stats.size() != static_cast<size_t>(width * height)) {
        std::cerr << "Heatmap: stats size mismatch\n";
        return;
    }

    // Find max value
    int maxVal = 0;
    for (const auto& s : stats) {
        int v = useTriTests ? s.triTests : s.nodeTests;
        if (v > maxVal) maxVal = v;
        values.push_back(v);
    }

    if (maxVal == 0) {
        std::cerr << "Heatmap: all values are zero, writing black image: " << filename << "\n";
    }

    std::ofstream ofs(filename, std::ios::binary);
    if (!ofs) {
        std::cerr << "Failed to open heatmap file: " << filename << "\n";
        return;
    }

    ofs << "P6\n" << width << " " << height << "\n255\n";

    for (int i = 0; i < width * height; ++i) {
        int v = useTriTests ? stats[i].triTests : stats[i].nodeTests;
        float t = 0.0f;
        if (maxVal > 0) {
            if (scale == HeatmapScale::Linear) {
                t = (float)v / (float)maxVal;
            }
            else { // Log scale
                t = std::log(1.0f + (float)v) / std::log(1.0f + (float)maxVal);
            }
        }
        Color c = colormap(t);

        uint8_t r = toByte(c.x);
        uint8_t g = toByte(c.y);
        uint8_t b = toByte(c.z);
        ofs << r << g << b;
    }

    std::cout << "Wrote heatmap ("
        << (scale == HeatmapScale::Log ? "log" : "linear")
        << "): " << filename
        << " (max " << (useTriTests ? "tri" : "node")
        << " tests = " << maxVal << ")\n";

    printStatsSummary(useTriTests ? "TriTests" : "NodeTests", values);
}

void writeCombinedHeatmapPPM(const std::string& filename,
    int width,
    int height,
    const std::vector<RayStats>& stats,
    float alpha,
    HeatmapScale scale)
{
    std::vector<int> values;
    values.reserve(stats.size());

    int maxVal = 0;
    for (const auto& s : stats) {
        int v = (int)(s.nodeTests * alpha + s.triTests);
        values.push_back(v);
        maxVal = std::max(maxVal, v);
    }

    std::ofstream out(filename, std::ios::binary);
    out << "P6\n" << width << " " << height << "\n255\n";

    for (int v : values) {
        float t = 0.0f;
        if (maxVal > 0) {
            if (scale == HeatmapScale::Linear)
                t = (float)v / (float)maxVal;
            else
                t = std::log(1.0f + v) / std::log(1.0f + maxVal);
        }

        // blue → red
        unsigned char r = (unsigned char)(255 * t);
        unsigned char g = 0;
        unsigned char b = (unsigned char)(255 * (1.0f - t));
        out.put(r); out.put(g); out.put(b);
    }

    out.close();

    std::cout << "Wrote combined cost heatmap ("
        << (scale == HeatmapScale::Log ? "log" : "linear")
        << ", alpha=" << alpha << "): "
        << filename << "\n";

    printStatsSummary("CombinedCost", values);
}