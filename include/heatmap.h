#pragma once
#include <string>
#include <vector>
#include "color.h"
#include "stats.h"

enum class HeatmapScale {
    Linear,
    Log
};

void writeHeatmapPPM(const std::string& filename,
    int width,
    int height,
    const std::vector<RayStats>& stats,
    bool useTriTests,
    HeatmapScale scale = HeatmapScale::Linear);

void writeCombinedHeatmapPPM(const std::string& filename,
    int width,
    int height,
    const std::vector<RayStats>& stats,
    float alpha,
    HeatmapScale scale = HeatmapScale::Log);

