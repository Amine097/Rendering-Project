# Quick Start Guide - Ray Tracer Benchmarking & Report Generation

## 📁 File Organization

```
Rendering-Project/
├── build/                      # CMake build directory
├── models/                     # Test scenes (.obj files)
├── plots/                      # Generated visualizations (created by scripts)
├── results.csv                 # Benchmark data
├── run_benchmarks.py           # Automated testing
├── plot_results.py             # Analysis & plotting
├── report_template.tex         # LaTeX report
└── README.md / QUICK_START.md  # This file
```

## 🚀 Step-by-Step Workflow

### Step 1: Build the Project

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --config Release
```

### Step 2: Quick Manual Test

```bash
# Test GPU LBVH on car model
.\rendering_intro.exe --accel gpu_lbvh --scene ..\models\car.obj --width 1920 --height 1080

# Compare with CPU BVH
.\rendering_intro.exe --accel bvh --scene ..\models\car.obj --width 1920 --height 1080
```

### Step 3: Run Full Benchmark Suite

```bash
# Copy benchmark script to build directory
cp ../run_benchmarks.py .

# Run all experiments (takes ~30-60 minutes)
python run_benchmarks.py
```

This will test:
- All acceleration methods
- Multiple resolutions (800×600, 1920×1080, 4K)
- Different BVH parameters
- Multiple scenes

### Step 4: Generate Plots

```bash
# Copy plotting script
cp ../plot_results.py .

# Generate all visualizations
python plot_results.py
```

Outputs:
- `plots/render_comparison.png` - Performance comparison
- `plots/resolution_scaling.png` - Scaling analysis
- `plots/build_vs_render.png` - Trade-off visualization
- `plots/traversal_stats.png` - Efficiency metrics
- `plots/gpu_speedup_table.png` - Detailed speedup table
- `summary_stats.txt` - Text summary

### Step 5: Write Your Report

1. Copy `report_template.tex` to your LaTeX editor
2. Fill in your system specifications
3. Replace placeholder values with your actual results
4. Include generated plots in `plots/` directory
5. Compile: `pdflatex report_template.tex`

## 📊 Understanding the Results

### Results CSV Columns

| Column | Description |
|--------|-------------|
| `accel` | Acceleration method (bvh, lbvh, gpu_bvh, etc.) |
| `scene` | Scene filename |
| `width`, `height` | Resolution |
| `num_triangles` | Triangle count |
| `build_ms` | Build time in milliseconds |
| `render_ms` | Render time in milliseconds |
| `avg_tri_tests` | Average triangle tests per ray |
| `avg_node_tests` | Average node tests per ray |
| `leaf` | BVH leaf size parameter |
| `treelet` | HLBVH treelet size |

### Key Metrics Explained

**Build Time**: Time to construct acceleration structure
- Lower is better
- LBVH fastest (~500ms), SAH BVH slowest (~7000ms)
- GPU LBVH builds entirely on GPU (~50-100ms)

**Render Time**: Time to trace all rays
- Lower is better
- GPU methods 100× faster at high resolution
- CPU linear scaling, GPU near-constant

**Triangle Tests**: Average tests per ray
- Lower is better
- SAH BVH best quality (~2.5)
- Naive worst (= total triangle count)

**Node Tests**: Average BVH nodes visited per ray
- Lower is better
- Indicates tree quality
- Typically 15-25 for good BVH

## 🎨 Heatmap Interpretation

**Blue/Cool Colors**: Low computational cost
- Empty space, efficient traversal
- Far from geometry

**Red/Hot Colors**: High computational cost
- Complex geometry, many tests
- Silhouettes, overlapping surfaces

**What to Look For**:
- Naive: Uniform red (bad!)
- Grid: Clustered patterns
- BVH: Blue background, red only at edges (good!)

## 🔬 Experiments for Report

### Experiment 1: Method Comparison
**Goal**: Show which structure is fastest/best quality

```bash
for accel in naive grid bvh lbvh hlbvh gpu_bvh gpu_lbvh; do
    rendering_intro --accel $accel --scene car.obj --width 1920 --height 1080
done
```

**Expected**: GPU fastest, SAH BVH best quality

### Experiment 2: Resolution Scaling
**Goal**: Demonstrate GPU advantage at high resolution

```bash
for res in "800 600" "1920 1080" "3840 2160"; do
    rendering_intro --accel bvh --scene car.obj --width $res
    rendering_intro --accel gpu_bvh --scene car.obj --width $res
done
```

**Expected**: GPU speedup increases with resolution

### Experiment 3: Parameter Tuning
**Goal**: Find optimal BVH leaf size

```bash
for leaf in 1 2 4 8 16; do
    rendering_intro --accel bvh --scene car.obj --leaf $leaf
done
```

**Expected**: Leaf size 4-8 optimal

### Experiment 4: Scene Complexity
**Goal**: Show how performance scales with geometry

```bash
for scene in teapot.obj bunny.obj car.obj; do
    rendering_intro --accel bvh --scene $scene
done
```

**Expected**: Build time grows with triangle count

## 📝 Report Writing Tips

### Introduction
- Explain why acceleration structures are needed
- State your research questions
- Preview your main findings

### Background
- Explain ray tracing fundamentals
- Describe each acceleration structure algorithmically
- Include pseudocode for BVH construction

### Implementation
- Describe your software architecture
- Highlight key implementation choices
- Mention CUDA optimizations for GPU

### Results
- Present data with tables and graphs
- Use heatmaps to show visual differences
- Compare build time vs render time trade-offs

### Discussion
- Explain WHY results occurred
- Compare to expected behavior
- Acknowledge limitations
- Suggest improvements

### Conclusion
- Summarize key findings
- Give practical recommendations
- Suggest future work

## 🐛 Troubleshooting

### "CUDA out of memory"
- Reduce resolution
- Use smaller scene
- Close other GPU applications

### "Build time varies wildly"
- Run multiple times, average results
- Disable background applications
- Use Release build, not Debug

### "GPU slower than CPU at low resolution"
- This is normal! Not enough parallelism
- Use 1920×1080 or higher for GPU advantage

### "Heatmaps look wrong"
- Check log scale is enabled
- Verify stats are being recorded
- Ensure ray.stats pointer is set

## 📈 Expected Results Summary

| Resolution | CPU BVH | GPU BVH | Speedup |
|------------|---------|---------|---------|
| 800×600    | 400ms   | 16ms    | 25×     |
| 1920×1080  | 1950ms  | 17ms    | 111×    |
| 3840×2160  | 8000ms  | 8ms     | 1000×   |

| Method | Build (ms) | Render (ms) | Tri Tests |
|--------|------------|-------------|-----------|
| Naive  | 0          | 500,000     | 193,000   |
| Grid   | 100        | 5,000       | 1,000     |
| BVH    | 7,000      | 1,950       | 2.5       |
| LBVH   | 500        | 2,500       | 3.5       |
| GPU BVH| 7,000      | 17          | 2.5       |

## 📚 Additional Resources

- **BVH Survey**: https://doi.org/10.1111/cgf.142662
- **LBVH Paper**: Lauterbach et al. 2009
- **Ray Tracing Gems**: Free online book
- **PBRT Book**: Physically Based Rendering (Chapter 4)