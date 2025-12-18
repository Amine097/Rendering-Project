import subprocess
import time
from pathlib import Path
import sys
from tqdm import tqdm

# Configuration
EXECUTABLE = r"out\build\x64-Debug\rendering_intro.exe"
RESULTS_CSV = "results.csv"

# Alternate paths to check (if run from different directories)
ALTERNATE_PATHS = [
    r"rendering_intro.exe",  # If run from build dir
    r"out\build\x64-Debug\rendering_intro.exe",  # If run from project root
    r"..\out\build\x64-Debug\rendering_intro.exe",  # If run from scripts folder
]

# Test configurations
ACCELERATION_METHODS = [
    # 'naive',  # ← SKIP - too slow (hours for high res!)
    'grid',      # Simple baseline
    'bvh',       # Quality reference
    'lbvh',      # Fast build
    'hlbvh',     # Hybrid
    'gpu_bvh',   # GPU render
    'gpu_lbvh'   # Full GPU pipeline
]

SCENES = [
    r"C:\Users\moami\OneDrive\Desktop\Projects\Rendering-Project\models\teapot.obj",
    r"C:\Users\moami\OneDrive\Desktop\Projects\Rendering-Project\models\car.obj",
]

RESOLUTIONS = [
    (800, 600),
    (1920, 1080),
    (3840, 2160),
]

# BVH parameters to test
BVH_LEAF_SIZES = [1, 4, 8, 16]
HLBVH_TREELET_SIZES = [32, 64, 128]

def run_experiment(accel, scene, width, height, leaf=4, treelet=64, pbar=None):
    """Run a single experiment"""
    scene_name = Path(scene).stem
    
    cmd = [
        EXECUTABLE,
        '--accel', accel,
        '--scene', scene,
        '--width', str(width),
        '--height', str(height),
        '--leaf', str(leaf),
        '--treelet', str(treelet)
    ]
    
    # Description for progress bar
    desc = f"{accel:10} | {scene_name:10} | {width}x{height}"
    if pbar:
        pbar.set_description(desc)
    else:
        print(f"\nRunning: {desc}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        
        if result.returncode != 0:
            if pbar:
                tqdm.write(f"  ❌ FAILED: {desc}")
            else:
                print(f"❌ FAILED with return code {result.returncode}")
            return False
        
        # Extract and display key metrics
        build_time = render_time = None
        for line in result.stdout.split('\n'):
            if 'Build time:' in line:
                build_time = line.split(':')[1].strip()
            elif 'Render time:' in line:
                render_time = line.split(':')[1].strip()
        
        if pbar and build_time and render_time:
            tqdm.write(f"  ✓ {desc} | Build: {build_time:>12} | Render: {render_time:>12}")
        
        return True
        
    except subprocess.TimeoutExpired:
        if pbar:
            tqdm.write(f"  ❌ TIMEOUT: {desc}")
        else:
            print("❌ TIMEOUT (>10 minutes)")
        return False
    except Exception as e:
        if pbar:
            tqdm.write(f"  ❌ ERROR: {desc} - {e}")
        else:
            print(f"❌ ERROR: {e}")
        return False

def run_basic_comparison():
    """Run basic comparison of all methods at standard resolution"""
    print("\n" + "="*70)
    print("PHASE 1: BASIC METHOD COMPARISON")
    print("="*70)
    
    scene = SCENES[0]  # Use smaller scene for naive/grid
    
    success_count = 0
    experiments = []
    
    for accel in ACCELERATION_METHODS:
        # Grid is slow - use medium resolution
        if accel == 'grid':
            experiments.append((accel, scene, 800, 600, 4, 64))
        # All other methods at full resolution
        else:
            experiments.append((accel, scene, 1920, 1080, 4, 64))
    
    # Run with progress bar
    with tqdm(total=len(experiments), desc="Phase 1", unit="test", 
              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
        for accel, scene, w, h, leaf, treelet in experiments:
            if run_experiment(accel, scene, w, h, leaf, treelet, pbar):
                success_count += 1
            pbar.update(1)
            time.sleep(1)
    
    print(f"\n✓ Phase 1 complete: {success_count}/{len(experiments)} successful\n")
    return success_count, len(experiments)

def run_resolution_scaling():
    """Test resolution scaling for BVH methods"""
    print("="*70)
    print("PHASE 2: RESOLUTION SCALING")
    print("="*70)
    
    scene = SCENES[-1]  # Use largest scene
    methods = ['bvh', 'lbvh', 'hlbvh', 'gpu_bvh', 'gpu_lbvh']
    
    success_count = 0
    experiments = []
    
    for width, height in RESOLUTIONS:
        for accel in methods:
            experiments.append((accel, scene, width, height, 4, 64))
    
    with tqdm(total=len(experiments), desc="Phase 2", unit="test",
              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
        for accel, scene, w, h, leaf, treelet in experiments:
            if run_experiment(accel, scene, w, h, leaf, treelet, pbar):
                success_count += 1
            pbar.update(1)
            time.sleep(1)
    
    print(f"\n✓ Phase 2 complete: {success_count}/{len(experiments)} successful\n")
    return success_count, len(experiments)

def run_parameter_tuning():
    """Test different BVH parameters"""
    print("="*70)
    print("PHASE 3: PARAMETER TUNING")
    print("="*70)
    
    scene = SCENES[0]
    width, height = 1920, 1080
    
    success_count = 0
    experiments = []
    
    # Test leaf sizes for BVH
    for leaf in BVH_LEAF_SIZES:
        experiments.append(('bvh', scene, width, height, leaf, 64))
    
    # Test HLBVH treelet sizes
    for treelet in HLBVH_TREELET_SIZES:
        experiments.append(('hlbvh', scene, width, height, 4, treelet))
    
    with tqdm(total=len(experiments), desc="Phase 3", unit="test",
              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
        for accel, scene, w, h, leaf, treelet in experiments:
            if run_experiment(accel, scene, w, h, leaf, treelet, pbar):
                success_count += 1
            pbar.update(1)
            time.sleep(1)
    
    print(f"\n✓ Phase 3 complete: {success_count}/{len(experiments)} successful\n")
    return success_count, len(experiments)

def run_scene_complexity():
    """Test different scene complexities"""
    print("="*70)
    print("PHASE 4: SCENE COMPLEXITY")
    print("="*70)
    
    width, height = 1920, 1080
    methods = ['bvh', 'gpu_bvh', 'lbvh', 'gpu_lbvh']
    
    success_count = 0
    experiments = []
    
    for scene in SCENES:
        for accel in methods:
            experiments.append((accel, scene, width, height, 4, 64))
    
    with tqdm(total=len(experiments), desc="Phase 4", unit="test",
              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
        for accel, scene, w, h, leaf, treelet in experiments:
            if run_experiment(accel, scene, w, h, leaf, treelet, pbar):
                success_count += 1
            pbar.update(1)
            time.sleep(1)
    
    print(f"\n✓ Phase 4 complete: {success_count}/{len(experiments)} successful\n")
    return success_count, len(experiments)

def main():
    """Run complete benchmark suite"""
    print("\n" + "="*70)
    print("RAY TRACER BENCHMARK SUITE")
    print("="*70)
    
    # Check for tqdm
    try:
        import tqdm
    except ImportError:
        print("⚠ Installing tqdm for progress bars...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tqdm"])
        print("✓ tqdm installed\n")
    
    # Find executable
    exe_path = None
    for path in ALTERNATE_PATHS:
        if Path(path).exists():
            exe_path = path
            break
    
    if exe_path is None:
        print(f"❌ ERROR: Could not find rendering_intro.exe!")
        print("Searched in:")
        for path in ALTERNATE_PATHS:
            print(f"  - {path}")
        print("\nMake sure you've built the project first.")
        sys.exit(1)
    
    # Update global EXECUTABLE path
    global EXECUTABLE
    EXECUTABLE = exe_path
    print(f"✓ Found executable: {EXECUTABLE}")
    
    # Backup existing results
    if Path(RESULTS_CSV).exists():
        backup_name = f"results_backup_{int(time.time())}.csv"
        Path(RESULTS_CSV).rename(backup_name)
        print(f"✓ Backed up existing results to {backup_name}\n")
    
    start_time = time.time()
    
    total_success = 0
    total_tests = 0
    
    # Run all phases with overall progress
    phases = [
        ("Method Comparison", run_basic_comparison),
        ("Resolution Scaling", run_resolution_scaling),
        ("Parameter Tuning", run_parameter_tuning),
        ("Scene Complexity", run_scene_complexity)
    ]
    
    print("Starting benchmark suite with 4 phases...\n")
    
    for phase_name, phase_func in phases:
        s, t = phase_func()
        total_success += s
        total_tests += t
    
    # Summary
    elapsed = time.time() - start_time
    print("="*70)
    print("BENCHMARK COMPLETE")
    print("="*70)
    print(f"Total tests:    {total_tests}")
    print(f"Successful:     {total_success} ✓")
    print(f"Failed:         {total_tests - total_success}")
    print(f"Success rate:   {100*total_success/total_tests:.1f}%")
    print(f"Total time:     {elapsed/60:.1f} minutes")
    print(f"\nResults saved to: {RESULTS_CSV}")
    print("\nNext steps:")
    print("  1. Run: python plot_results.py")
    print("  2. Check plots/ directory for visualizations")
    print("  3. Review summary_stats.txt")
    print("="*70)

if __name__ == '__main__':
    main()