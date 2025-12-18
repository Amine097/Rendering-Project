import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.figsize'] = (12, 7)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

def load_results(csv_path='results.csv'):
    """Load and preprocess results CSV"""
    df = pd.read_csv(csv_path)
    
    # Clean up column names (remove spaces)
    df.columns = df.columns.str.strip()
    
    # Ensure proper data types
    if 'accel' in df.columns:
        df['accel'] = df['accel'].astype(str)
    if 'scene' in df.columns:
        df['scene'] = df['scene'].astype(str)
    
    # Calculate total time
    if 'build_ms' in df.columns and 'render_ms' in df.columns:
        df['total_ms'] = df['build_ms'] + df['render_ms']
    
    # Calculate combined cost
    if 'combined_cost' not in df.columns:
        if 'avg_tri_tests' in df.columns and 'avg_node_tests' in df.columns:
            alpha = df.get('alpha', 1.0)
            if isinstance(alpha, pd.Series):
                alpha = alpha.fillna(1.0)
            df['combined_cost'] = df['avg_tri_tests'] + alpha * df['avg_node_tests']
    
    return df

def plot_render_time_comparison(df, output_dir='plots'):
    """Compare render times across acceleration structures"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # Get unique resolutions and methods
    resolutions = df['width'].astype(str) + 'x' + df['height'].astype(str)
    df['resolution'] = resolutions
    
    # Filter to one scene for clarity
    scene = df['scene'].value_counts().index[0]
    df_scene = df[df['scene'] == scene].copy()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Render time by method (at highest resolution)
    max_res = df_scene.groupby('resolution')['width'].first().idxmax()
    df_res = df_scene[df_scene['resolution'] == max_res]
    
    methods = df_res.sort_values('render_ms')['accel'].values
    render_times = df_res.sort_values('render_ms')['render_ms'].values
    
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(methods)))
    bars = ax1.barh(methods, render_times, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_xlabel('Render Time (ms)', fontsize=13, fontweight='bold')
    ax1.set_title(f'Render Performance Comparison\n{scene} @ {max_res}', 
                  fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, render_times)):
        ax1.text(val + max(render_times)*0.02, i, f'{val:.1f}ms', 
                va='center', fontsize=10, fontweight='bold')
    
    # Plot 2: GPU Speedup
    if 'gpu_bvh' in df_res['accel'].values and 'bvh' in df_res['accel'].values:
        cpu_time = df_res[df_res['accel'] == 'bvh']['render_ms'].values[0]
        gpu_time = df_res[df_res['accel'] == 'gpu_bvh']['render_ms'].values[0]
        speedup = cpu_time / gpu_time
        
        methods_gpu = ['CPU BVH', 'GPU BVH']
        times_gpu = [cpu_time, gpu_time]
        colors_gpu = ['steelblue', 'coral']
        
        bars2 = ax2.bar(methods_gpu, times_gpu, color=colors_gpu, 
                       edgecolor='black', linewidth=1.5, width=0.6)
        ax2.set_ylabel('Render Time (ms)', fontsize=13, fontweight='bold')
        ax2.set_title(f'CPU vs GPU Performance\nSpeedup: {speedup:.1f}×', 
                     fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        for bar, val in zip(bars2, times_gpu):
            ax2.text(bar.get_x() + bar.get_width()/2, val + max(times_gpu)*0.05,
                    f'{val:.1f}ms', ha='center', va='bottom', 
                    fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/render_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir}/render_comparison.png")
    plt.close()

def plot_resolution_scaling(df, output_dir='plots'):
    """Show how render time scales with resolution"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # Focus on key methods
    key_methods = ['bvh', 'lbvh', 'hlbvh', 'gpu_bvh', 'gpu_lbvh']
    df_filtered = df[df['accel'].isin(key_methods)].copy()
    
    # Calculate pixel count
    df_filtered['pixels'] = df_filtered['width'] * df_filtered['height'] / 1e6
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    method_styles = {
        'bvh': {'marker': 'o', 'color': 'steelblue', 'label': 'CPU BVH (SAH)'},
        'lbvh': {'marker': 's', 'color': 'green', 'label': 'CPU LBVH'},
        'hlbvh': {'marker': '^', 'color': 'purple', 'label': 'CPU HLBVH'},
        'gpu_bvh': {'marker': 'D', 'color': 'coral', 'label': 'GPU BVH'},
        'gpu_lbvh': {'marker': '*', 'color': 'red', 'label': 'GPU LBVH', 'markersize': 12}
    }
    
    for method in key_methods:
        df_method = df_filtered[df_filtered['accel'] == method].sort_values('pixels')
        if len(df_method) > 0:
            style = method_styles.get(method, {})
            ax.plot(df_method['pixels'], df_method['render_ms'], 
                   marker=style.get('marker', 'o'),
                   color=style.get('color', 'gray'),
                   label=style.get('label', method),
                   linewidth=2.5,
                   markersize=style.get('markersize', 10))
    
    ax.set_xlabel('Number of Pixels (Millions)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Render Time (ms)', fontsize=13, fontweight='bold')
    ax.set_title('Render Time Scaling with Resolution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/resolution_scaling.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir}/resolution_scaling.png")
    plt.close()

def plot_build_vs_render(df, output_dir='plots'):
    """Show build time vs render time tradeoff"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # Get one resolution for fair comparison
    df_filtered = df[df['width'] == df['width'].mode()[0]].copy()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    methods = df_filtered['accel'].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(methods)))
    
    for method, color in zip(methods, colors):
        df_method = df_filtered[df_filtered['accel'] == method]
        
        build = df_method['build_ms'].mean()
        render = df_method['render_ms'].mean()
        
        ax.scatter(build, render, s=300, alpha=0.7, 
                  color=color, edgecolor='black', linewidth=2,
                  label=method)
        
        # Add labels
        ax.annotate(method, (build, render), 
                   xytext=(10, 10), textcoords='offset points',
                   fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.3))
    
    ax.set_xlabel('Build Time (ms)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Render Time (ms)', fontsize=13, fontweight='bold')
    ax.set_title('Build Time vs Render Time Trade-off', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=10, loc='best')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/build_vs_render.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir}/build_vs_render.png")
    plt.close()

def plot_traversal_statistics(df, output_dir='plots'):
    """Compare traversal efficiency"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # Filter methods with traversal stats
    df_stats = df[df['avg_node_tests'] > 0].copy()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Group by method
    grouped = df_stats.groupby('accel').agg({
        'avg_tri_tests': 'mean',
        'avg_node_tests': 'mean'
    }).sort_values('avg_tri_tests')
    
    # Plot 1: Triangle tests
    bars1 = ax1.barh(grouped.index, grouped['avg_tri_tests'], 
                     color='lightcoral', edgecolor='black', linewidth=1.5)
    ax1.set_xlabel('Avg Triangle Tests per Ray', fontsize=13, fontweight='bold')
    ax1.set_title('Triangle Test Efficiency', fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    for i, (bar, val) in enumerate(zip(bars1, grouped['avg_tri_tests'])):
        ax1.text(val + grouped['avg_tri_tests'].max()*0.02, i, 
                f'{val:.2f}', va='center', fontsize=10, fontweight='bold')
    
    # Plot 2: Node tests
    bars2 = ax2.barh(grouped.index, grouped['avg_node_tests'],
                     color='skyblue', edgecolor='black', linewidth=1.5)
    ax2.set_xlabel('Avg Node Tests per Ray', fontsize=13, fontweight='bold')
    ax2.set_title('BVH Traversal Depth', fontsize=14, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    for i, (bar, val) in enumerate(zip(bars2, grouped['avg_node_tests'])):
        ax2.text(val + grouped['avg_node_tests'].max()*0.02, i,
                f'{val:.1f}', va='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/traversal_stats.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir}/traversal_stats.png")
    plt.close()

def plot_gpu_speedup_table(df, output_dir='plots'):
    """Create a detailed speedup comparison table"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # Compare CPU vs GPU methods
    resolutions = df[['width', 'height']].drop_duplicates()
    
    speedup_data = []
    for _, res in resolutions.iterrows():
        w, h = res['width'], res['height']
        df_res = df[(df['width'] == w) & (df['height'] == h)]
        
        # CPU BVH vs GPU BVH
        if 'bvh' in df_res['accel'].values and 'gpu_bvh' in df_res['accel'].values:
            cpu_time = df_res[df_res['accel'] == 'bvh']['render_ms'].values[0]
            gpu_time = df_res[df_res['accel'] == 'gpu_bvh']['render_ms'].values[0]
            speedup_data.append({
                'Resolution': f'{w}×{h}',
                'Pixels': f'{w*h/1e6:.2f}M',
                'CPU (ms)': f'{cpu_time:.1f}',
                'GPU (ms)': f'{gpu_time:.1f}',
                'Speedup': f'{cpu_time/gpu_time:.1f}×'
            })
    
    if speedup_data:
        df_speedup = pd.DataFrame(speedup_data)
        
        fig, ax = plt.subplots(figsize=(10, len(speedup_data)*0.8 + 2))
        ax.axis('tight')
        ax.axis('off')
        
        table = ax.table(cellText=df_speedup.values,
                        colLabels=df_speedup.columns,
                        cellLoc='center',
                        loc='center',
                        colWidths=[0.2, 0.15, 0.2, 0.2, 0.2])
        
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2)
        
        # Style header
        for i in range(len(df_speedup.columns)):
            table[(0, i)].set_facecolor('#4472C4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Color speedup column
        for i in range(1, len(speedup_data) + 1):
            speedup_val = float(speedup_data[i-1]['Speedup'].replace('×', ''))
            if speedup_val > 50:
                color = '#90EE90'  # Light green
            elif speedup_val > 10:
                color = '#FFFFE0'  # Light yellow
            else:
                color = '#FFB6C1'  # Light red
            table[(i, 4)].set_facecolor(color)
        
        plt.title('GPU Speedup Analysis', fontsize=14, fontweight='bold', pad=20)
        plt.savefig(f'{output_dir}/gpu_speedup_table.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {output_dir}/gpu_speedup_table.png")
        plt.close()

def generate_summary_statistics(df, output_path='summary_stats.txt'):
    """Generate text summary of key statistics"""
    with open(output_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("RAY TRACING ACCELERATION STRUCTURE PERFORMANCE SUMMARY\n")
        f.write("=" * 70 + "\n\n")
        
        # Overall stats
        f.write("OVERALL STATISTICS:\n")
        f.write("-" * 70 + "\n")
        f.write(f"Total experiments: {len(df)}\n")
        f.write(f"Acceleration methods tested: {df['accel'].nunique()}\n")
        f.write(f"Scenes tested: {df['scene'].nunique()}\n")
        f.write(f"Resolution range: {df['width'].min()}×{df['height'].min()} to "
                f"{df['width'].max()}×{df['height'].max()}\n\n")
        
        # Best performers
        f.write("BEST PERFORMERS:\n")
        f.write("-" * 70 + "\n")
        
        fastest_build = df.loc[df['build_ms'].idxmin()]
        f.write(f"Fastest build: {fastest_build['accel']} "
                f"({fastest_build['build_ms']:.1f}ms)\n")
        
        fastest_render = df.loc[df['render_ms'].idxmin()]
        f.write(f"Fastest render: {fastest_render['accel']} "
                f"({fastest_render['render_ms']:.1f}ms)\n")
        
        most_efficient = df.loc[df['avg_tri_tests'].idxmin()]
        f.write(f"Most efficient traversal: {most_efficient['accel']} "
                f"({most_efficient['avg_tri_tests']:.2f} tri tests/ray)\n\n")
        
        # Method comparison
        f.write("METHOD COMPARISON (Average across all tests):\n")
        f.write("-" * 70 + "\n")
        summary = df.groupby('accel').agg({
            'build_ms': 'mean',
            'render_ms': 'mean',
            'avg_tri_tests': 'mean',
            'avg_node_tests': 'mean'
        }).round(2)
        f.write(summary.to_string())
        f.write("\n\n")
        
        # GPU speedup analysis
        if 'bvh' in df['accel'].values and 'gpu_bvh' in df['accel'].values:
            f.write("GPU SPEEDUP ANALYSIS:\n")
            f.write("-" * 70 + "\n")
            
            for res in df[['width', 'height']].drop_duplicates().values:
                w, h = res
                df_res = df[(df['width'] == w) & (df['height'] == h)]
                
                if 'bvh' in df_res['accel'].values and 'gpu_bvh' in df_res['accel'].values:
                    cpu = df_res[df_res['accel'] == 'bvh']['render_ms'].values[0]
                    gpu = df_res[df_res['accel'] == 'gpu_bvh']['render_ms'].values[0]
                    speedup = cpu / gpu
                    f.write(f"{w}×{h}: {speedup:.1f}× speedup "
                           f"(CPU: {cpu:.1f}ms, GPU: {gpu:.1f}ms)\n")
        
        f.write("\n" + "=" * 70 + "\n")
    
    print(f"Saved: {output_path}")

def main():
    """Generate all plots and analysis"""
    print("Loading results...")
    
    try:
        df = load_results('results.csv')
    except FileNotFoundError:
        print("❌ Error: results.csv not found!")
        print("Make sure you've run benchmarks first: python run_benchmarks.py")
        return
    except Exception as e:
        print(f"❌ Error loading results: {e}")
        return
    
    if df.empty:
        print("❌ No data in results.csv")
        return
    
    print(f"Loaded {len(df)} experiments")
    
    # Safe printing of methods
    if 'accel' in df.columns:
        methods = [str(m) for m in df['accel'].unique()]
        print(f"Methods: {', '.join(methods)}")
    
    print("\nGenerating plots...")
    
    try:
        plot_render_time_comparison(df)
    except Exception as e:
        print(f"⚠ Warning: Could not generate render comparison plot: {e}")
    
    try:
        plot_resolution_scaling(df)
    except Exception as e:
        print(f"⚠ Warning: Could not generate resolution scaling plot: {e}")
    
    try:
        plot_build_vs_render(df)
    except Exception as e:
        print(f"⚠ Warning: Could not generate build vs render plot: {e}")
    
    try:
        plot_traversal_statistics(df)
    except Exception as e:
        print(f"⚠ Warning: Could not generate traversal stats plot: {e}")
    
    try:
        plot_gpu_speedup_table(df)
    except Exception as e:
        print(f"⚠ Warning: Could not generate GPU speedup table: {e}")
    
    print("\nGenerating summary statistics...")
    try:
        generate_summary_statistics(df)
    except Exception as e:
        print(f"⚠ Warning: Could not generate summary: {e}")
    
    print("\n✓ Analysis complete!")
    print("Check the 'plots/' directory for output")

if __name__ == '__main__':
    main()