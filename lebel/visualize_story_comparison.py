import os
import json
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats
from typing import Dict, List, Tuple, Optional
from encoding.assembly.assembly_loader import load_assembly

# Import LITCoder's built-in plotting utilities
try:
    from encoding.plotting.plotting_utils import BrainPlotter
    LITCODER_PLOTTING_AVAILABLE = True
except (ImportError, TypeError, AttributeError) as e:
    print(f"Warning: LITCoder plotting not available due to: {type(e).__name__}")
    print("Falling back to simple visualizations.")
    LITCODER_PLOTTING_AVAILABLE = False
    BrainPlotter = None

plt.style.use('default')
plt.rcParams['image.cmap'] = 'RdBu_r'

def ttest_ind(a: np.ndarray, b: np.ndarray, axis: int = 0, equal_var: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Independent samples t-test
    
    Args:
        a: First sample array
        b: Second sample array
        axis: Axis along which to compute the test
        equal_var: If True, use pooled variance (Welch's t-test if False)
        
    Returns:
        Tuple of (t_statistics, p_values)
    """
    return scipy.stats.ttest_ind(a, b, axis=axis, equal_var=equal_var)

def false_discovery_control(p_values: np.ndarray, method: str = 'bh') -> np.ndarray:
    """
    Benjamini-Hochberg FDR correction
    
    Args:
        p_values: Array of p-values
        method: Correction method ('bh' for Benjamini-Hochberg) - unused, scipy uses BH by default
        
    Returns:
        Adjusted p-values
    """
    adjusted = scipy.stats.false_discovery_control(p_values.flatten())
    return adjusted.reshape(p_values.shape)

def load_lebel_assembly(assembly_path: str):
    print(f"Loading assembly from {assembly_path}...")
    assembly = load_assembly(assembly_path)
    
    print(f"Assembly loaded successfully!")
    print(f"  Total presentations: {assembly.shape[0]}")
    print(f"  Number of voxels/vertices: {assembly.shape[1]}")
    print(f"  Stories: {assembly.stories}")
    
    return assembly

def extract_story_brain_data(assembly, story_name: str) -> Optional[np.ndarray]:
    """
    Extract brain activation data for a specific story.

    Returns:
        Brain data array (n_TRs x n_voxels) or None if story not found
    """
    if story_name not in assembly.stories:
        print(f"Warning: Story '{story_name}' not found in assembly")
        print(f"Available stories: {assembly.stories}")
        return None
    
    story_data = assembly.story_data[story_name]
    brain_data = story_data.brain_data
    
    print(f"\nExtracted data for story '{story_name}':")
    print(f"  Brain data shape: {brain_data.shape}")
    print(f"  Number of TRs: {brain_data.shape[0]}")
    print(f"  Number of voxels: {brain_data.shape[1]}")
    
    return brain_data

def compute_story_average(brain_data: np.ndarray) -> np.ndarray:
    """
    Compute average brain activation across all TRs for a story.
    
    Args:
        brain_data: Brain data array (n_TRs x n_voxels)
        
    Returns:
        Average activation vector (n_voxels,)
    """
    return np.mean(brain_data, axis=0)

def perform_one_vs_all_comparison(target_story_data: np.ndarray,
                                 other_stories_data: np.ndarray,
                                 alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform one-vs-all statistical comparison between target story and all other stories.
    
    Args:
        target_story_data: Brain data for target story (n_TRs x n_voxels)
        other_stories_data: Brain data for other stories (n_TRs x n_voxels)
        alpha: Significance threshold
        
    Returns:
        Tuple of (t_values, p_values, cohens_d, significance_mask)
    """
    print(f"\nPerforming one-vs-all comparison...")
    print(f"Target story: {target_story_data.shape[0]} TRs, {target_story_data.shape[1]} voxels")
    print(f"Other stories: {other_stories_data.shape[0]} TRs, {other_stories_data.shape[1]} voxels")
    
    # Perform t-test
    t_values, p_values = ttest_ind(target_story_data, other_stories_data,
                                   axis=0, equal_var=False)
    
    # Compute Cohen's d effect size
    n1, n2 = target_story_data.shape[0], other_stories_data.shape[0]
    pooled_std = np.sqrt(((n1 - 1) * np.var(target_story_data, axis=0) + 
                         (n2 - 1) * np.var(other_stories_data, axis=0)) / (n1 + n2 - 2))
    cohens_d = (np.mean(target_story_data, axis=0) - np.mean(other_stories_data, axis=0)) / pooled_std
    
    # Apply FDR correction
    adjusted_p_values = false_discovery_control(p_values)
    
    # Create significance mask
    significance_mask = (adjusted_p_values < alpha).astype(float)
    significance_mask[np.isnan(t_values)] = np.nan
    
    # Print statistics
    n_significant = np.sum(~np.isnan(significance_mask) & (significance_mask == 1))
    print(f"Significant voxels: {n_significant} / {len(t_values)} ({100 * n_significant / len(t_values):.2f}%)")
    print(f"Mean |t|: {np.nanmean(np.abs(t_values)):.3f}")
    print(f"Mean |Cohen's d|: {np.nanmean(np.abs(cohens_d)):.3f}")
    
    return t_values, p_values, cohens_d, significance_mask

def create_brain_activation_heatmap(data: np.ndarray, title: str, output_file: str,
                                  assembly=None, figsize: Tuple[int, int] = (16, 12)):
    """
    Create a brain activation map using LITCoder's BrainPlotter.
    
    Args:
        data: 1D array of vertex/voxel activations (n_vertices,)
        title: Title for the plot
        output_file: Output file path
        assembly: Assembly object (for spatial information)
        figsize: Figure size
    """
    if not LITCODER_PLOTTING_AVAILABLE:
        print(f"Warning: LITCoder plotting not available. Skipping {output_file}")
        return
    
    try:
        # LITCoder expects 20484 vertices (2 * 10242 for fsaverage5)
        # Check if data matches expected length
        expected_length = 2 * 10242  # fsaverage5 has 10242 vertices per hemisphere
        
        if len(data) != expected_length:
            print(f"Warning: Data length {len(data)} doesn't match expected {expected_length}")
            print("Padding or truncating data to match fsaverage5 surface...")
            if len(data) < expected_length:
                # Pad with zeros
                padded_data = np.zeros(expected_length)
                padded_data[:len(data)] = data
                data = padded_data
            else:
                # Truncate
                data = data[:expected_length]
        
        significant_mask = np.ones(len(data), dtype=bool)
        
        # Use LITCoder's BrainPlotter to create the visualization
        fig = BrainPlotter.plot_surface_correlations(
            correlations=data,
            significant_mask=significant_mask,
            title=title,
            only_significant=False,  # Show all data, not just significant
            is_volume=False
        )
        
        if fig is not None:
            fig.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved brain activation map to {output_file}")
        else:
            print(f"Warning: BrainPlotter returned None for {output_file}")
            # Fallback
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(data[:1000])
            ax.set_title(f"{title} (fallback)")
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
        
    except Exception as e:
        print(f"Error creating brain surface plot: {e}")
        import traceback
        traceback.print_exc()
        print("Falling back to simple visualization...")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(data[:1000])
        ax.set_title(f"{title} (first 1000 vertices - fallback)")
        ax.set_xlabel('Vertex Index')
        ax.set_ylabel('Activation')
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved fallback visualization to {output_file}")

def create_statistical_map(t_values: np.ndarray, mask: np.ndarray, title: str,
                          output_file: str, assembly=None, figsize: Tuple[int, int] = (16, 12)):
    """
    Create a statistical map showing significant voxels using LITCoder's BrainPlotter.
    
    Args:
        t_values: T-statistics
        mask: Significance mask
        title: Title for the plot
        output_file: Output file path
        assembly: Assembly object (for spatial information)
        figsize: Figure size
    """
    if not LITCODER_PLOTTING_AVAILABLE:
        print(f"Warning: LITCoder plotting not available. Skipping {output_file}")
        return
    
    try:
        # LITCoder expects 20484 vertices (2 * 10242 for fsaverage5)
        expected_length = 2 * 10242
        
        # Ensure data matches expected length
        if len(t_values) != expected_length:
            if len(t_values) < expected_length:
                padded_t = np.zeros(expected_length)
                padded_t[:len(t_values)] = t_values
                t_values = padded_t
                padded_mask = np.zeros(expected_length, dtype=bool)
                padded_mask[:len(mask)] = mask.astype(bool)
                mask = padded_mask
            else:
                t_values = t_values[:expected_length]
                mask = mask[:expected_length]
        
        significant_mask = mask.astype(bool)
        
        # Create visualization showing significant t-values
        # Use only_significant=True to highlight significant regions
        fig = BrainPlotter.plot_surface_correlations(
            correlations=t_values,
            significant_mask=significant_mask,
            title=title,
            only_significant=False,  # Show all, but mask will be used for highlighting
            is_volume=False
        )
        
        if fig is not None:
            fig.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved statistical map to {output_file}")
        else:
            print(f"Warning: BrainPlotter returned None for {output_file}")
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            ax1.plot(t_values[:1000])
            ax1.set_title('T-values (first 1000 vertices)')
            thresholded = t_values.copy()
            thresholded[~significant_mask] = 0
            ax2.plot(thresholded[:1000])
            ax2.set_title('Significant T-values (first 1000 vertices)')
            plt.suptitle(title)
            plt.tight_layout()
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
        
    except Exception as e:
        print(f"Error creating statistical surface plot: {e}")
        import traceback
        traceback.print_exc()
        print("Falling back to simple visualization...")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.plot(t_values[:1000])
        ax1.set_title('T-values (first 1000 vertices)')
        thresholded = t_values.copy()
        thresholded[mask != 1] = 0
        ax2.plot(thresholded[:1000])
        ax2.set_title('Significant T-values (first 1000 vertices)')
        plt.suptitle(title)
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved fallback visualization to {output_file}")

def create_temporal_dynamics_plot(target_data: np.ndarray, other_data: np.ndarray,
                                 output_file: str, figsize: Tuple[int, int] = (14, 6)):
    """
    Create temporal dynamics plot showing average responses over time.
    
    Args:
        target_data: Target story brain data (n_TRs x n_voxels)
        other_data: Other stories brain data (n_TRs x n_voxels)
        output_file: Output file path
        figsize: Figure size
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Mean activation across voxels over time
    target_mean = np.mean(target_data, axis=1)
    other_mean = np.mean(other_data, axis=1)
    
    # Create time axis (assuming TR = 2s, adjust if needed)
    time_axis_target = np.arange(len(target_mean)) * 2.0
    time_axis_other = np.arange(len(other_mean)) * 2.0
    
    ax1.plot(time_axis_target, target_mean, label='alternateithicatom', 
            linewidth=2, color='#2E86AB')
    ax1.plot(time_axis_other, other_mean, label='All other stories', 
            linewidth=2, color='#A23B72', alpha=0.7)
    ax1.set_xlabel('Time (seconds)', fontsize=12)
    ax1.set_ylabel('Mean Activation (across voxels)', fontsize=12)
    ax1.set_title('Temporal Dynamics: Mean Activation', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Standard deviation across voxels over time
    target_std = np.std(target_data, axis=1)
    other_std = np.std(other_data, axis=1)
    
    ax2.plot(time_axis_target, target_std, label='alternateithicatom', 
            linewidth=2, color='#2E86AB')
    ax2.plot(time_axis_other, other_std, label='All other stories', 
            linewidth=2, color='#A23B72', alpha=0.7)
    ax2.set_xlabel('Time (seconds)', fontsize=12)
    ax2.set_ylabel('Std Dev (across voxels)', fontsize=12)
    ax2.set_title('Temporal Dynamics: Variability', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved temporal dynamics plot to {output_file}")

def create_comparison_summary(target_story: str, other_stories: List[str],
                            t_values: np.ndarray, p_values: np.ndarray,
                            cohens_d: np.ndarray, mask: np.ndarray,
                            output_file: str, figsize: Tuple[int, int] = (14, 10)):
    """
    Create a comprehensive summary visualization.
    
    Args:
        target_story: Name of target story
        other_stories: List of other story names
        t_values: T-statistics
        p_values: P-values
        cohens_d: Cohen's d values
        mask: Significance mask
        output_file: Output file path
        figsize: Figure size
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
    
    # Distribution of t-values
    ax1.hist(t_values[~np.isnan(t_values)], bins=50, color='skyblue', alpha=0.7, edgecolor='black')
    ax1.axvline(0, color='red', linestyle='--', linewidth=2, label='No difference')
    ax1.set_xlabel('T-value', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Distribution of T-values', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Distribution of Cohen's d
    ax2.hist(cohens_d[~np.isnan(cohens_d)], bins=50, color='lightcoral', alpha=0.7, edgecolor='black')
    ax2.axvline(0, color='red', linestyle='--', linewidth=2, label='No difference')
    ax2.set_xlabel("Cohen's d", fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title("Distribution of Effect Sizes (Cohen's d)", fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # P-value distribution
    valid_p = p_values[~np.isnan(p_values)]
    ax3.hist(valid_p, bins=50, color='lightgreen', alpha=0.7, edgecolor='black')
    ax3.axvline(0.05, color='red', linestyle='--', linewidth=2, label='α = 0.05')
    ax3.set_xlabel('P-value', fontsize=12)
    ax3.set_ylabel('Frequency', fontsize=12)
    ax3.set_title('Distribution of P-values', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Summary statistics
    n_significant = np.sum(~np.isnan(mask) & (mask == 1))
    n_voxels = len(t_values)
    
    stats_text = f"""
    Target Story: {target_story}
    Other Stories: {len(other_stories)} stories
    
    Total Voxels: {n_voxels:,}
    Significant Voxels: {n_significant:,} ({100*n_significant/n_voxels:.2f}%)
    
    Mean |T-value|: {np.nanmean(np.abs(t_values)):.3f}
    Max |T-value|: {np.nanmax(np.abs(t_values[~np.isnan(t_values)])):.3f}
    
    Mean |Cohen's d|: {np.nanmean(np.abs(cohens_d)):.3f}
    Max |Cohen's d|: {np.nanmax(np.abs(cohens_d[~np.isnan(cohens_d)])):.3f}
    """
    
    ax4.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
            verticalalignment='center', transform=ax4.transAxes)
    ax4.set_title('Summary Statistics', fontsize=14, fontweight='bold')
    ax4.axis('off')
    
    plt.suptitle(f'Brain Activation Comparison: {target_story} vs All Other Stories',
                fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved comparison summary to {output_file}")

def visualize_story_comparison(target_story_name: str, assembly_path: str,
                              output_dir: str, alpha: float = 0.05):
    """
    Main function to visualize brain activation comparison for a target story.
    
    Args:
        target_story_name: Name of the target story (e.g., 'alternateithicatom')
        assembly_path: Path to the LITCoder assembly file
        output_dir: Directory to save visualizations
        alpha: Significance threshold
    """
    print(f"\n{'='*80}")
    print(f"VISUALIZING BRAIN ACTIVATION: {target_story_name} vs ALL OTHER STORIES")
    print(f"{'='*80}\n")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load assembly
    assembly = load_lebel_assembly(assembly_path)
    
    # Extract target story data
    target_data = extract_story_brain_data(assembly, target_story_name)
    if target_data is None:
        print(f"Error: Could not extract data for story '{target_story_name}'")
        return
    
    # Extract data for all other stories
    other_stories = [s for s in assembly.stories if s != target_story_name]
    print(f"\nExtracting data for {len(other_stories)} other stories...")
    
    other_stories_data = []
    for story in other_stories:
        story_data = extract_story_brain_data(assembly, story)
        if story_data is not None:
            other_stories_data.append(story_data)
    
    if not other_stories_data:
        print("Error: No data found for other stories")
        return
    
    other_data = np.vstack(other_stories_data)
    print(f"\nCombined other stories data: {other_data.shape}")
    
    t_values, p_values, cohens_d, significance_mask = perform_one_vs_all_comparison(
        target_data, other_data, alpha
    )
    
    np.save(os.path.join(output_dir, 't_values.npy'), t_values)
    np.save(os.path.join(output_dir, 'p_values.npy'), p_values)
    np.save(os.path.join(output_dir, 'cohens_d.npy'), cohens_d)
    np.save(os.path.join(output_dir, 'significance_mask.npy'), significance_mask)
    
    target_avg = compute_story_average(target_data)
    other_avg = compute_story_average(other_data)
    
    print("\n" + "="*80)
    print("CREATING VISUALIZATIONS")
    print("="*80)
    
    # Brain activation heatmaps
    create_brain_activation_heatmap(
        target_avg,
        f'Average Brain Activation: {target_story_name}',
        os.path.join(output_dir, f'{target_story_name}_average_activation.png'),
        assembly=assembly
    )
    
    create_brain_activation_heatmap(
        other_avg,
        'Average Brain Activation: All Other Stories',
        os.path.join(output_dir, 'other_stories_average_activation.png'),
        assembly=assembly
    )
    
    # Difference map
    difference_map = target_avg - other_avg
    create_brain_activation_heatmap(
        difference_map,
        f'Difference Map: {target_story_name} - Other Stories',
        os.path.join(output_dir, f'{target_story_name}_difference_map.png'),
        assembly=assembly
    )
    
    # Statistical maps
    create_statistical_map(
        t_values, significance_mask,
        f'Statistical Comparison: {target_story_name} vs All Other Stories',
        os.path.join(output_dir, f'{target_story_name}_statistical_map.png'),
        assembly=assembly
    )
    
    # Temporal dynamics
    create_temporal_dynamics_plot(
        target_data, other_data,
        os.path.join(output_dir, f'{target_story_name}_temporal_dynamics.png')
    )
    
    # Summary visualization
    create_comparison_summary(
        target_story_name, other_stories,
        t_values, p_values, cohens_d, significance_mask,
        os.path.join(output_dir, f'{target_story_name}_comparison_summary.png')
    )
    
    summary_stats = {
        "target_story": target_story_name,
        "other_stories": other_stories,
        "n_target_TRs": int(target_data.shape[0]),
        "n_other_TRs": int(other_data.shape[0]),
        "n_voxels": int(target_data.shape[1]),
        "n_significant_voxels": int(np.sum(~np.isnan(significance_mask) & (significance_mask == 1))),
        "significance_rate": float(np.sum(~np.isnan(significance_mask) & (significance_mask == 1)) / len(significance_mask)),
        "mean_abs_t": float(np.nanmean(np.abs(t_values))),
        "max_abs_t": float(np.nanmax(np.abs(t_values[~np.isnan(t_values)]))),
        "mean_abs_cohens_d": float(np.nanmean(np.abs(cohens_d))),
        "max_abs_cohens_d": float(np.nanmax(np.abs(cohens_d[~np.isnan(cohens_d)]))),
        "alpha": alpha
    }
    
    summary_file = os.path.join(output_dir, f'{target_story_name}_summary_stats.json')
    with open(summary_file, 'w') as f:
        json.dump(summary_stats, f, indent=2)
    
    print(f"\nSaved summary statistics to {summary_file}")
    
    print(f"\n{'='*80}")
    print("VISUALIZATION COMPLETE")
    print(f"{'='*80}")
    print(f"All visualizations saved to: {output_dir}")
    print(f"\nGenerated files:")
    print(f"  - {target_story_name}_average_activation.png")
    print(f"  - other_stories_average_activation.png")
    print(f"  - {target_story_name}_difference_map.png")
    print(f"  - {target_story_name}_statistical_map.png")
    print(f"  - {target_story_name}_temporal_dynamics.png")
    print(f"  - {target_story_name}_comparison_summary.png")
    print(f"  - {target_story_name}_summary_stats.json")
    print(f"  - t_values.npy, p_values.npy, cohens_d.npy, significance_mask.npy")

def main():
    target_story = "alternateithicatom"
    assembly_path = "/mnt/upschrimpf2/scratch/lmarinov/topo-explore/lebel/assembly_lebel_uts03.pkl"
    output_dir = "/mnt/upschrimpf2/scratch/lmarinov/topo-explore/lebel/story_comparison_visualizations"
    alpha = 0.05
    
    visualize_story_comparison(
        target_story_name=target_story,
        assembly_path=assembly_path,
        output_dir=output_dir,
        alpha=alpha
    )

if __name__ == "__main__":
    main()