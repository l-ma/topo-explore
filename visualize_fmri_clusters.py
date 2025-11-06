#!/usr/bin/env python3
"""
Visualization Module for fMRI Cluster Analysis

This module generates comprehensive visualizations including brain activation maps,
one-vs-all contrast maps, temporal dynamics plots, and comparison matrices.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import glob
from scipy import ndimage
from scipy.stats import zscore

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

def load_cluster_data(cluster_id: int, data_dir: str) -> Optional[np.ndarray]:
    """Load average response data for a cluster."""
    avg_response_file = os.path.join(data_dir, f"cluster_{cluster_id}_average_response.npy")
    if os.path.exists(avg_response_file):
        return np.load(avg_response_file)
    return None

def load_statistical_maps(cluster_id: int, data_dir: str) -> Tuple[Optional[np.ndarray], ...]:
    """Load statistical maps for a cluster."""
    t_values_file = os.path.join(data_dir, f"cluster_{cluster_id}_vs_all_tvalues.npy")
    p_values_file = os.path.join(data_dir, f"cluster_{cluster_id}_vs_all_pvalues.npy")
    cohens_d_file = os.path.join(data_dir, f"cluster_{cluster_id}_vs_all_cohens_d.npy")
    mask_file = os.path.join(data_dir, f"cluster_{cluster_id}_vs_all_mask.npy")
    
    files = [t_values_file, p_values_file, cohens_d_file, mask_file]
    data = []
    
    for file in files:
        if os.path.exists(file):
            data.append(np.load(file))
        else:
            data.append(None)
    
    return tuple(data)

def create_brain_activation_heatmap(data: np.ndarray, title: str, output_file: str, 
                                  figsize: Tuple[int, int] = (12, 8)):
    """
    Create a brain activation heatmap from 1D voxel data.
    
    Args:
        data: 1D array of voxel activations
        title: Title for the plot
        output_file: Output file path
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create a 2D representation (assuming square-ish brain layout)
    n_voxels = len(data)
    side_length = int(np.sqrt(n_voxels))
    
    if side_length * side_length != n_voxels:
        # Pad to make it square
        padded_data = np.zeros(side_length * side_length)
        padded_data[:n_voxels] = data
        data_2d = padded_data.reshape(side_length, side_length)
    else:
        data_2d = data.reshape(side_length, side_length)
    
    # Create heatmap
    im = ax.imshow(data_2d, cmap='RdBu_r', aspect='auto')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Voxel Index (X)')
    ax.set_ylabel('Voxel Index (Y)')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Activation', rotation=270, labelpad=20)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved brain activation heatmap to {output_file}")

def create_statistical_map(t_values: np.ndarray, mask: np.ndarray, title: str, 
                          output_file: str, figsize: Tuple[int, int] = (12, 8)):
    """
    Create a statistical map showing significant voxels.
    
    Args:
        t_values: T-statistics
        mask: Significance mask
        title: Title for the plot
        output_file: Output file path
        figsize: Figure size
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Plot 1: Raw t-values
    n_voxels = len(t_values)
    side_length = int(np.sqrt(n_voxels))
    
    if side_length * side_length != n_voxels:
        padded_t = np.zeros(side_length * side_length)
        padded_t[:n_voxels] = t_values
        t_2d = padded_t.reshape(side_length, side_length)
    else:
        t_2d = t_values.reshape(side_length, side_length)
    
    im1 = ax1.imshow(t_2d, cmap='RdBu_r', aspect='auto')
    ax1.set_title(f'{title} - T-values')
    ax1.set_xlabel('Voxel Index (X)')
    ax1.set_ylabel('Voxel Index (Y)')
    plt.colorbar(im1, ax=ax1)
    
    # Plot 2: Thresholded map
    thresholded_t = t_values.copy()
    thresholded_t[mask != 1] = 0  # Set non-significant voxels to 0
    
    if side_length * side_length != n_voxels:
        padded_thresh = np.zeros(side_length * side_length)
        padded_thresh[:n_voxels] = thresholded_t
        thresh_2d = padded_thresh.reshape(side_length, side_length)
    else:
        thresh_2d = thresholded_t.reshape(side_length, side_length)
    
    im2 = ax2.imshow(thresh_2d, cmap='RdBu_r', aspect='auto')
    ax2.set_title(f'{title} - Significant Voxels')
    ax2.set_xlabel('Voxel Index (X)')
    ax2.set_ylabel('Voxel Index (Y)')
    plt.colorbar(im2, ax=ax2)
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved statistical map to {output_file}")

def create_temporal_dynamics_plot(all_cluster_data: Dict[int, np.ndarray], 
                                 output_file: str, figsize: Tuple[int, int] = (12, 8)):
    """
    Create temporal dynamics plot showing average responses over time for each cluster.
    
    Args:
        all_cluster_data: Dictionary mapping cluster_id to average response data
        output_file: Output file path
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_cluster_data)))
    
    for i, (cluster_id, data) in enumerate(all_cluster_data.items()):
        if data is not None and data.size > 0:
            # Compute mean response across voxels for each time point
            mean_response = np.mean(data, axis=1) if data.ndim > 1 else data
            
            # Create time axis (assuming TR = 2s)
            time_axis = np.arange(len(mean_response)) * 2.0
            
            ax.plot(time_axis, mean_response, 
                   label=f'Cluster {cluster_id}', 
                   color=colors[i], linewidth=2)
    
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Average Response')
    ax.set_title('Temporal Dynamics by Cluster')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved temporal dynamics plot to {output_file}")

def create_cluster_comparison_matrix(num_clusters: int, data_dir: str, 
                                   output_file: str, figsize: Tuple[int, int] = (10, 8)):
    """
    Create a comparison matrix showing pairwise differences between clusters.
    
    Args:
        num_clusters: Number of clusters
        data_dir: Directory containing cluster data
        output_file: Output file path
        figsize: Figure size
    """
    # Load all cluster data
    cluster_data = {}
    for cluster_id in range(num_clusters):
        data = load_cluster_data(cluster_id, data_dir)
        if data is not None:
            cluster_data[cluster_id] = data
    
    if len(cluster_data) < 2:
        print("Need at least 2 clusters for comparison matrix")
        return
    
    # Compute pairwise correlations
    correlation_matrix = np.zeros((num_clusters, num_clusters))
    
    for i in range(num_clusters):
        for j in range(num_clusters):
            if i in cluster_data and j in cluster_data:
                # Compute correlation between cluster responses
                data_i = cluster_data[i]
                data_j = cluster_data[j]
                
                # Flatten and compute correlation
                if data_i.ndim > 1:
                    data_i = data_i.flatten()
                if data_j.ndim > 1:
                    data_j = data_j.flatten()
                
                # Ensure same length
                min_len = min(len(data_i), len(data_j))
                if min_len > 0:
                    corr = np.corrcoef(data_i[:min_len], data_j[:min_len])[0, 1]
                    correlation_matrix[i, j] = corr if not np.isnan(corr) else 0
            else:
                correlation_matrix[i, j] = 0
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(correlation_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    
    # Add text annotations
    for i in range(num_clusters):
        for j in range(num_clusters):
            text = ax.text(j, i, f'{correlation_matrix[i, j]:.2f}',
                          ha="center", va="center", color="black", fontweight='bold')
    
    ax.set_xticks(range(num_clusters))
    ax.set_yticks(range(num_clusters))
    ax.set_xticklabels([f'Cluster {i}' for i in range(num_clusters)])
    ax.set_yticklabels([f'Cluster {i}' for i in range(num_clusters)])
    ax.set_title('Cluster Response Correlation Matrix')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Correlation', rotation=270, labelpad=20)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved cluster comparison matrix to {output_file}")

def create_summary_visualization(num_clusters: int, data_dir: str, output_dir: str):
    """
    Create a comprehensive summary visualization.
    
    Args:
        num_clusters: Number of clusters
        data_dir: Directory containing cluster data
        output_dir: Output directory for visualizations
    """
    print(f"Creating summary visualization for {num_clusters} clusters...")
    
    # Load summary statistics
    summary_file = os.path.join(data_dir, "summary_comparison.json")
    if os.path.exists(summary_file):
        with open(summary_file, 'r') as f:
            summary = json.load(f)
    else:
        print("No summary file found")
        return
    
    # Create summary plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Number of significant voxels per cluster
    cluster_ids = []
    n_significant = []
    significance_rates = []
    
    for cluster_key, cluster_summary in summary.get('cluster_summaries', {}).items():
        cluster_id = int(cluster_key.split('_')[1])
        cluster_ids.append(cluster_id)
        n_significant.append(cluster_summary.get('n_significant_voxels', 0))
        significance_rates.append(cluster_summary.get('significance_rate', 0))
    
    ax1.bar(cluster_ids, n_significant, color='skyblue', alpha=0.7)
    ax1.set_xlabel('Cluster ID')
    ax1.set_ylabel('Number of Significant Voxels')
    ax1.set_title('Significant Voxels per Cluster')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Significance rate per cluster
    ax2.bar(cluster_ids, significance_rates, color='lightcoral', alpha=0.7)
    ax2.set_xlabel('Cluster ID')
    ax2.set_ylabel('Significance Rate')
    ax2.set_title('Significance Rate per Cluster')
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Mean absolute t-values
    mean_abs_t = []
    for cluster_key, cluster_summary in summary.get('cluster_summaries', {}).items():
        mean_abs_t.append(cluster_summary.get('mean_abs_t', 0))
    
    ax3.bar(cluster_ids, mean_abs_t, color='lightgreen', alpha=0.7)
    ax3.set_xlabel('Cluster ID')
    ax3.set_ylabel('Mean |t-value|')
    ax3.set_title('Mean Absolute T-values per Cluster')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Mean absolute Cohen's d
    mean_abs_cohens_d = []
    for cluster_key, cluster_summary in summary.get('cluster_summaries', {}).items():
        mean_abs_cohens_d.append(cluster_summary.get('mean_abs_cohens_d', 0))
    
    ax4.bar(cluster_ids, mean_abs_cohens_d, color='gold', alpha=0.7)
    ax4.set_xlabel('Cluster ID')
    ax4.set_ylabel('Mean |Cohen\'s d|')
    ax4.set_title('Mean Absolute Effect Size per Cluster')
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle(f'fMRI Cluster Analysis Summary ({num_clusters} clusters)', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    summary_plot_file = os.path.join(output_dir, 'summary_analysis.png')
    plt.savefig(summary_plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved summary analysis to {summary_plot_file}")

def visualize_all_clusters(num_clusters: int, data_dir: str, output_dir: str):
    """
    Generate all visualizations for a given number of clusters.
    
    Args:
        num_clusters: Number of clusters
        data_dir: Directory containing cluster data
        output_dir: Output directory for visualizations
    """
    print(f"Generating visualizations for {num_clusters} clusters...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load all cluster data for temporal dynamics
    all_cluster_data = {}
    for cluster_id in range(num_clusters):
        data = load_cluster_data(cluster_id, data_dir)
        if data is not None:
            all_cluster_data[cluster_id] = data
    
    # Create visualizations for each cluster
    for cluster_id in range(num_clusters):
        print(f"Creating visualizations for cluster {cluster_id}...")
        
        # Brain activation heatmap
        cluster_data = load_cluster_data(cluster_id, data_dir)
        if cluster_data is not None:
            # Average across sentences to get overall cluster response
            avg_response = np.mean(cluster_data, axis=0) if cluster_data.ndim > 1 else cluster_data
            
            heatmap_file = os.path.join(output_dir, f'cluster_{cluster_id}_brain_map.png')
            create_brain_activation_heatmap(
                avg_response, 
                f'Cluster {cluster_id} - Average Brain Activation',
                heatmap_file
            )
        
        # Statistical maps
        t_values, p_values, cohens_d, mask = load_statistical_maps(cluster_id, data_dir)
        if t_values is not None and mask is not None:
            stat_map_file = os.path.join(output_dir, f'cluster_{cluster_id}_statistical_map.png')
            create_statistical_map(
                t_values, mask,
                f'Cluster {cluster_id} vs All Others',
                stat_map_file
            )
    
    # Temporal dynamics plot
    if all_cluster_data:
        temporal_file = os.path.join(output_dir, 'temporal_dynamics.png')
        create_temporal_dynamics_plot(all_cluster_data, temporal_file)
    
    # Cluster comparison matrix
    comparison_file = os.path.join(output_dir, 'cluster_comparison_matrix.png')
    create_cluster_comparison_matrix(num_clusters, data_dir, comparison_file)
    
    # Summary visualization
    create_summary_visualization(num_clusters, data_dir, output_dir)
    
    print(f"All visualizations saved to {output_dir}")

def main():
    """Example usage of the visualization module."""
    # Example configuration - adjust paths as needed
    base_dir = "/mnt/upschrimpf2/scratch/lmarinov/topo-explore/agglomerative_clustering"
    num_clusters = 3
    data_dir = os.path.join(base_dir, "3_fmri_analysis")
    output_dir = os.path.join(base_dir, "3_fmri_analysis")
    
    # Generate all visualizations
    visualize_all_clusters(num_clusters, data_dir, output_dir)

if __name__ == "__main__":
    main()








