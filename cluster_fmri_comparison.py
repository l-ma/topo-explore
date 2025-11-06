#!/usr/bin/env python3
"""
Cluster fMRI Comparison Module

This module performs one-vs-all statistical comparisons between clusters,
computing t-tests, effect sizes, and significance masks.
"""

import os
import json
import pickle as pkl
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import scipy.stats
from tqdm import tqdm

def cohen_d(group1: np.ndarray, group2: np.ndarray) -> np.ndarray:
    """
    Compute Cohen's d effect size between two groups.
    
    Args:
        group1: First group data (shape: n_samples x n_features)
        group2: Second group data (shape: n_samples x n_features)
        
    Returns:
        Cohen's d values (shape: n_features)
    """
    n1, n2 = group1.shape[0], group2.shape[0]
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * np.var(group1, axis=0) + 
                         (n2 - 1) * np.var(group2, axis=0)) / (n1 + n2 - 2))
    
    # Cohen's d
    cohens_d = (np.mean(group1, axis=0) - np.mean(group2, axis=0)) / pooled_std
    
    return cohens_d

def perform_one_vs_all_comparison(target_cluster_data: np.ndarray, 
                                other_clusters_data: np.ndarray,
                                alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform one-vs-all statistical comparison between target cluster and all other clusters.
    
    Args:
        target_cluster_data: TR data for target cluster (shape: n_sentences x n_voxels)
        other_clusters_data: TR data for other clusters (shape: n_sentences x n_voxels)
        alpha: Significance threshold
        
    Returns:
        Tuple of (t_values, p_values, cohens_d, significance_mask)
    """
    print(f"Performing one-vs-all comparison...")
    print(f"Target cluster: {target_cluster_data.shape[0]} sentences, {target_cluster_data.shape[1]} voxels")
    print(f"Other clusters: {other_clusters_data.shape[0]} sentences, {other_clusters_data.shape[1]} voxels")
    
    # Perform t-test
    t_values, p_values = scipy.stats.ttest_ind(target_cluster_data, other_clusters_data, 
                                              axis=0, equal_var=False)
    
    # Compute Cohen's d
    cohens_d = cohen_d(target_cluster_data, other_clusters_data)
    
    # Apply FDR correction
    try:
        adjusted_p_values = scipy.stats.false_discovery_control(p_values.flatten())
        adjusted_p_values = adjusted_p_values.reshape(p_values.shape)
    except:
        print("Warning: FDR correction failed, using uncorrected p-values")
        adjusted_p_values = p_values
    
    # Create significance mask
    significance_mask = (adjusted_p_values < alpha).astype(float)
    significance_mask[np.isnan(t_values)] = np.nan
    
    # Print statistics
    n_significant = np.sum(~np.isnan(significance_mask) & (significance_mask == 1))
    print(f"Significant voxels: {n_significant} / {len(t_values)} ({100 * n_significant / len(t_values):.2f}%)")
    print(f"Mean |t|: {np.nanmean(np.abs(t_values)):.3f}")
    print(f"Mean |Cohen's d|: {np.nanmean(np.abs(cohens_d)):.3f}")
    
    return t_values, p_values, cohens_d, significance_mask

def load_cluster_data(cluster_id: int, data_dir: str) -> Optional[np.ndarray]:
    """
    Load TR data for a specific cluster.
    
    Args:
        cluster_id: ID of the cluster
        data_dir: Directory containing cluster data
        
    Returns:
        TR data array or None if not found
    """
    tr_data_file = os.path.join(data_dir, f"cluster_{cluster_id}_tr_data.pkl")
    avg_response_file = os.path.join(data_dir, f"cluster_{cluster_id}_average_response.npy")
    
    # Try to load average response first (preferred)
    if os.path.exists(avg_response_file):
        try:
            data = np.load(avg_response_file)
            print(f"Loaded average response for cluster {cluster_id}: {data.shape}")
            return data
        except Exception as e:
            print(f"Error loading average response for cluster {cluster_id}: {e}")
    
    # Fallback to raw TR data
    if os.path.exists(tr_data_file):
        try:
            with open(tr_data_file, 'rb') as f:
                raw_data = pkl.load(f)
            
            # Extract and average across subjects
            all_sentences_data = []
            for subject_id, subject_data in raw_data.items():
                for sentence, tr_data in subject_data.items():
                    if tr_data.size > 0:
                        # Average across TRs for this sentence
                        avg_tr = np.mean(tr_data, axis=0)
                        all_sentences_data.append(avg_tr)
            
            if all_sentences_data:
                data = np.array(all_sentences_data)
                print(f"Loaded and processed raw data for cluster {cluster_id}: {data.shape}")
                return data
            else:
                print(f"No valid data found for cluster {cluster_id}")
                return None
        except Exception as e:
            print(f"Error loading raw data for cluster {cluster_id}: {e}")
    
    print(f"No data found for cluster {cluster_id}")
    return None

def compare_cluster_to_all_others(target_cluster_id: int, all_cluster_ids: List[int], 
                                 data_dir: str, output_dir: str, alpha: float = 0.05):
    """
    Compare a target cluster to all other clusters combined.
    
    Args:
        target_cluster_id: ID of the target cluster
        all_cluster_ids: List of all cluster IDs
        data_dir: Directory containing cluster data
        output_dir: Output directory for results
        alpha: Significance threshold
    """
    print(f"\n{'='*60}")
    print(f"COMPARING CLUSTER {target_cluster_id} VS ALL OTHERS")
    print(f"{'='*60}")
    
    # Load target cluster data
    target_data = load_cluster_data(target_cluster_id, data_dir)
    if target_data is None:
        print(f"No data found for target cluster {target_cluster_id}")
        return
    
    # Load and combine all other cluster data
    other_clusters_data = []
    for cluster_id in all_cluster_ids:
        if cluster_id != target_cluster_id:
            cluster_data = load_cluster_data(cluster_id, data_dir)
            if cluster_data is not None:
                other_clusters_data.append(cluster_data)
    
    if not other_clusters_data:
        print(f"No other cluster data found for comparison")
        return
    
    # Combine other clusters data
    other_data = np.vstack(other_clusters_data)
    print(f"Combined other clusters data: {other_data.shape}")
    
    # Perform comparison
    t_values, p_values, cohens_d, significance_mask = perform_one_vs_all_comparison(
        target_data, other_data, alpha
    )
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    
    # Save statistical maps
    t_values_file = os.path.join(output_dir, f"cluster_{target_cluster_id}_vs_all_tvalues.npy")
    p_values_file = os.path.join(output_dir, f"cluster_{target_cluster_id}_vs_all_pvalues.npy")
    cohens_d_file = os.path.join(output_dir, f"cluster_{target_cluster_id}_vs_all_cohens_d.npy")
    mask_file = os.path.join(output_dir, f"cluster_{target_cluster_id}_vs_all_mask.npy")
    
    np.save(t_values_file, t_values)
    np.save(p_values_file, p_values)
    np.save(cohens_d_file, cohens_d)
    np.save(mask_file, significance_mask)
    
    print(f"Saved statistical maps to {output_dir}")
    
    # Save summary statistics
    summary = {
        "target_cluster": target_cluster_id,
        "n_target_sentences": target_data.shape[0],
        "n_other_sentences": other_data.shape[0],
        "n_voxels": target_data.shape[1],
        "n_significant_voxels": int(np.sum(~np.isnan(significance_mask) & (significance_mask == 1))),
        "significance_rate": float(np.sum(~np.isnan(significance_mask) & (significance_mask == 1)) / len(significance_mask)),
        "mean_abs_t": float(np.nanmean(np.abs(t_values))),
        "mean_abs_cohens_d": float(np.nanmean(np.abs(cohens_d))),
        "alpha": alpha
    }
    
    summary_file = os.path.join(output_dir, f"cluster_{target_cluster_id}_vs_all_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Saved summary to {summary_file}")

def process_all_cluster_comparisons(num_clusters: int, data_dir: str, output_dir: str, alpha: float = 0.05):
    """
    Process all cluster comparisons for a given number of clusters.
    
    Args:
        num_clusters: Number of clusters to process
        data_dir: Directory containing cluster data
        output_dir: Output directory for results
        alpha: Significance threshold
    """
    print(f"Processing comparisons for {num_clusters} clusters...")
    
    all_cluster_ids = list(range(num_clusters))
    summary_stats = {}
    
    # Compare each cluster to all others
    for target_cluster_id in all_cluster_ids:
        compare_cluster_to_all_others(
            target_cluster_id=target_cluster_id,
            all_cluster_ids=all_cluster_ids,
            data_dir=data_dir,
            output_dir=output_dir,
            alpha=alpha
        )
        
        # Load summary for this cluster
        summary_file = os.path.join(output_dir, f"cluster_{target_cluster_id}_vs_all_summary.json")
        if os.path.exists(summary_file):
            with open(summary_file, 'r') as f:
                summary_stats[f"cluster_{target_cluster_id}"] = json.load(f)
    
    # Save overall summary
    overall_summary = {
        "num_clusters": num_clusters,
        "alpha": alpha,
        "cluster_summaries": summary_stats
    }
    
    overall_summary_file = os.path.join(output_dir, "summary_comparison.json")
    with open(overall_summary_file, 'w') as f:
        json.dump(overall_summary, f, indent=2)
    
    print(f"\n{'='*60}")
    print("CLUSTER COMPARISON COMPLETE")
    print(f"{'='*60}")
    print(f"Results saved to {output_dir}")
    print(f"Overall summary saved to {overall_summary_file}")

def main():
    """Example usage of the cluster comparison module."""
    # Example configuration - adjust paths as needed
    base_dir = "/mnt/upschrimpf2/scratch/lmarinov/topo-explore/agglomerative_clustering"
    num_clusters = 3
    data_dir = os.path.join(base_dir, "3_fmri_analysis")
    output_dir = os.path.join(base_dir, "3_fmri_analysis")
    
    # Process all cluster comparisons
    process_all_cluster_comparisons(
        num_clusters=num_clusters,
        data_dir=data_dir,
        output_dir=output_dir,
        alpha=0.05
    )

if __name__ == "__main__":
    main()








