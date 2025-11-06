#!/usr/bin/env python3
import os
import sys
import yaml
import torch
import pickle as pkl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import argparse
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoConfig

# Add unified-topography to the Python path
unified_topo_path = "/mnt/upschrimpf2/scratch/lmarinov/unified-topography"
sys.path.insert(0, unified_topo_path)

from utils.hrf import NeuronSmoothing
from models.olmo2 import TopoOlmo2ForCausalLM
import scipy.stats

# For Moran's I calculation
try:
    from libpysal.weights import W
    from esda.moran import Moran
    PYSAL_AVAILABLE = True
except ImportError:
    print("Warning: PySAL not available. Install with: pip install libpysal esda")
    PYSAL_AVAILABLE = False

# Global variables for compatibility with original localize.py
tokenizer = None
dataset = "auto"

def read_lines(path):
    with open(path, "r") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    return lines

def compute_adjacency_list_grid(height, width):
    """
    Compute adjacency list for a regular 2D grid using queen contiguity (8 neighbors).
    
    Args:
        height: Height of the grid
        width: Width of the grid
    
    Returns:
        adjacency_list: Dictionary mapping each vertex to its neighbors
    """
    adjacency_list = {i: [] for i in range(height * width)}
    
    for i in range(height):
        for j in range(width):
            current_idx = i * width + j
            neighbors = []
            
            # Check 8 neighbors (queen contiguity)
            for di in [-1, 0, 1]:
                for dj in [-1, 0, 1]:
                    if di == 0 and dj == 0:
                        continue
                    ni, nj = i + di, j + dj
                    if 0 <= ni < height and 0 <= nj < width:
                        neighbor_idx = ni * width + nj
                        neighbors.append(neighbor_idx)
            
            adjacency_list[current_idx] = neighbors
    
    return adjacency_list

def compute_morans_i(grid, mask_nan=True):
    """
    Compute Moran's I statistic for spatial autocorrelation analysis.
    Uses the robust mesh-based adjacency approach with PySAL.
    
    Args:
        grid: 2D numpy array representing spatial data
        mask_nan: Whether to exclude NaN values from computation
    
    Returns:
        morans_i: Moran's I statistic
        p_value: Statistical significance p-value
        z_score: Standardized z-score
    """
    height, width = grid.shape
    combined_contrast_data = grid.flatten()
    
    try:
        # Create adjacency list for the grid
        adjacency_list = compute_adjacency_list_grid(height, width)
        
        # Filter valid data and prepare adjacency list
        valid_mask = ~np.isnan(combined_contrast_data) & (combined_contrast_data != 0) if mask_nan else np.ones_like(combined_contrast_data, dtype=bool)
        valid_indices = np.where(valid_mask)[0]
        valid_data = combined_contrast_data[valid_mask]
        
        if len(valid_data) < 4:
            return np.nan, np.nan, np.nan
        
        # Map valid indices to positions in valid_data for adjacency list
        valid_index_map = {idx: pos for pos, idx in enumerate(valid_indices)}
        valid_adjacency_list = {
            valid_index_map[idx]: [valid_index_map[nbr] for nbr in adjacency_list[idx] if nbr in valid_index_map]
            for idx in valid_indices
        }
        valid_adjacency_list = {idx: nbrs for idx, nbrs in valid_adjacency_list.items() if nbrs}
        
        if not valid_adjacency_list:
            return np.nan, np.nan, np.nan
        
        # Prepare data for Moran's I computation using PySAL
        w = W(valid_adjacency_list)
        ordered_data = valid_data[w.id_order]
        
        moran = Moran(ordered_data, w)
        return moran.I, moran.p_norm, moran.z_norm
        
    except Exception as e:
        print(f"Warning: Moran's I calculation failed ({e})")

def cohen_d(group1, group2):
    mean1, mean2 = np.mean(group1, axis=0), np.mean(group2, axis=0)
    pooled_std = np.sqrt((np.var(group1, axis=0) + np.var(group2, axis=0)) / 2)
    
    # Avoid division by zero
    pooled_std = np.where(pooled_std == 0, 1e-8, pooled_std)
    
    return (mean1 - mean2) / pooled_std

class LocDataset(Dataset):
    def __init__(self, sentences):
        self.sentences = sentences

    def __getitem__(self, idx):
        return self.sentences[idx]

    def __len__(self):
        return len(self.sentences)

class AgglomerativeLocDataset:
    def __init__(self, target_cluster_id, cluster_dir, num_clusters):
        self.target_cluster_id = target_cluster_id
        
        clusters = {}
        for i in range(num_clusters):
            cluster_path = os.path.join(cluster_dir, f"cluster_{i}.txt")
            if os.path.exists(cluster_path):
                clusters[i] = read_lines(cluster_path)
                print(f"Loaded cluster {i}: {len(clusters[i])} sentences")
            else:
                raise FileNotFoundError(f"Cluster file not found: {cluster_path}")
        
        self.positive = LocDataset(clusters[target_cluster_id])
        
        negative_sentences = []
        for cluster_id, sentences in clusters.items():
            if cluster_id != target_cluster_id:
                negative_sentences.extend(sentences)
        
        self.negative = LocDataset(negative_sentences)
        
        print(f"Target cluster {target_cluster_id}: {len(self.positive)} positive examples")
        print(f"Other clusters combined: {len(self.negative)} negative examples")

def _extract_activations(model, loc_dataset, loc_dataloader, device, apply_chat_template=False):
    global tokenizer
    
    final_representations = np.zeros((len(loc_dataset), CORTICAL_WIDTH * CORTICAL_HEIGHT))
    
    with torch.no_grad():
        for batch_idx, batch in tqdm(enumerate(loc_dataloader), desc="Extracting activations", total=len(loc_dataloader)):
            if apply_chat_template:
                inputs = tokenizer.apply_chat_template([
                    [{"role": "user", "content": text}] for text in batch
                ], return_tensors="pt", padding=True, add_generation_prompt=True).to(device)
                
                attention_mask = torch.ones_like(inputs)
                attention_mask[inputs == tokenizer.pad_token_id] = 0
                
                data = {"input_ids": inputs, "attention_mask": attention_mask}
            else:
                data = tokenizer(list(batch), padding=True, return_tensors='pt')
                data = {k: v.to(device) for k, v in data.items()}
            
            outputs = model(input_ids=data["input_ids"], 
                           attention_mask=data["attention_mask"])
            
            batch_activations = outputs.cortical_sheet.float().detach().cpu().numpy()
            batch_size = data["input_ids"].shape[0]
            
            batch_activations = batch_activations.reshape(batch_size, -1, batch_activations.shape[-1])
            
            batch_activations = batch_activations[:, -1, :]  # Shape: (batch_size, cortical_size)
            
            final_representations[batch_idx*len(batch):(batch_idx+1)*len(batch)] = batch_activations
    
    return final_representations

def extract_activations(model, dataset_obj, batch_size=16):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model.eval()
    model.to(device)
    
    # Create dataloaders
    pos_dataloader = DataLoader(dataset_obj.positive, batch_size=batch_size, 
                               shuffle=False, num_workers=0)
    neg_dataloader = DataLoader(dataset_obj.negative, batch_size=batch_size, 
                               shuffle=False, num_workers=0)
    
    # Extract activations
    print("Extracting positive activations")
    positive_activations = _extract_activations(model, dataset_obj.positive, 
                                               pos_dataloader, device, apply_chat_template=False)
    
    print("Extracting negative activations")
    negative_activations = _extract_activations(model, dataset_obj.negative, 
                                               neg_dataloader, device, apply_chat_template=False)
    
    return {
        "positive": positive_activations,
        "negative": negative_activations
    }

def run_cluster_analysis(cluster_id, config, model, output_dir, cluster_dir, num_clusters):
    """Run analysis for a single cluster."""
    print(f"\n{'='*60}")
    print(f"PROCESSING CLUSTER {cluster_id}")
    print(f"{'='*60}")
    
    try:
        dataset = AgglomerativeLocDataset(cluster_id, cluster_dir, num_clusters)
        
        activations = extract_activations(model, dataset, 
                                        batch_size=config.get("batch-size", 16))
        
        print(f"Positive activations shape: {activations['positive'].shape}")
        print(f"Negative activations shape: {activations['negative'].shape}")
        
        fwhm_mm = 2.0
        resolution_mm = 1
        smoothing = NeuronSmoothing(fwhm_mm=fwhm_mm, resolution_mm=resolution_mm)
        
        position_file = os.path.join(config["position-dir"], "olmo2-1b-1024d-blocks.pkl")
        with open(position_file, 'rb') as f:
            pos = pkl.load(f)
        
        coordinates = pos.coordinates.to(int)
        
        print("Applying spatial smoothing...")
        smoothed_positive = smoothing(coordinates.numpy(), activations["positive"])[2]
        smoothed_negative = smoothing(coordinates.numpy(), activations["negative"])[2]
        
        print("Performing statistical tests WITH spatial smoothing...")
        t_values_smoothed, p_values_smoothed = scipy.stats.ttest_ind(
            smoothed_positive, smoothed_negative, axis=0, equal_var=False)
        
        cohens_d_smoothed = cohen_d(smoothed_positive, smoothed_negative)
        
        print("Performing statistical tests WITHOUT spatial smoothing...")
        t_values_unsmoothed, p_values_unsmoothed = scipy.stats.ttest_ind(
            activations["positive"], activations["negative"], axis=0, equal_var=False)
        
        cohens_d_unsmoothed = cohen_d(activations["positive"], activations["negative"])
        
        # Print diagnostic information for both
        print("\nSMOOTHED RESULTS:")
        print(f"Raw t-statistics - Min: {np.min(t_values_smoothed):.4f}, Max: {np.max(t_values_smoothed):.4f}, Mean: {np.mean(t_values_smoothed):.4f}")
        print(f"Raw p-values - Min: {np.min(p_values_smoothed):.4f}, Max: {np.max(p_values_smoothed):.4f}")
        print(f"Cohen's d - Min: {np.min(cohens_d_smoothed):.4f}, Max: {np.max(cohens_d_smoothed):.4f}")
        
        print("\nUNSMOOTHED RESULTS:")
        print(f"Raw t-statistics - Min: {np.min(t_values_unsmoothed):.4f}, Max: {np.max(t_values_unsmoothed):.4f}, Mean: {np.mean(t_values_unsmoothed):.4f}")
        print(f"Raw p-values - Min: {np.min(p_values_unsmoothed):.4f}, Max: {np.max(p_values_unsmoothed):.4f}")
        print(f"Cohen's d - Min: {np.min(cohens_d_unsmoothed):.4f}, Max: {np.max(cohens_d_unsmoothed):.4f}")
        
        # FDR correction for both
        adjusted_p_values_smoothed = scipy.stats.false_discovery_control(p_values_smoothed.flatten())
        adjusted_p_values_unsmoothed = scipy.stats.false_discovery_control(p_values_unsmoothed.flatten())
        
        # Apply significance threshold for both
        p_threshold = 0.05
        
        # Smoothed thresholded mask
        language_mask_smoothed = t_values_smoothed.copy()
        language_mask_smoothed[adjusted_p_values_smoothed > p_threshold] = np.nan
        
        # Unsmoothed thresholded mask
        language_mask_unsmoothed = t_values_unsmoothed.copy()
        language_mask_unsmoothed[adjusted_p_values_unsmoothed > p_threshold] = np.nan
        
        # Calculate statistics for both
        num_active_smoothed = (~np.isnan(language_mask_smoothed)).sum()
        num_active_unsmoothed = (~np.isnan(language_mask_unsmoothed)).sum()
        total_num_units = np.prod(language_mask_smoothed.shape)
        activation_percentage_smoothed = (num_active_smoothed / total_num_units) * 100
        activation_percentage_unsmoothed = (num_active_unsmoothed / total_num_units) * 100
        
        print(f"\nActive Units (Smoothed): {num_active_smoothed:,}/{total_num_units:,} = {activation_percentage_smoothed:.2f}%")
        print(f"Active Units (Unsmoothed): {num_active_unsmoothed:,}/{total_num_units:,} = {activation_percentage_unsmoothed:.2f}%")
        
        # Reshape for spatial analysis
        grid_smoothed = language_mask_smoothed.reshape(CORTICAL_WIDTH, CORTICAL_HEIGHT)
        raw_grid_smoothed = t_values_smoothed.reshape(CORTICAL_WIDTH, CORTICAL_HEIGHT)
        
        # For unsmoothed data, interpolate t-statistics to regular grid since they are in coordinate order
        unsmoothed_interp_smoothing = NeuronSmoothing(fwhm_mm=0.01, resolution_mm=1)  # Very small smoothing for interpolation
        _, _, t_values_unsmoothed_interp = unsmoothed_interp_smoothing(coordinates.numpy(), t_values_unsmoothed.reshape(1, -1))
        t_values_unsmoothed_grid = t_values_unsmoothed_interp[0]  # Shape: (n_grid_points,)
        
        _, _, language_mask_unsmoothed_interp = unsmoothed_interp_smoothing(coordinates.numpy(), language_mask_unsmoothed.reshape(1, -1))
        language_mask_unsmoothed_grid = language_mask_unsmoothed_interp[0]
        
        grid_unsmoothed = language_mask_unsmoothed_grid.reshape(CORTICAL_WIDTH, CORTICAL_HEIGHT)
        raw_grid_unsmoothed = t_values_unsmoothed_grid.reshape(CORTICAL_WIDTH, CORTICAL_HEIGHT)
        
        # Compute Moran's I for spatial autocorrelation on the RAW t-statistics (not thresholded) for both
        morans_i_smoothed, p_value_smoothed, z_score_smoothed = compute_morans_i(raw_grid_smoothed, mask_nan=False)
        morans_i_unsmoothed, p_value_unsmoothed, z_score_unsmoothed = compute_morans_i(raw_grid_unsmoothed, mask_nan=False)
        
        print(f"\nMoran's I (Smoothed): {morans_i_smoothed:.4f}, p-value: {p_value_smoothed:.4f}, z-score: {z_score_smoothed:.4f}")
        print(f"Moran's I (Unsmoothed): {morans_i_unsmoothed:.4f}, p-value: {p_value_unsmoothed:.4f}, z-score: {z_score_unsmoothed:.4f}")
        
        plt.figure(figsize=(10, 8))

        sns.heatmap(grid_smoothed, cbar=True, cmap='inferno',
                   cbar_kws={'label': 't-statistic'})
        
        plt.title(f'Cluster {cluster_id} vs Others (Significant Units Only)\n'
                 f'Moran\'s I: {morans_i_smoothed:.4f}\n'
                 f'Active Units: {num_active_smoothed:,}/{total_num_units:,} ({activation_percentage_smoothed:.2f}%)')
        plt.tight_layout()
        
        original_plot_path = os.path.join(output_dir, f"cluster_{cluster_id}_original.png")
        plt.savefig(original_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(raw_grid_smoothed, cbar=True, cmap='inferno', 
                   cbar_kws={'label': 't-statistic'})
        plt.title(f'Cluster {cluster_id} vs Others (Raw Smoothed Data)\n'
                 f'Moran\'s I: {morans_i_smoothed:.4f}\n'
                 f'Shows smoothing effect without statistical thresholding')
        plt.tight_layout()
        
        raw_smoothed_plot_path = os.path.join(output_dir, f"cluster_{cluster_id}_raw_smoothed.png")
        plt.savefig(raw_smoothed_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        sns.heatmap(raw_grid_smoothed, ax=axes[0], cbar=True, cmap='inferno', center=0, 
                   cbar_kws={'label': 't-statistic'})
        axes[0].set_title(f'Smoothed Raw t-statistics\nMoran\'s I: {morans_i_smoothed:.4f}')
        
        sns.heatmap(raw_grid_unsmoothed, ax=axes[1], cbar=True, cmap='inferno', center=0, 
                   cbar_kws={'label': 't-statistic'})
        axes[1].set_title(f'Unsmoothed Raw t-statistics\nMoran\'s I: {morans_i_unsmoothed:.4f}')
        
        sns.heatmap(grid_smoothed, ax=axes[2], cbar=True, cmap='inferno',
                   cbar_kws={'label': 't-statistic'})
        axes[2].set_title(f'Smoothed Significant Units Only\n(p < {p_threshold}) - Active: {activation_percentage_smoothed:.1f}%')
        
        plt.suptitle(f'Cluster {cluster_id} vs Others', fontsize=16)
        plt.tight_layout()
        
        plot_path = os.path.join(output_dir, f"cluster_{cluster_id}_comprehensive.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        results = {
            'cluster_id': cluster_id,
            # Smoothed results
            'morans_i_smoothed': float(morans_i_smoothed) if not np.isnan(morans_i_smoothed) else None,
            'p_value_smoothed': float(p_value_smoothed) if not np.isnan(p_value_smoothed) else None,
            'z_score_smoothed': float(z_score_smoothed) if not np.isnan(z_score_smoothed) else None,
            'num_active_units_smoothed': int(num_active_smoothed),
            'activation_percentage_smoothed': float(activation_percentage_smoothed),
            'mean_t_statistic_smoothed': float(np.nanmean(t_values_smoothed)),
            'max_t_statistic_smoothed': float(np.nanmax(t_values_smoothed)),
            'min_t_statistic_smoothed': float(np.nanmin(t_values_smoothed)),
            # Unsmoothed results
            'morans_i_unsmoothed': float(morans_i_unsmoothed) if not np.isnan(morans_i_unsmoothed) else None,
            'p_value_unsmoothed': float(p_value_unsmoothed) if not np.isnan(p_value_unsmoothed) else None,
            'z_score_unsmoothed': float(z_score_unsmoothed) if not np.isnan(z_score_unsmoothed) else None,
            'num_active_units_unsmoothed': int(num_active_unsmoothed),
            'activation_percentage_unsmoothed': float(activation_percentage_unsmoothed),
            'mean_t_statistic_unsmoothed': float(np.nanmean(t_values_unsmoothed)),
            'max_t_statistic_unsmoothed': float(np.nanmax(t_values_unsmoothed)),
            'min_t_statistic_unsmoothed': float(np.nanmin(t_values_unsmoothed)),
            # General info
            'total_units': int(total_num_units),
            'positive_examples': len(dataset.positive),
            'negative_examples': len(dataset.negative),
            # Legacy fields (using smoothed for backward compatibility)
            'morans_i': float(morans_i_smoothed) if not np.isnan(morans_i_smoothed) else None,
            'p_value': float(p_value_smoothed) if not np.isnan(p_value_smoothed) else None,
            'z_score': float(z_score_smoothed) if not np.isnan(z_score_smoothed) else None,
            'num_active_units': int(num_active_smoothed),
            'activation_percentage': float(activation_percentage_smoothed),
            'mean_t_statistic': float(np.nanmean(t_values_smoothed)),
            'max_t_statistic': float(np.nanmax(t_values_smoothed)),
            'min_t_statistic': float(np.nanmin(t_values_smoothed))
        }
        
        # Save individual cluster results
        results_path = os.path.join(output_dir, f"cluster_{cluster_id}_results.json")
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save raw data for both smoothed and unsmoothed
        raw_data = {
            'smoothed': {
                't_values': t_values_smoothed.tolist(),
                'p_values': p_values_smoothed.tolist(),
                'adjusted_p_values': adjusted_p_values_smoothed.tolist(),
                'cohens_d': cohens_d_smoothed.tolist(),
                'spatial_grid_thresholded': grid_smoothed.tolist(),
                'spatial_grid_raw': raw_grid_smoothed.tolist()
            },
            'unsmoothed': {
                't_values': t_values_unsmoothed.tolist(),
                'p_values': p_values_unsmoothed.tolist(),
                'adjusted_p_values': adjusted_p_values_unsmoothed.tolist(),
                'cohens_d': cohens_d_unsmoothed.tolist(),
                'spatial_grid_thresholded': grid_unsmoothed.tolist(),
                'spatial_grid_raw': raw_grid_unsmoothed.tolist()
            }
        }
        
        raw_data_path = os.path.join(output_dir, f"cluster_{cluster_id}_raw_data.json")
        with open(raw_data_path, 'w') as f:
            json.dump(raw_data, f, indent=2)
        
        print(f"✓ Cluster {cluster_id} analysis completed successfully")
        print(f"  - Results saved to: {results_path}")
        print(f"  - Original heatmap (thresholded) saved to: {original_plot_path}")
        print(f"  - Raw smoothed heatmap saved to: {raw_smoothed_plot_path}")
        print(f"  - Comprehensive comparison saved to: {plot_path}")
        
        return results
        
    except Exception as e:
        print(f"✗ Error processing cluster {cluster_id}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def main():
    parser = argparse.ArgumentParser(description='Topographic analysis of agglomerative clustering results')
    parser.add_argument('--num-clusters', type=int, required=True, 
                       help='Number of clusters to analyze (e.g., 3, 7, 12)')
    args = parser.parse_args()
    
    num_clusters = args.num_clusters
    
    # Dynamic paths based on number of clusters
    BASE_DIR = "/mnt/upschrimpf2/scratch/lmarinov/topo-explore/agglomerative_clustering"
    CLUSTER_DIR = f"{BASE_DIR}/{num_clusters}_agglomerative_clustering/full_story_unique_sentences_clusters"
    CONFIG_PATH = "/mnt/upschrimpf2/scratch/lmarinov/unified-topography/configs/config_olmo2.yml"
    OUTPUT_DIR = f"{BASE_DIR}/{num_clusters}_agglomerative_clustering/results"
    
    # Global cortical dimensions
    global CORTICAL_WIDTH, CORTICAL_HEIGHT
    CORTICAL_WIDTH = 128
    CORTICAL_HEIGHT = 128
    
    print("="*80)
    print(f"AGGLOMERATIVE CLUSTERING TOPOGRAPHIC ANALYSIS ({num_clusters} CLUSTERS)")
    print("="*80)
    print(f"Input directory: {CLUSTER_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Load configuration
    with open(CONFIG_PATH, 'r', encoding="utf-8") as file:
        config = yaml.load(file.read(), Loader=yaml.FullLoader)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Initialize tokenizer
    print("Initializing tokenizer...")
    global tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["base-model"])
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Make tokenizer globally available for the _extract_activations function
    global dataset
    dataset = "auto"  # Set dataset type for the original localize.py compatibility
    
    # Initialize model configuration
    print("Setting up model configuration...")
    model_config = AutoConfig.from_pretrained(config["base-model"])
    model_config.config_path = CONFIG_PATH
    model_config.position_dir = config["position-dir"]
    model_config.alpha = config.get("alpha", 2.5)
    model_config.cortical_hidden_size = config.get("cortical-hidden-size", 128)
    model_config.accum = config.get("accum", "mean")  # Add accum parameter
    model_config.activation_decay = config.get("activation_decay", 0)  # Add activation_decay parameter
    model_config.tokenizer = tokenizer  # Store tokenizer in config
    
    # Load model
    print("Loading topographic model...")
    model_path = "/mnt/upschrimpf2/scratch/models/topo-olmo2-1b-sft-v7/checkpoint-46968"
    model = TopoOlmo2ForCausalLM.from_pretrained(model_path, config=model_config)
    
    print(f"Model loaded from: {model_path}")
    print(f"Position directory: {model_config.position_dir}")
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run analysis for each cluster
    all_results = []
    
    print(f"\nAnalyzing {num_clusters} clusters...")
    for cluster_id in range(num_clusters):
        result = run_cluster_analysis(cluster_id, config, model, OUTPUT_DIR, CLUSTER_DIR, num_clusters)
        if result:
            all_results.append(result)
    
    # Create summary analysis
    if all_results:
        print(f"\n{'='*60}")
        print("SUMMARY RESULTS")
        print(f"{'='*60}")
        
        # Create summary DataFrame
        summary_df = pd.DataFrame(all_results)
        
        # Sort by Moran's I (descending)
        summary_df = summary_df.sort_values('morans_i', ascending=False, na_position='last')
        
        # Display summary
        print("\nCluster Rankings by Spatial Clustering:")
        print("-" * 70)
        print(f"{'Cluster':<8} {'Smoothed':<20} {'Unsmoothed':<20} {'Active Units':<15}")
        morans_header = "Moran's I"
        print(f"{'ID':<8} {morans_header:<20} {morans_header:<20} {'(S/U)':<15}")
        print("-" * 70)
        for _, row in summary_df.iterrows():
            smoothed_str = f"{row['morans_i_smoothed']:.4f}" if row['morans_i_smoothed'] is not None else "N/A"
            unsmoothed_str = f"{row['morans_i_unsmoothed']:.4f}" if row['morans_i_unsmoothed'] is not None else "N/A"
            active_str = f"{row['activation_percentage_smoothed']:.1f}%/{row['activation_percentage_unsmoothed']:.1f}%"
            print(f"{row['cluster_id']:<8} {smoothed_str:<20} {unsmoothed_str:<20} {active_str:<15}")
        
        # Save summary
        summary_path = os.path.join(OUTPUT_DIR, "summary_results.csv")
        summary_df.to_csv(summary_path, index=False)
        
        summary_json_path = os.path.join(OUTPUT_DIR, "summary_results.json")
        with open(summary_json_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        # Create comparison visualization
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Moran's I comparison (smoothed vs unsmoothed)
        plt.subplot(2, 3, 1)
        valid_results = [r for r in all_results if r['morans_i_smoothed'] is not None]
        if valid_results:
            clusters = [r['cluster_id'] for r in valid_results]
            morans_smoothed = [r['morans_i_smoothed'] for r in valid_results]
            morans_unsmoothed = [r['morans_i_unsmoothed'] for r in valid_results]
            
            x = np.arange(len(clusters))
            width = 0.35
            plt.bar(x - width/2, morans_smoothed, width, label='Smoothed', color='lightblue')
            plt.bar(x + width/2, morans_unsmoothed, width, label='Unsmoothed', color='lightcoral')
            plt.xlabel('Cluster ID')
            plt.ylabel("Moran's I")
            plt.title("Spatial Clustering Comparison")
            plt.xticks(x, clusters)
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # Plot 2: Activation percentage comparison (smoothed)
        plt.subplot(2, 3, 2)
        clusters = [r['cluster_id'] for r in all_results]
        percentages_smoothed = [r['activation_percentage_smoothed'] for r in all_results]
        plt.bar(clusters, percentages_smoothed, color='lightblue')
        plt.xlabel('Cluster ID')
        plt.ylabel('Active Units (%)')
        plt.title('Active Units (Smoothed)')
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Activation percentage comparison (unsmoothed)
        plt.subplot(2, 3, 3)
        percentages_unsmoothed = [r['activation_percentage_unsmoothed'] for r in all_results]
        plt.bar(clusters, percentages_unsmoothed, color='lightcoral')
        plt.xlabel('Cluster ID')
        plt.ylabel('Active Units (%)')
        plt.title('Active Units (Unsmoothed)')
        plt.grid(True, alpha=0.3)
        
        # Plot 4: Sample sizes
        plt.subplot(2, 3, 4)
        pos_samples = [r['positive_examples'] for r in all_results]
        neg_samples = [r['negative_examples'] for r in all_results]
        
        x = np.arange(len(clusters))
        width = 0.35
        plt.bar(x - width/2, pos_samples, width, label='Positive (Target)', color='lightgreen')
        plt.bar(x + width/2, neg_samples, width, label='Negative (Others)', color='lightyellow')
        plt.xlabel('Cluster ID')
        plt.ylabel('Number of Examples')
        plt.title('Sample Sizes by Cluster')
        plt.xticks(x, clusters)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 5: Effect sizes comparison (mean t-statistic)
        plt.subplot(2, 3, 5)
        mean_t_smoothed = [r['mean_t_statistic_smoothed'] for r in all_results]
        mean_t_unsmoothed = [r['mean_t_statistic_unsmoothed'] for r in all_results]
        
        x = np.arange(len(clusters))
        width = 0.35
        plt.bar(x - width/2, mean_t_smoothed, width, label='Smoothed', color='lightblue')
        plt.bar(x + width/2, mean_t_unsmoothed, width, label='Unsmoothed', color='lightcoral')
        plt.xlabel('Cluster ID')
        plt.ylabel('Mean t-statistic')
        plt.title('Average Effect Size')
        plt.xticks(x, clusters)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 6: Moran's I correlation plot
        plt.subplot(2, 3, 6)
        if valid_results and len(valid_results) > 1:
            morans_smoothed = [r['morans_i_smoothed'] for r in valid_results]
            morans_unsmoothed = [r['morans_i_unsmoothed'] for r in valid_results]
            plt.scatter(morans_smoothed, morans_unsmoothed, s=100, alpha=0.7)
            for i, cluster_id in enumerate([r['cluster_id'] for r in valid_results]):
                plt.annotate(f'C{cluster_id}', (morans_smoothed[i], morans_unsmoothed[i]), 
                           xytext=(5, 5), textcoords='offset points')
            
            # Add diagonal line for reference
            min_val = min(min(morans_smoothed), min(morans_unsmoothed))
            max_val = max(max(morans_smoothed), max(morans_unsmoothed))
            plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='x=y')
            
            plt.xlabel("Moran's I (Smoothed)")
            plt.ylabel("Moran's I (Unsmoothed)")
            plt.title("Smoothing Effect on Moran's I")
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        comparison_path = os.path.join(OUTPUT_DIR, "cluster_comparison.png")
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nSummary saved to:")
        print(f"   - CSV: {summary_path}")
        print(f"   - JSON: {summary_json_path}")
        print(f"   - Comparison plot: {comparison_path}")
    
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE!")
    print(f"{'='*60}")
    print(f"Total clusters processed: {len(all_results)}")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Print final summary
    if all_results:
        best_cluster_smoothed = max(all_results, key=lambda x: x['morans_i_smoothed'] if x['morans_i_smoothed'] is not None else -999)
        best_cluster_unsmoothed = max(all_results, key=lambda x: x['morans_i_unsmoothed'] if x['morans_i_unsmoothed'] is not None else -999)
        
        print(f"\nBest spatial clustering (Smoothed): Cluster {best_cluster_smoothed['cluster_id']} "
              f"(Moran's I = {best_cluster_smoothed['morans_i_smoothed']:.4f})")
        print(f"Best spatial clustering (Unsmoothed): Cluster {best_cluster_unsmoothed['cluster_id']} "
              f"(Moran's I = {best_cluster_unsmoothed['morans_i_unsmoothed']:.4f})")
        
        # Show smoothing effect summary
        smoothing_effects = []
        for result in all_results:
            if result['morans_i_smoothed'] is not None and result['morans_i_unsmoothed'] is not None:
                effect = result['morans_i_smoothed'] - result['morans_i_unsmoothed']
                smoothing_effects.append(effect)
        
        if smoothing_effects:
            avg_smoothing_effect = np.mean(smoothing_effects)
            print(f"\nAverage smoothing effect on Moran's I: {avg_smoothing_effect:+.4f}")
            if avg_smoothing_effect > 0:
                print("→ Spatial smoothing increases spatial autocorrelation")
            else:
                print("→ Spatial smoothing decreases spatial autocorrelation")

if __name__ == "__main__":
    main()
