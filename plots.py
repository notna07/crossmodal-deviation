# Description: Script for holding the plotting functions for visualisations for the codebooks.
# Author: Anton D. Lautrup
# Date: 26-05-2026

import os
import time

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.gridspec import GridSpec
from sklearn.calibration import CalibrationDisplay
    
plt.rcParams.update({
    "font.family": 'serif',
    "font.size": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def plot_feature_extraction_results(
        result_dict: dict, num_repeats: int, shuffle_levels: np.ndarray, palette: str = "tab10", 
        fig_title: str = "Left vs Right View Feature Representations", 
        save_fig: bool = False, save_path: str = "xmd_by_feature_extraction_vs_shuffle_level", save_format: str = "pdf"):
    """ Plot the results of the feature extraction comparison vs. shuffle level. 
    In the paper, namely, Figure X and Y, as well as appendix figures for parameter searches for the different feature extraction methods.
    """
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.6))
    axes[0].axis('off')
    
    df_results = pd.DataFrame({
        "Difference Metric": np.concatenate([result['results'][1].flatten() for result in result_dict.values()]),
        "Shuffle Level": np.concatenate([np.tile(result['results'][0], num_repeats) for result in result_dict.values()]),
        "Preprocessor": np.concatenate([[name] * num_repeats * len(result['results'][0]) for name, result in result_dict.items()])
    })
    sns.lineplot(data=df_results, x="Shuffle Level", y="Difference Metric", marker='o', ax=axes[1], hue="Preprocessor", style="Preprocessor", palette = palette)

    axes[1].minorticks_on()
    # axes[1].xaxis.set_tick_params(which='minor', bottom=False)
    axes[1].tick_params(axis='both', which='major', labelsize=7)
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].plot(shuffle_levels, shuffle_levels, color='gray', linestyle='--', alpha=0.5, linewidth=1)

    axes[1].set_title(fig_title, fontsize=8)
    axes[1].set_xlabel("Shuffle Level", fontsize=8)
    axes[1].set_ylabel(r"Cross-Modal Deviation $\leftarrow$", fontsize=8)

    handles, labels = axes[1].get_legend_handles_labels()
    modified_labels = []
    for label, preprocessor in zip(labels, result_dict.keys()):
        modified_label = label + ": " + ', '.join([f'{c:.2f}' for c in result_dict[preprocessor]['source_corrs']])
        if len(modified_label) > 48:
            modified_label = modified_label[:45] + "..."
        modified_labels.append(modified_label)

    legend = axes[0].legend(handles=handles, labels=modified_labels, loc='upper center', frameon=False, fontsize=8, title="Feature Representation", 
                            alignment='left', title_fontsize=8, bbox_to_anchor=(0.5, 1))
    axes[1].get_legend().remove()  # Remove the legend from the plot panel

    plt.tight_layout()
    if save_fig:
        plt.savefig(save_path+ f".{save_format}", dpi=300)
    else:
        plt.show()

def plot_calibration_curve(model: object,
                           tab_data: np.ndarray,
                           ts_data: np.ndarray,
                           batch_size: int = 64,
                           save_dir: str = '.',
                           name: str = None,
                           save_fig: bool = True,
                           device: str = None):
    """
    Plot calibration curve and prediction distributions for TabXTS_Validator.
    
    Args:
        model: TabXTS_Validator instance (should be in eval mode)
        tab_data: Tabular data array
        ts_data: Time-series data array
        batch_size: Batch size for dataloaders
        save_dir: Directory to save figure
        name: Name for saved figure
        save_fig: Whether to save the figure
        device: Device to use ('cuda' or 'cpu'). If None, automatically selected.
    """
    import torch
    from models.dgmm import build_multimodal_validator_dataset

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if not os.path.exists(save_dir) and save_fig:
        os.makedirs(save_dir)
    
    # Build dataloaders
    train_dl, test_dl = build_multimodal_validator_dataset(tab_data, ts_data, batch_size=batch_size)
    
    model.eval()
    model.to(device)
    
    # Get predictions for all data
    all_probs, all_labels = [], []
    with torch.no_grad():
        for tab, ts, y in train_dl:
            tab, ts, y = tab.to(device), ts.to(device), y.to(device)
            logits = model(tab, ts)
            probs = torch.sigmoid(logits).cpu()
            all_probs.append(probs)
            all_labels.append(y.cpu())
        
        for tab, ts, y in test_dl:
            tab, ts, y = tab.to(device), ts.to(device), y.to(device)
            logits = model(tab, ts)
            probs = torch.sigmoid(logits).cpu()
            all_probs.append(probs)
            all_labels.append(y.cpu())
    
    all_probs = torch.cat(all_probs).numpy()
    all_labels = torch.cat(all_labels).numpy()
    
    # Create figure with calibration curve and probability distributions
    fig = plt.figure(figsize=(6, 6))
    gs = GridSpec(3, 2)
    
    ax_cal = fig.add_subplot(gs[0:2, :])
    
    # Plot calibration curve
    CalibrationDisplay.from_predictions(
        all_labels,
        all_probs,
        n_bins=10,
        color='tab:blue',
        strategy='uniform',
        ax=ax_cal,
        name='Validator'
    )
    
    ax_cal.grid(True, alpha=0.5)
    
    # Plot probability distributions with matching bin widths
    bins = np.linspace(0, 1, 21)  # 20 equal-width bins from 0 to 1
    
    ax_prob_pos = fig.add_subplot(gs[2, 0])
    ax_prob_pos.hist(all_probs[all_labels == 1], bins=bins, alpha=0.6, label='Correct Pairs (Y=1)', color='tab:blue')
    ax_prob_pos.set_xlabel("Predicted probability", fontsize=8)
    ax_prob_pos.set_ylabel("Count", fontsize=8)
    ax_prob_pos.legend(fontsize=8)
    ax_prob_pos.grid(axis='y', alpha=0.5)
    
    ax_prob_neg = fig.add_subplot(gs[2, 1], sharey=ax_prob_pos)
    ax_prob_neg.hist(all_probs[all_labels == 0], bins=bins, alpha=0.6, color='tab:orange', label='Mismatched Pairs (Y=0)')
    ax_prob_neg.set_xlabel("Predicted probability", fontsize=8)
    ax_prob_neg.legend(fontsize=8)
    ax_prob_neg.grid(axis='y', alpha=0.5)
    
    if name is None:
        name = f'calibration_curve_{int(time.time())}'
    
    plt.tight_layout()
    if save_fig:
        plt.savefig(f'{save_dir}/{name}.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Calibration curve saved to {save_dir}/{name}.png')