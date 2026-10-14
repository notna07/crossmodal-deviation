# Description: Script for holding the plotting functions for visualisations for the codebooks.
# Author: Anton D. Lautrup
# Date: 26-05-2026

import os
import time

import h5py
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

def plot_cca_projections(
        left_features_df: np.ndarray, right_features_df: np.ndarray, 
        left_weights: np.ndarray, right_weights: np.ndarray, correlations: np.ndarray
    ) -> None:
    """ Plot the projections of the two feature sets onto the CCA components."""

    fig, axes = plt.subplots(1, len(correlations), figsize=(7, 3), sharex=True, sharey=True)
    for i, ax in enumerate(axes):
        left_proj = left_features_df.values @ left_weights[:, i]
        right_proj = right_features_df.values @ right_weights[:, i]
        ax.scatter(left_proj, right_proj, alpha=0.5)
        lims = [
            np.min([ax.get_xlim(), ax.get_ylim()]),
            np.max([ax.get_xlim(), ax.get_ylim()]),
        ]
        ax.plot(lims, lims, 'r--', alpha=0.5)
        ax.set_title(f"CCA Component {i+1}\nCorrelation: {correlations[i]:.2f}", fontsize=9)
        ax.set_xlabel("Left Projection", fontsize=9)

        ax.grid(True, alpha=0.3, linestyle='--')

    axes[0].set_ylabel("Right Projection", fontsize=9)
    plt.tight_layout()
    plt.show()

def plot_weight_heatmaps(
        left_weights: np.ndarray, right_weights: np.ndarray, 
        left_feature_names: list, right_feature_names: list
    ) -> None:
    """ Plot heatmaps of the CCA weights for both feature sets, put them on the same colorbar."""
    fig, axes = plt.subplots(1, 2, figsize=(3, 2))
    
    vmin = min(left_weights.min(), right_weights.min())
    vmax = max(left_weights.max(), right_weights.max())

    sns.heatmap(left_weights, ax=axes[0], cmap="RdBu", center=0, cbar=False, vmin=vmin, vmax=vmax, 
                annot=True, fmt='.2f', annot_kws={"size": 8}, xticklabels=[f"CCA{i+1}" for i in range(left_weights.shape[1])], yticklabels=left_feature_names)

    sns.heatmap(right_weights, ax=axes[1], cmap="RdBu", center=0, cbar=False, vmin=vmin, vmax=vmax, 
                annot=True, fmt='.2f', annot_kws={"size": 8}, xticklabels=[f"CCA{i+1}" for i in range(right_weights.shape[1])], yticklabels=right_feature_names)
    axes[0].set_title("Left Feature Weights", fontsize=9)
    axes[1].set_title("Right Feature Weights", fontsize=9)

    plt.tight_layout()
    plt.show()

def plot_shuffle_experiment_plots(result_dict, num_repeats):
    """ Plot the results of the shuffle experiment, showing how the XMD and MI metrics change with 
    increasing shuffle level. This corresponds to Figure 2 in the paper.
    """
    fig, axes = plt.subplots(1, len(result_dict), figsize=(7, 2), sharey=True)
    for i, ((view_left, view_right), (shuffle_levels, (difference_metrics_cca, difference_metrics_mi, difference_metrics_corr_diff),_,_)) in enumerate(result_dict.items()):
        df_results = pd.DataFrame({
            "Shuffle Level": np.tile(shuffle_levels, 3*num_repeats),
            "Difference Metric": np.concatenate([difference_metrics_cca.flatten(), difference_metrics_mi.flatten(), difference_metrics_corr_diff.flatten()]),
            "Metric": ["XMD"] * len(difference_metrics_cca.flatten()) + ["MI"] * len(difference_metrics_mi.flatten()) + ["Corr"] * len(difference_metrics_corr_diff.flatten())
        })

        sns.lineplot(data=df_results, x="Shuffle Level", y="Difference Metric", hue="Metric", marker='o', ax=axes[i], legend=i==0)
        if i == 0:
            axes[i].get_legend().set_title("")
        axes[i].plot([0, 1], [0, 1], color='gray', linestyle='--', alpha=0.5, linewidth=1)
        axes[i].annotate(f"{view_left} vs. {view_right}", fontsize=8, xy=(0.03, 0.9), xycoords='axes fraction')
        axes[i].set_xlabel("Shuffle Level", fontsize=8)
        axes[i].set_xticks(np.linspace(0, 1, 6))
        if i == 0:
            axes[i].set_ylabel(r"Difference $\leftarrow$", fontsize=8)
            # manually adjust the position of the legend to avoid overlap with title annotation
            axes[i].legend(loc='upper left', bbox_to_anchor=(0.0, 0.86))
        else:
            axes[i].set_ylabel("")
        axes[i].minorticks_on()
        axes[i].xaxis.set_tick_params(which='minor', bottom=False)
        axes[i].grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout(w_pad=0.5)
    plt.savefig("figures/xmd_measure_vs_shuffle_level.pdf", dpi=300)

def plot_weights_and_loadings(result_dict, which="loadings"):
    """For each view pair, plot the CCA weights and loadings for the source data."""
    feature_dims = {
        "Tabular": 5,
        "Image": 3,
        "Time-Series": 3
    }
    
    # Build width ratios to account for different feature dimensions and add buffer space
    width_ratios = []
    for view_left, view_right in result_dict.keys():
        left_dim = feature_dims[view_left]
        right_dim = feature_dims[view_right]
        width_ratios.extend([left_dim, right_dim, 1])  # 0.5 is buffer space
    
    width_ratios = width_ratios[:-1]
    
    fig = plt.figure(figsize=(7, 1.8))
    gs = GridSpec(1, len(width_ratios), figure=fig, width_ratios=width_ratios, wspace=0.15, hspace=0.3, left=0.05, right=0.95, top=0.9, bottom=0.1)

    col_idx = 0
    for (view_left, view_right), (_, _, (left_weights, right_weights), (left_loadings, right_loadings)) in result_dict.items():
        left_to_plot = left_weights if which == "weights" else left_loadings
        right_to_plot = right_weights if which == "weights" else right_loadings

        left_to_plot = np.clip(left_to_plot, -1, 1)
        right_to_plot = np.clip(right_to_plot, -1, 1)

        ax_left = fig.add_subplot(gs[0, col_idx])
        ax_right = fig.add_subplot(gs[0, col_idx+1])

        if view_left == "Tabular":
            left_feature_names = ['T1', 'T2', 'T3', 'T4', 'T5']
        elif view_left == "Image":
            left_feature_names = ['I1', 'I2', 'I3']
        elif view_left == "Time-Series":
            left_feature_names = ['S1', 'S2', 'S3']
        if view_right == "Tabular":
            right_feature_names = ['T1', 'T2', 'T3', 'T4', 'T5']
        elif view_right == "Image":
            right_feature_names = ['I1', 'I2', 'I3']
        elif view_right == "Time-Series":
            right_feature_names = ['S1', 'S2', 'S3']

        palette = "vlag_r"
        
        g = sns.heatmap(left_to_plot.T, ax=ax_left, cmap=palette, center=0, cbar=False, vmin=-1, vmax=1, 
                annot=True, fmt='.2f', annot_kws={"size": 6}, square=True, xticklabels=left_feature_names)
        h = sns.heatmap(right_to_plot.T, ax=ax_right, cmap=palette, center=0, cbar=False, vmin=-1, vmax=1,
                annot=True, fmt='.2f', annot_kws={"size": 6}, square=True, xticklabels=right_feature_names)
        g.set_yticklabels([f"C{i+1}" for i in range(left_to_plot.shape[1])], rotation=0)
        h.set_yticklabels(["" for i in range(right_to_plot.shape[1])], rotation=0)  # Hide y-tick labels for right plot

        col_idx += 3  # Move to next pair (left + right + buffer)
    plt.savefig(f"figures/cca_{which}_heatmaps.pdf", dpi=300)

def plot_cca_projections_grid(source_corrs_cut: np.ndarray, left_weights: np.ndarray, right_weights: np.ndarray, 
                              source_proj_left: np.ndarray, source_proj_right: np.ndarray, 
                              left_features_df: pd.DataFrame, right_features_df: pd.DataFrame, 
                              shuffle_levels: np.ndarray, xmd_results: np.ndarray) -> None:
    """ Plot the CCA component projections across different shuffle levels. 
    This corresponds to Figure 2a in the paper, showing how the projections of the two views onto 
    the CCA components change as we increase the shuffle level, thus breaking the cross-modal structure. 
    """

    fig, axes = plt.subplots(len(shuffle_levels), len(source_corrs_cut), figsize=(6, 2*len(shuffle_levels)), sharex=True, sharey=True)
    
    for i in range(len(shuffle_levels)):
        shuffle_level = shuffle_levels[i]
        left_features_df_shuffled = left_features_df.copy()
        n_rows_to_shuffle = int(shuffle_level * len(left_features_df))
        indices_to_shuffle = np.random.choice(left_features_df.index, size=n_rows_to_shuffle, replace=False)
        left_features_df_shuffled.loc[indices_to_shuffle] = left_features_df_shuffled.loc[indices_to_shuffle].sample(frac=1).values
        
        diff, query_corrs = xmd_results[shuffle_level]

        for j in range(len(source_corrs_cut)):
            left_proj = left_features_df_shuffled.values @ left_weights[:, j]
            right_proj = right_features_df.values @ right_weights[:, j]
            
            axes[i, j].scatter(source_proj_left[:, j], source_proj_right[:, j], alpha=0.5, s=10, color='blue')
            axes[i, j].scatter(left_proj, right_proj, alpha=0.5, s=10, color='red')
            lims = [[4, 4], [-4, 4]]
            axes[i, j].plot(lims, lims, 'r--', alpha=0.5)
            axes[i, j].grid(True, alpha=0.3, linestyle='--')
            axes[i, j].minorticks_on()

            axes[i, j].annotate(f"s. corr: {source_corrs_cut[j]:.2f}\nq. corr: {query_corrs[j]:.2f}", xy=(0.94, 0.18), xycoords='axes fraction', ha='right', va='top', fontsize=7, bbox=dict(facecolor='white', edgecolor='lightgrey', boxstyle='round, pad=0.5'))

            if i == 0:
                axes[i, j].set_title(f"CCA Component {j+1}", fontsize=9, loc='left')
            if i == len(shuffle_levels) - 1:
                axes[i, j].set_xlabel("Left Projection")

            if j == 0:
                axes[i, j].annotate(f"Shuffle level: {shuffle_level:.1f}\nXMD: {diff:.2f}", xy=(0.02, 0.98), xycoords='axes fraction', ha='left', va='top', fontsize=9)
                axes[i, j].set_ylabel("Right Projection")
            
            if i == 0 and j == 1:
                axes[i, j].legend(["Source Projection", "Query Projection"], loc='upper left', fontsize=8)
    
    plt.tight_layout(w_pad=0.3, h_pad=0.3)
    plt.savefig("figures/cca_projections_shuffle_levels.pdf", dpi=300)

def plot_cca_projections_single_row(source_corrs_cut: np.ndarray, query_corrs: np.ndarray, source_proj_left: np.ndarray, source_proj_right: np.ndarray,
        query_proj_left: np.ndarray, query_proj_right: np.ndarray, xmd_diff: float
    ) -> None:
    """ Plot the projections of the two feature sets onto the CCA components."""
    fig, axes = plt.subplots(1, len(source_corrs_cut), figsize=(6, 2.3), sharex=True, sharey=True)
    for i in range(len(source_corrs_cut)):
        
        axes[i,].scatter(source_proj_left[:, i], source_proj_right[:, i], alpha=0.5, s=10, color='blue')
        axes[i].scatter(query_proj_left[:, i], query_proj_right[:, i], alpha=0.5, s=10, color='red')
        lims = [ [4,-4], [4,4]]
        axes[i].plot(lims, lims, 'r--', alpha=0.5)
        axes[i].grid(True, alpha=0.3, linestyle='--')
        axes[i].minorticks_on()

        axes[i].annotate(f"s. corr: {source_corrs_cut[i]:.2f}\nq. corr: {query_corrs[i]:.2f}", xy=(0.94, 0.18), xycoords='axes fraction', ha='right', va='top', fontsize=8, bbox=dict(facecolor='white', edgecolor='lightgrey', boxstyle='round, pad=0.5'))

        axes[i].set_title(f"CCA Component {i+1}", fontsize=9, loc='left', pad=0)
        axes[i].set_xlabel("Left Projection", fontsize=9)
        if i == 0:
            axes[i].annotate(f"XMD: {xmd_diff:.2f}", xy=(0.02, 0.98), xycoords='axes fraction', ha='left', va='top', fontsize=9)
            axes[i].set_ylabel("Right Projection", fontsize=9)


    # plot the legend in the top of the figure
    plt.tight_layout(w_pad=0.3, h_pad=0.3)
    plt.savefig("figures/cca_projections_yellow_circles.pdf", dpi=300)
    plt.show()

def plot_feature_extraction_results(
        result_dict: dict, num_repeats: int, shuffle_levels: np.ndarray, palette: str = "tab10", 
        fig_title: str = "Left vs Right View Feature Representations", 
        save_fig: bool = False, save_path: str = "xmd_by_feature_extraction_vs_shuffle_level", save_format: str = "pdf"):
    """ Plot the results of the feature extraction comparison vs. shuffle level. 
    In the paper, namely, Figure 3a and 3b, as well as appendix figures for parameter searches for the different feature extraction methods.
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

    axes[1].set_title(fig_title, fontsize=9)
    axes[1].set_xlabel("Shuffle Level", fontsize=9)
    axes[1].set_ylabel(r"XMD $\leftarrow$", fontsize=9)

    handles, labels = axes[1].get_legend_handles_labels()
    modified_labels = []
    for label, preprocessor in zip(labels, result_dict.keys()):
        modified_label = label + ": " + ', '.join([f'{c:.2f}' for c in result_dict[preprocessor]['source_corrs']])
        if len(modified_label) > 48:
            modified_label = modified_label[:45] + "..."
        modified_labels.append(modified_label)

    legend = axes[0].legend(handles=handles, labels=modified_labels, loc='upper center', frameon=False, fontsize=9, title="Feature Representation", 
                            alignment='left', title_fontsize=9, bbox_to_anchor=(0.5, 1))
    axes[1].get_legend().remove()  # Remove the legend from the plot panel

    plt.tight_layout()
    if save_fig:
        plt.savefig(save_path+ f".{save_format}", dpi=300)
    else:
        plt.show()

def plot_ecg_samples(ecg_samples):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4), sharex=True, sharey=True)
    for i in range(10):
        row = i // 5
        col = i % 5
        axes[row, col].grid(True, linestyle="--", alpha=0.6)
        axes[row, col].plot(ecg_samples[i])
        if row == 1:
            axes[row, col].set_xlabel("Time (ms)")
        if col == 0:
            axes[row, col].set_ylabel("Voltage (mV)")

    plt.tight_layout(w_pad=0.5, h_pad=0.5)
    plt.show()

def plot_img_samples(imgs):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for i in range(10):
        ax = axes[i // 5, i % 5]
        ax.imshow(np.clip(imgs[i] * 255.0, 0, 255).astype(np.uint8))
        ax.axis("off")
    plt.tight_layout(w_pad=0.5, h_pad=1.5)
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
    ax_prob_pos.set_xlabel("Predicted probability", fontsize=9)
    ax_prob_pos.set_ylabel("Count", fontsize=9)
    ax_prob_pos.legend(fontsize=9)
    ax_prob_pos.grid(axis='y', alpha=0.5)
    
    ax_prob_neg = fig.add_subplot(gs[2, 1], sharey=ax_prob_pos)
    ax_prob_neg.hist(all_probs[all_labels == 0], bins=bins, alpha=0.6, color='tab:orange', label='Mismatched Pairs (Y=0)')
    ax_prob_neg.set_xlabel("Predicted probability", fontsize=9)
    ax_prob_neg.legend(fontsize=9)
    ax_prob_neg.grid(axis='y', alpha=0.5)
    
    if name is None:
        name = f'calibration_curve_{int(time.time())}'
    
    plt.tight_layout()
    if save_fig:
        plt.savefig(f'{save_dir}/{name}.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Calibration curve saved to {save_dir}/{name}.png')


def plot_ptbxl_parallelplot(results_df: pd.DataFrame, 
                            metric_names: dict, 
                            model_names: dict, 
                            save_path: str = "figures/ptbxl_parallelplot.pdf",
                            save_fig: bool = True):
    """
    Create a parallel coordinates plot for PTB-XL evaluation metrics across different models.
    
    Args:
        results_df: DataFrame with evaluation results (must have a 'model' column and metric columns)
        metric_names: Dictionary mapping metric column names to display names
        model_names: Dictionary mapping model names to display names
        save_path: Path to save the figure
        save_fig: Whether to save the figure
    
    Returns:
        fig, ax: The matplotlib figure and axes objects
    """
    
    # Prepare data: drop repetition column if present and aggregate by model
    res = results_df.drop(columns=['repetition'], errors='ignore')
    
    fig, ax = plt.subplots(figsize=(4, 3))
    pd.plotting.parallel_coordinates(
        res, "model", 
        color=['darkslategrey', 'tab:blue', 'tab:orange', 'tab:green', 'tab:pink'], 
        alpha=0.8, ax=ax
    )

    # Increase the width of the test data line to make it more visible
    for line in ax.get_lines():
        if line.get_color() == 'darkslategrey':
            line.set_linewidth(2.5)
            line.set_alpha(1.0)

    ax.set_xticklabels(
        [metric_names.get(m, m) for m in res.columns if m != 'model'], 
        rotation=35, ha='right'
    )

    # Adjust xlim to avoid cutting off the first and last labels
    ax.set_xlim(-0.2, len(res.columns) - 1.8)

    # Highlight the first two metrics (tabular modality)
    ax.axvspan(-0.5, 1.5, color='grey', alpha=0.1, zorder=3)
    ax.text(0.14, 0.97, 'tabular', transform=ax.transAxes, fontsize=7, 
            color='grey', ha='center', bbox=dict(boxstyle="round, pad=0.0", 
            edgecolor='none', facecolor='white'), zorder=2)

    # Highlight the last two metrics (time-series modality)
    ax.axvspan(len(res.columns) - 3.5, len(res.columns) - 0.5, color='grey', alpha=0.1, zorder=3)
    ax.text(0.87, 0.97, 'time-series', transform=ax.transAxes, fontsize=7, 
            color='grey', ha='center', bbox=dict(boxstyle="round, pad=0.0", 
            edgecolor='none', facecolor='white'), zorder=2)

    # Highlight the middle metrics (cross-modal)
    ax.text(0.50, 0.97, 'cross-modal', transform=ax.transAxes, fontsize=7, 
            color='grey', ha='center', bbox=dict(boxstyle="round, pad=0.0", 
            edgecolor='none', facecolor='white'), zorder=2)
    
    ax.hlines(y=0, xmin=0, xmax=len(res.columns) - 2, colors='grey', linestyles='dashed')
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.minorticks_on()
    ax.invert_yaxis()
    
    # Hide axis ticks but keep labels
    ax.tick_params(axis='x', which='both', bottom=False)
    ax.tick_params(axis='y', which='both', left=False)

    # Style the subplot spines
    for spine in ax.spines.values():
        spine.set_color('grey')
        spine.set_alpha(0.3)

    # Map legend labels to descriptive names
    handles, labels = ax.get_legend_handles_labels()
    new_labels = [model_names.get(label, label) for label in labels]
    ax.legend(handles, new_labels, loc='lower left', fontsize=8, edgecolor='darkgrey', frameon=True)
    
    plt.tight_layout()
    if save_fig:
        plt.savefig(save_path, bbox_inches='tight')
    
    return fig, ax


def plot_ptbxl_series_samples(series_test: np.ndarray = None, 
                              model_names: dict = None, 
                              results_dir: str = "results",
                              sample_indices: list = None,
                              save_path: str = "figures/ptbxl_series_samples.pdf",
                              save_fig: bool = True):
    """
    Create a plot showing time-series samples from each generative model.
    
    Args:
        series_test: Test series data array (used for 'holdout' model).
                    If None, 'holdout' row will be skipped.
        model_names: Dictionary mapping model names to display names.
                    If None, model keys will be used as-is.
        results_dir: Directory containing the model results HDF5 files
        sample_indices: List of sample indices to plot. Defaults to [0, 1, 2, 3, 4]
        save_path: Path to save the figure
        save_fig: Whether to save the figure
    
    Returns:
        fig, axes: The matplotlib figure and axes objects
    """
    if model_names is None:
        model_names = {}
    
    if sample_indices is None:
        sample_indices = list(range(5))
    
    models = list(model_names.keys())
    colors = ['darkslategrey', 'tab:blue', 'tab:orange', 'tab:green', 'tab:pink']
    
    fig, axes = plt.subplots(len(models), len(sample_indices), 
                             figsize=(3, 3.3), sharex=True, sharey=True)
    
    for i, model in enumerate(models):
        if model == 'holdout':
            if series_test is None:
                continue
            ts_syn = series_test
        else:
            with h5py.File(f"{results_dir}/ptbxl_{model}.h5", "r") as f:
                ts_syn = f["time_series/generated_1"][:]
        
        for j, sample_idx in enumerate(sample_indices):
            axes[i, j].plot(ts_syn[sample_idx], label=f"{model_names[model]} Sample {sample_idx+1}", 
                           color=colors[i])
            axes[i, j].hlines(y=[-1, -0.5, 0, 0.5, 1], xmin=0, xmax=ts_syn.shape[1], 
                             colors='grey', linestyles='dashed', alpha=0.5, linewidth=0.5)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            
            # Style the subplot spines
            for spine in axes[i, j].spines.values():
                spine.set_color('grey')
                spine.set_alpha(0.3)
            
            if i == len(models) - 1:
                axes[i, j].set_xlabel("ms", fontsize=7)
            if j == 0:
                axes[i, j].set_ylabel("mV", fontsize=7)

    plt.tight_layout(w_pad=0, h_pad=0.5, pad=0.5)
    if save_fig:
        plt.savefig(save_path, bbox_inches='tight')
    
    return fig, axes


def plot_sample_size_grid(results, N_SAMPLES, N_FEATURES, LEFT_VIEW_PERCENTAGE,
                      methods=None, ylabel="Normalized Metric",
                      jitter_width=0.12, point_size=50, point_alpha=0.1,
                      subplot_size=(4, 4), savepath=None,
                      fontsize=14, title_fontsize=None, tick_fontsize=None,
                      label_fontsize=None, legend_fontsize=None, separate_legend_save=True):
    """
    results : dict[str, np.ndarray]
        Each array has shape (len(N_SAMPLES), len(N_FEATURES),
        len(LEFT_VIEW_PERCENTAGE), N_RUNS).
    N_SAMPLES, N_FEATURES, LEFT_VIEW_PERCENTAGE : sequences
        The grid values used to build `results`.
    methods : list[str] or None
        Which keys of `results` to plot, and in what order on the x-axis.
        Defaults to all keys of `results`.
    fontsize : int
        Base font size; individual elements (title/labels/ticks/legend)
        default to this unless overridden explicitly.
    separate_legend_save : bool
        If True, saves a separate legend figure for the sample sizes, which can be used
        to create a more readable plot.
    """
    if methods is None:
        methods = list(results.keys())

    # Resolve individual font sizes, falling back to the base fontsize
    title_fontsize = title_fontsize or fontsize
    tick_fontsize = tick_fontsize or fontsize
    label_fontsize = label_fontsize or fontsize
    legend_fontsize = legend_fontsize or fontsize

    n_methods = len(methods)
    n_samp = len(N_SAMPLES)
    n_feat = len(N_FEATURES)
    n_lvp = len(LEFT_VIEW_PERCENTAGE)

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    group_width = 0.8
    offsets = np.linspace(-group_width / 2, group_width / 2, n_samp)

    nrows, ncols = n_feat, n_lvp
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(subplot_size[0] * ncols, subplot_size[1] * nrows),
        squeeze=False, sharey=True, sharex=True
    )

    rng = np.random.default_rng(0)

    def fmt_label(n):
        exp = int(round(np.log10(n))) if n > 0 else None
        if exp is not None and 10 ** exp == n:
            return f"$10^{{{exp}}}$"
        return str(n)

    for fi, feat in enumerate(N_FEATURES):
        for li, lvp in enumerate(LEFT_VIEW_PERCENTAGE):
            ax = axes[fi, li]
            ax.grid(axis='y', linestyle="--", alpha=0.5)
            ax.minorticks_on()
            ax.xaxis.set_tick_params(which='minor', bottom=False)
            for mi, method in enumerate(methods):
                arr_full = results[method]  # (n_samp, n_feat, n_lvp, n_runs)
                for si in range(n_samp):
                    arr = arr_full[si, fi, li, :].ravel()
                    x_center = mi + offsets[si]
                    color = colors[si % len(colors)]

                    jitter = rng.uniform(-jitter_width, jitter_width, size=arr.shape[0])
                    ax.scatter(x_center + jitter, arr,
                               s=point_size, color=color, alpha=point_alpha,
                               linewidths=0, zorder=2)

                    mean = np.mean(arr)
                    std = np.std(arr)
                    ax.errorbar(x_center, mean, yerr=std,
                                fmt='_', color=color, markersize=5,
                                markeredgewidth=1.5, elinewidth=1.5, capsize=1,
                                zorder=3)

            ax.set_xticks(range(n_methods))
            ax.set_xticklabels(methods, fontsize=tick_fontsize-1)
            ax.tick_params(axis='y', labelsize=tick_fontsize)

            ax.annotate(fr"$|X\cup Y|$ = {feat}""\n"fr"$|X|$ = {int(lvp*feat)}", 
                        xy=(0.05, 0.95), xycoords='axes fraction', fontsize=title_fontsize-1, linespacing=0.8,
                        ha='left', va='top', bbox=dict(facecolor='white', edgecolor='lightgrey', boxstyle='round, pad=0.2'))
            
            ax.set_ylim(-0.02, 1.02)
            if li == 0:
                ax.set_ylabel(ylabel, fontsize=label_fontsize)

    # Single shared legend for sample sizes
    handles = [plt.Line2D([0], [0], marker='o', linestyle='', color=colors[i % len(colors)],
                          markersize=5, alpha=0.9)
               for i in range(n_samp)]
    labels = [fmt_label(s) for s in N_SAMPLES]
    if not separate_legend_save:
        legend = fig.legend(handles, labels, title="sample size", loc='upper center', 
                    ncol=n_samp, frameon=True, bbox_to_anchor=(0.5, 1.07), borderpad=0.5,
                    fontsize=legend_fontsize-1)
        legend.get_title().set_fontsize(legend_fontsize)
    else:
        legend_fig, legend_ax = plt.subplots(figsize=(2, 0.4))
        legend_ax.axis('off')
        legend = legend_ax.legend(handles, labels, title="sample size", loc='center', 
                    ncol=n_samp, frameon=True, borderpad=0.5,
                    fontsize=legend_fontsize-1)
        legend.get_title().set_fontsize(legend_fontsize)
        if savepath:
            legend_fig.savefig(savepath.replace(".pdf", "_legend.pdf"), dpi=150, bbox_inches='tight')
        plt.close(legend_fig)

    fig.tight_layout(pad=0.5, rect=[0, 0, 1, 0.95])

    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')

    return fig, axes

def load_sample_size_results(csv_path, metric_cols=None,
                           n_samples_col="n_samples",
                           query_frac_col="query_frac",
                           n_features_col="n_features",
                           lvp_col="left_view_pct",
                           run_col="run"):
    """
    Reads a long-format CSV with columns like:
        n_samples, query_frac, n_features, left_view_pct, run, MI, CORR, XMD, ...
    and builds the `results` dict + grid sequences expected by
    `plot_sample_size_grid`.

    Returns
    -------
    results : dict[str, np.ndarray]
        Each array has shape (n_samp, n_feat, n_lvp, n_runs).
    N_SAMPLES, QUERY_FRAC, N_FEATURES, LEFT_VIEW_PERCENTAGE : sorted np.ndarray
        The unique grid values found in the CSV, sorted ascending.
    """
    df = pd.read_csv(csv_path)

    if metric_cols is None:
        non_metric = {n_samples_col, query_frac_col, n_features_col, lvp_col, run_col, "Unnamed: 0"}
        metric_cols = [c for c in df.columns if c not in non_metric]

    N_SAMPLES = np.sort(df[n_samples_col].unique())
    QUERY_FRAC = np.sort(df[query_frac_col].unique())
    N_FEATURES = np.sort(df[n_features_col].unique())
    LEFT_VIEW_PERCENTAGE = np.sort(df[lvp_col].unique())
    runs = np.sort(df[run_col].unique())

    samp_idx = {v: i for i, v in enumerate(N_SAMPLES)}
    frac_idx = {v: i for i, v in enumerate(QUERY_FRAC)}
    feat_idx = {v: i for i, v in enumerate(N_FEATURES)}
    lvp_idx = {v: i for i, v in enumerate(LEFT_VIEW_PERCENTAGE)}
    run_idx = {v: i for i, v in enumerate(runs)}

    shape = (len(N_SAMPLES), len(QUERY_FRAC), len(N_FEATURES), len(LEFT_VIEW_PERCENTAGE), len(runs))

    results = {m: np.full(shape, np.nan) for m in metric_cols}

    si = df[n_samples_col].map(samp_idx).to_numpy()
    qi = df[query_frac_col].map(frac_idx).to_numpy()
    fi = df[n_features_col].map(feat_idx).to_numpy()
    li = df[lvp_col].map(lvp_idx).to_numpy()
    ri = df[run_col].map(run_idx).to_numpy()

    for m in metric_cols:
        results[m][si, qi, fi, li, ri] = df[m].to_numpy()

    return results, N_SAMPLES, QUERY_FRAC, N_FEATURES, LEFT_VIEW_PERCENTAGE

def select_sample_size_grid_subset(results, N_SAMPLES, QUERY_FRAC, N_FEATURES, LEFT_VIEW_PERCENTAGE,
                        n_samples_subset=None, qfrac_subset=None, n_features_subset=None,
                        lvp_subset=None):
    """
    Filters the full grid down to only the requested values along each axis.
    Pass None for any axis to keep all of its values.

    n_samples_subset, n_features_subset, lvp_subset : sequence or None
        The specific values you want to plot, e.g. n_samples_subset=[10, 100, 1000].
        Values must exist in N_SAMPLES / N_FEATURES / LEFT_VIEW_PERCENTAGE.

    Returns
    -------
    results_sub : dict[str, np.ndarray]
        Same keys as `results`, but each array sliced down to the requested subset.
    N_SAMPLES_sub, N_FEATURES_sub, LEFT_VIEW_PERCENTAGE_sub : np.ndarray
        The filtered, sorted grid values (in the order they'll appear on the plot).
    """
    def resolve_idx(full_values, subset):
        if subset is None:
            return np.arange(len(full_values)), np.asarray(full_values)
        subset_sorted = np.sort(np.asarray(subset))
        idx = []
        for v in subset_sorted:
            matches = np.where(np.isclose(full_values, v))[0]
            if len(matches) == 0:
                raise ValueError(f"Value {v} not found in grid values {full_values}")
            idx.append(matches[0])
        return np.array(idx), subset_sorted

    samp_idx, N_SAMPLES_sub = resolve_idx(N_SAMPLES, n_samples_subset)
    frac_idx, QUERY_FRAC_sub = resolve_idx(QUERY_FRAC, qfrac_subset)
    feat_idx, N_FEATURES_sub = resolve_idx(N_FEATURES, n_features_subset)
    lvp_idx, LEFT_VIEW_PERCENTAGE_sub = resolve_idx(LEFT_VIEW_PERCENTAGE, lvp_subset)

    results_sub = {}
    for m, arr in results.items():
        sub = arr[samp_idx, :, :, :, :]
        sub = sub[:, frac_idx, :, :, :]
        sub = sub[:, :, feat_idx, :, :]
        sub = sub[:, :, :, lvp_idx, :]
        results_sub[m] = sub

    return results_sub, N_SAMPLES_sub, QUERY_FRAC_sub, N_FEATURES_sub, LEFT_VIEW_PERCENTAGE_sub


