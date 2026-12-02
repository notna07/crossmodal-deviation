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
from matplotlib.patches import Rectangle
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
    plt.savefig("figures/figure3_xmd_measure_vs_shuffle_level.pdf", dpi=300)

def plot_weights_and_loadings(result_dict, which="loadings"):
    """For each view pair, plot the CCA weights and loadings for the source data. This corresponds to supporting figures Figure 2b and 2c in the paper."""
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

        if {which} == "weights":
            plt.savefig(f"figures/figure3b_cca_weights_heatmaps.pdf", dpi=300)
        elif {which} == "loadings":
            plt.savefig(f"figures/figure3c_cca_loadings_heatmaps.pdf", dpi=300)

def plot_cca_projections_grid(source_corrs_cut: np.ndarray, left_weights: np.ndarray, right_weights: np.ndarray, 
                              source_proj_left: np.ndarray, source_proj_right: np.ndarray, 
                              left_features_df: pd.DataFrame, right_features_df: pd.DataFrame, 
                              shuffle_levels: np.ndarray, xmd_results: np.ndarray) -> None:
    """ Plot the CCA component projections across different shuffle levels. 
    This corresponds to Figure 3a in the paper, showing how the projections of the two views onto 
    the CCA components change as we increase the shuffle level, thus breaking the cross-modal structure. 
    """

    fig, axes = plt.subplots(len(shuffle_levels), len(source_corrs_cut), figsize=(7, 1.6*len(shuffle_levels)), sharex=True, sharey=True)
    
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

            axes[i, j].annotate(f"s. corr: {source_corrs_cut[j]:.2f}\nq. corr: {query_corrs[j]:.2f}", xy=(0.94, 0.22), xycoords='axes fraction', ha='right', va='top', bbox=dict(facecolor='white', edgecolor='lightgrey', boxstyle='round, pad=0.5'))

            if i == 0:
                axes[i, j].set_title(f"CCA Component {j+1}", fontsize=7, loc='left')
            if i == len(shuffle_levels) - 1:
                axes[i, j].set_xlabel("Left Projection")

            if j == 0:
                axes[i, j].annotate(f"Shuffle level: {shuffle_level:.1f}\nXMD: {diff:.2f}", xy=(0.02, 0.98), xycoords='axes fraction', ha='left', va='top', fontsize=8)
                axes[i, j].set_ylabel("Right Projection")
            
            if i == 0 and j == 1:
                axes[i, j].legend(["Source Projection", "Query Projection"], loc='upper left')
    
    plt.tight_layout(w_pad=0.3, h_pad=0.3)
    plt.savefig("figures/figure4a_cca_projections_shuffle_levels.pdf", dpi=300)

def plot_cca_projections_single_row(source_corrs_cut: np.ndarray, query_corrs: np.ndarray, source_proj_left: np.ndarray, source_proj_right: np.ndarray,
        query_proj_left: np.ndarray, query_proj_right: np.ndarray, xmd_diff: float
    ) -> None:
    """ Plot the projections of the two feature sets onto the CCA components. This is a special case of above used for Figure 3b in the paper."""
    fig, axes = plt.subplots(1, len(source_corrs_cut), figsize=(7, 1.9), sharex=True, sharey=True)
    for i in range(len(source_corrs_cut)):
        
        axes[i,].scatter(source_proj_left[:, i], source_proj_right[:, i], alpha=0.5, s=10, color='blue')
        axes[i].scatter(query_proj_left[:, i], query_proj_right[:, i], alpha=0.5, s=10, color='red')
        lims = [ [4,-4], [4,4]]
        axes[i].plot(lims, lims, 'r--', alpha=0.5)
        axes[i].grid(True, alpha=0.3, linestyle='--')
        axes[i].minorticks_on()

        axes[i].annotate(f"s. corr: {source_corrs_cut[i]:.2f}\nq. corr: {query_corrs[i]:.2f}", xy=(0.94, 0.22), xycoords='axes fraction', ha='right', va='top', bbox=dict(facecolor='white', edgecolor='lightgrey', boxstyle='round, pad=0.5'))

        axes[i].set_title(f"CCA Component {i+1}", fontsize=7, loc='left', pad=0)
        axes[i].set_xlabel("Left Projection")
        if i == 0:
            axes[i].annotate(f"XMD: {xmd_diff:.2f}", xy=(0.02, 0.98), xycoords='axes fraction', ha='left', va='top', fontsize=8)
            axes[i].set_ylabel("Right Projection")

    # plot the legend in the top of the figure
    plt.tight_layout(w_pad=0.3, h_pad=0.3)
    plt.savefig("figures/figure4b_cca_projections_yellow_circles.pdf", dpi=300)
    plt.show()

def plot_feature_extraction_results(
        result_dict: dict, num_repeats: int, shuffle_levels: np.ndarray, palette: str = "tab10", 
        fig_title: str = "Left vs Right View Feature Representations", 
        save_fig: bool = False, save_path: str = "xmd_by_feature_extraction_vs_shuffle_level", save_format: str = "pdf"):
    """ Plot the results of the feature extraction comparison vs. shuffle level. 
    In the paper, namely, Figure 3a and 3b, as well as appendix figures for parameter searches for the different feature extraction methods.
    """
    from matplotlib.ticker import MultipleLocator

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2), gridspec_kw={'width_ratios': [1, 1]}, constrained_layout=True)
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
    axes[1].set_box_aspect(1)
    
    axes[1].set_title(fig_title, fontsize=7)
    axes[1].set_xlabel("Shuffle Level")
    axes[1].set_ylabel(r"XMD $\leftarrow$")

    for axis in (axes[1].xaxis, axes[1].yaxis):
        axis.set_major_locator(MultipleLocator(0.2))   # pick a step that suits your range
        axis.set_minor_locator(MultipleLocator(0.05))

    handles, labels = axes[1].get_legend_handles_labels()
    modified_labels = []
    for label, preprocessor in zip(labels, result_dict.keys()):
        modified_label = label + ":\n" + ', '.join([f'{c:.2f}' for c in result_dict[preprocessor]['source_corrs']])
        if len(modified_label) > 48:
            modified_label = modified_label[:45] + "..."
        modified_labels.append(modified_label)

    legend = axes[0].legend(handles=handles, labels=modified_labels, loc='center', frameon=False, fontsize=6, title="Feature Representation", 
                            alignment='left', title_fontsize=7, bbox_to_anchor=(0.5, 0.5))
    legend.set_in_layout(False)

    fig.canvas.draw()                                         # needed so the legend has a real extent
    bb = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    w, h = fig.get_size_inches()
    pad = 0.1                                                 # inches of breathing room
    if bb.height + pad > h:
        fig.set_size_inches(w, bb.height + pad) 

    axes[1].get_legend().remove()  # Remove the legend from the plot panel

    # plt.tight_layout()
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


def plot_parallelplot(results_df: pd.DataFrame,
                      model_names: dict,
                      metric_names: dict = None,
                      metric_bounds: dict = None,
                      modality_groups: list = None,
                      per_axis: bool = True,
                      ylim: tuple = None,
                      highlight: str = None,
                      colors: list = None,
                      n_ticks: int = 5,
                      tick_values: dict = None,
                      invert: bool = True,
                      legend_ncol: int = None,
                      legend_loc: str = "top",
                      figsize: tuple = (4, 3),
                      save_path: str = "figures/parallelplot.pdf",
                      save_fig: bool = True):
    """
    Parallel coordinates plot, either with an independent axis per metric or a shared y-axis.

    Args:
        results_df: DataFrame with a 'model' column and one column per metric.
        model_names: model name -> display name (legend).
        metric_names: metric column -> display name; its order defines axis order.
                      If None, all non-'model' columns are used in DataFrame order.
        metric_bounds: (per_axis only) metric column -> upper bound, or (lo, hi) with lo ignored.
                       Axes always start at 0. Unlisted metrics use their data max.
        modality_groups: list of (label, first_idx, last_idx, shade) over metric positions
                         (inclusive, negatives allowed). Draws a label at the top of each group
                         and, if shade is True, a grey background band. None = no groups.
        per_axis: True -> independent scale per metric (normalised, ticks drawn per axis);
                  False -> one shared y-axis on raw values.
        ylim: (shared mode only) y limits; default is the data range plus a small margin.
        highlight: model key drawn thicker/opaque. Default: first model. Use False to disable.
        colors: line colors, cycled in model order.
        n_ticks: ticks per axis in per_axis mode, evenly spaced from 0 to the axis top.
                 An int applies to all metrics; a dict {metric: int} sets them individually
                 (unlisted metrics use 5).
        tick_values: optional dict {metric: [values]} placing ticks at exact values
                     (e.g. {"fid": [0, 50, 100]}). Takes precedence over n_ticks for that
                     metric. Values outside [0, axis top] are ignored.
        invert: flip the y direction.
        legend_ncol: number of legend columns. Default: one per model (single row).
        legend_loc: "top" places the legend above the axes; "inside" keeps the
                    old lower-left position inside the plot.
    """
    metric_bounds = metric_bounds or {}
    tick_values = tick_values or {}
    colors = colors or ['darkslategrey', 'tab:blue', 'tab:orange', 'tab:green', 'tab:pink', 'tab:purple']

    res = results_df.drop(columns=['repetition'], errors='ignore')
    if metric_names is None:
        metric_names = {c: c for c in res.columns if c != 'model'}
    metrics = [m for m in metric_names if m in res.columns]
    n = len(metrics)
    xs = np.arange(n)

    models = list(res['model'].unique())
    if highlight is None:
        highlight = models[0]

    # --- values to plot -------------------------------------------------
    if per_axis:
        his = {}
        for m in metrics:
            if m in metric_bounds:
                b = metric_bounds[m]
                his[m] = float(b[1] if np.ndim(b) else b)  # (lo, hi) accepted; lo ignored
            else:
                his[m] = float(res[m].max())
        vals = res[metrics].copy()
        for m in metrics:
            vals[m] = (res[m] / his[m]).clip(0, 1)
    else:
        vals = res[metrics]

    fig, ax = plt.subplots(figsize=figsize)

    # --- lines ----------------------------------------------------------
    for i, model in enumerate(models):
        color = colors[i % len(colors)]
        is_hl = highlight is not False and model == highlight
        rows = vals[res['model'] == model]
        for j, (_, row) in enumerate(rows.iterrows()):
            ax.plot(xs, row.values, color=color,
                    lw=2.5 if is_hl else 1.5,
                    alpha=1.0 if is_hl else 0.8,
                    label=model if j == 0 else None, zorder=4)

    # --- axes -----------------------------------------------------------
    if per_axis:
        fracs = np.linspace(0, 1, n_ticks)

        def fmt(v):
            return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}"

        def ticks_for(m):
            """Return tick values (in data units) for metric m."""
            if m in tick_values:
                vs = np.asarray(tick_values[m], dtype=float)
                return vs[(vs >= 0) & (vs <= his[m])]
            k = n_ticks.get(m, 5) if isinstance(n_ticks, dict) else n_ticks
            return np.linspace(0, his[m], max(int(k), 2))

        for x, m in zip(xs, metrics):
            ax.vlines(x, 0, 1, color='grey', lw=0.8, alpha=0.6, zorder=2)
            for v in ticks_for(m):
                f = v / his[m]
                ax.plot([x - 0.03, x], [f, f], color='grey', lw=0.6, zorder=2)
                ax.text(x - 0.05, f, fmt(v), ha='right', va='center',
                        fontsize=5, color='grey', zorder=5)
        ax.hlines(0, 0, n - 1, colors='grey', linestyles='dashed', zorder=3)
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks([])
        ax.set_xlim(-0.55, n - 0.45)
    else:
        ax.hlines(0, 0, n - 1, colors='grey', linestyles='dashed', zorder=3)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.tick_params(axis='y', which='both', left=False)  # keep labels, hide tick marks
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xlim(-0.2, n - 0.8)
        ax.set_xticks(xs)

    ax.set_xticks(xs)
    ax.set_xticklabels([metric_names[m] for m in metrics], rotation=35, ha='right')
    ax.tick_params(axis='x', which='both', bottom=False)

    # --- modality groups ------------------------------------------------
    for label, first, last, shade in (modality_groups or []):
        a, b = first % n, last % n
        if shade:
            ax.axvspan(a - 0.5, b + 0.5, color='grey', alpha=0.1, zorder=1)
        ax.text((a + b) / 2, 0.97, label, transform=ax.get_xaxis_transform(),
                fontsize=7, color='grey', ha='center',
                bbox=dict(boxstyle="round, pad=0.0", edgecolor='none', facecolor='white'),
                zorder=6)

    if invert:
        ax.invert_yaxis()

    for spine in ax.spines.values():
        spine.set_color('grey')
        spine.set_alpha(0.3)

    # --- legend ---------------------------------------------------------
    handles, labels = ax.get_legend_handles_labels()
    labels = [model_names.get(l, l) for l in labels]
    if legend_loc == "top":
        ax.legend(handles, labels,
                  loc='lower center', bbox_to_anchor=(0.5, 1.0),
                  ncol=legend_ncol or len(labels),
                  fontsize=7, edgecolor='darkgrey', frameon=True,
                  columnspacing=1.0, handlelength=1.5, handletextpad=0.5)
    else:
        ax.legend(handles, labels, loc='lower left', ncol=legend_ncol or 1,
                  fontsize=7, edgecolor='darkgrey', frameon=True)

    plt.tight_layout()
    if save_fig:
        plt.savefig(save_path, bbox_inches='tight')
    return fig, ax


def plot_ptbxl_series_samples(series_test: np.ndarray = None, 
                              model_names: dict = None, 
                              results_dir: str = "results",
                              sample_indices: list = None,
                              figsize: tuple = (3, 3.3),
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
                             figsize=figsize, sharex=True, sharey=True)
    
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


def plot_utk_image_samples(imgs_test: np.ndarray = None,
                           model_names: dict = None,
                           results_dir: str = "results",
                           sample_indices: list = None,
                           figsize: tuple = (3, 2.4),
                           save_path: str = "figures/utk_image_samples.pdf",
                           save_fig: bool = True):
    """
    Create a plot showing image samples from the test set and each generative model.

    Args:
        imgs_test: Test image array of shape (N, H, W, C), used for the 'holdout' row.
                   Values may be in [0, 1] or [0, 255]. If None, the 'holdout' row is skipped.
        model_names: Dictionary mapping model keys (matching results/utk_{model}.h5)
                     to display names. 'holdout' refers to imgs_test.
        results_dir: Directory containing the model results HDF5 files
        sample_indices: List of sample indices to plot. Defaults to [0, 1, 2, 3, 4]
        figsize: Figure size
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

    fig, axes = plt.subplots(len(models), len(sample_indices), figsize=figsize,
                             squeeze=False)

    for i, model in enumerate(models):
        imgs = None
        if model == 'holdout':
            imgs = imgs_test
        else:
            with h5py.File(f"{results_dir}/utk_{model}.h5", "r") as f:
                imgs = f["images/generated_1"][:]

        for j, sample_idx in enumerate(sample_indices):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if imgs is not None:
                img = np.asarray(imgs[sample_idx], dtype=np.float32)
                if img.max() > 1.0:
                    img = img / 255.0
                ax.imshow(np.clip(img, 0, 1))
            if j == 0:
                ax.set_title(model_names[model], fontsize=7, loc='left', pad=0)

    plt.tight_layout(w_pad=0, h_pad=0, pad=0)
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


#region Experiment 3 

def plot_score_histograms(
    df: pd.DataFrame,
    save_path: str | None = None,
    bins: int = 30,
    alpha: float = 0.5,
    figsize: tuple = (3.5, 3),
    show: bool = True,
):
    """
    Plot a 3x3 grid of score histograms.

    Rows    = description type (true / shuffled / movie), one colour per dataset
    Columns = method (xmd_tab / xmd_image / clipscore), shared x-axis per column

    Parameters
    ----------
    df : DataFrame with columns "Score", "Description", "Method".
    save_path : if given, the figure is saved to this path.
    bins : number of histogram bins (bin edges are shared within each column).
    alpha : transparency of the histogram bars.
    figsize : figure size in inches.
    show : whether to call plt.show().

    Returns
    -------
    fig, axes
    """
    desc_types = ["true", "shuffled", "movie"]
    methods = ["xmd_tab", "xmd_image", "clipscore"]

    methods_display = {
        "xmd_tab": r"XMD (tabular) $\leftarrow$",
        "xmd_image": r"XMD (image) $\leftarrow$",
        "clipscore": r"CLIPScore $\rightarrow$",
    }

    tab10 = plt.get_cmap("tab10")
    base_colors = {"true": tab10(0), "shuffled": tab10(1), "movie": tab10(2)}

    fig, axes = plt.subplots(3, 3, figsize=figsize, sharex="col", sharey=True)
    for j, method in enumerate(methods):
        # Shared bin edges per column so the three datasets are directly comparable
        col_scores = df.loc[df["Method"] == method, "Score"]
        bin_edges = np.histogram_bin_edges(col_scores, bins=bins)

        for i, desc in enumerate(desc_types):
            ax = axes[i, j]
            scores = df.loc[(df["Method"] == method) & (df["Description"] == desc), "Score"]

            ax.hist(
                scores,
                bins=bin_edges,
                color=base_colors[desc],
                edgecolor=base_colors[desc],
                linewidth=0.8,
                alpha=alpha,
            )
            ax.axvline(scores.mean(), color=base_colors[desc], linestyle="--", linewidth=1.5)

            ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.7)

            # add more ticks to the x-axis for better readability
            ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5, prune="both"))
            ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5, prune="both"))

            if i == 0 and j == 1:
                ax.legend(
                    [plt.Line2D([0], [0], color=base_colors[d], lw=4) for d in desc_types],
                    [d.capitalize() for d in desc_types],
                    loc="upper right",
                    fontsize=6,
                )
            if i == 0:
                ax.set_title(methods_display[method], fontsize=7, loc="left")

    fig.tight_layout(pad=0.4, h_pad=0.4, w_pad=0.4)
    if save_path is not None:
        fig.savefig(save_path, dpi=200)
    if show:
        plt.show()
    pass

def _wrap_snippet(text, max_chars, wrap_width):
    """Truncate to `max_chars` (None = no limit), wrap, and return (wrapped_text, n_lines)."""
    import textwrap
    text = str(text)
    if max_chars is not None and len(text) > max_chars:
        text = text[:max_chars] + "…"
    wrapped = textwrap.fill(text, wrap_width)
    return wrapped, wrapped.count("\n") + 1

def _draw_card(fig, spec, image, wrapped_text, title, fontsize=6):
    """Draw one card: image on the left, pre-wrapped text on the right."""
    inner = spec.subgridspec(1, 2, width_ratios=[1, 1.7], wspace=0.08)
    ax_img = fig.add_subplot(inner[0])
    ax_txt = fig.add_subplot(inner[1])

    ax_img.imshow(image)
    ax_img.axis("off")

    ax_txt.text(0, 1, wrapped_text, va="top", ha="left", fontsize=fontsize,
                linespacing=1.2, transform=ax_txt.transAxes)
    ax_txt.axis("off")

    # border around the whole card, plus a caption above it
    box = spec.get_position(fig)
    fig.add_artist(Rectangle((box.x0, box.y0), box.width, box.height, transform=fig.transFigure,
                             fill=False, edgecolor="0.6", linewidth=0.8))
    fig.text(box.x0 + 0.005, box.y1 + 0.004, title, fontsize=fontsize, fontweight="bold", va="bottom")


def show_image_text_pairs_examples(df: pd.DataFrame, images, texts: dict, method: str, desc: str,
                  which: str = "highest", n: int = 3, max_chars: int | None = 300,
                  fig_width: float = 3.5, fontsize: float = 7, min_card_height: float = 0.6,
                  wrap_width: int | None = None):
    """
    Show image/text cards for the `n` highest or lowest scoring pairs of ONE method and description type.
    Each card's height adapts to the length of its text.

    Note that XMD is a distance (lower = more consistent) while CLIPScore is a
    similarity (higher = more consistent), so "highest" means the worst match for XMD.

    Parameters
    ----------
    df : DataFrame with columns "Image", "Score", "Description", "Method".
    images : indexable of query images, where "imgXXX" refers to images[XXX - 1].
    texts : {description type: {"imgXXX": text}} giving the text that was scored against each image.
    method : e.g. "xmd_tab", "xmd_image" or "clipscore".
    desc : description type, e.g. "true", "shuffled" or "movie".
    which : "highest" or "lowest".
    n : number of examples to show.
    max_chars : characters of each text to show (None = show the full text).
    fig_width : figure width in inches; the text wrap width is derived from it.
    fontsize : font size for card text and captions.
    min_card_height : minimum card height in inches (keeps the image readable for short texts).
    wrap_width : characters per line; None = estimate from fig_width and fontsize.
    """
    if which not in ("highest", "lowest"):
        raise ValueError("which must be 'highest' or 'lowest'")

    subset = df[(df["Method"] == method) & (df["Description"] == desc)]
    if subset.empty:
        raise ValueError(f"No rows for method={method!r}, desc={desc!r}. "
                         f"Available descriptions: {sorted(df['Description'].unique())}")

    rows = subset.nlargest(n, "Score") if which == "highest" else subset.nsmallest(n, "Score")

    # --- layout maths, all in inches ---
    margin = 0.02                                   # left/right margin as a fraction of fig width
    card_w = fig_width * (1 - 2 * margin)
    text_w = card_w * 1.7 / 2.808                   # text axis share of the card (width ratios + wspace)
    if wrap_width is None:
        wrap_width = max(10, int(text_w * 72 / (fontsize * 0.52)))  # ~0.52 em average char width

    line_h = fontsize * 1 / 72           # height of one text line in inches
    pad = 0.06                                      # padding inside each card
    caption_h = fontsize * 1.6 / 72 + 0.03          # space above each card for its caption
    title_h = fontsize * 1.6 / 72 + 0.08            # space at the top for the suptitle
    bottom_h = 0.04

    # wrap each text and work out its card height
    cards = []
    for _, row in rows.iterrows():
        img_id = row["Image"]
        wrapped, n_lines = _wrap_snippet(texts[desc][img_id], max_chars, wrap_width)
        height = max(min_card_height, n_lines * line_h + 2 * pad)
        cards.append((row, img_id, wrapped, height))

    fig_h = title_h + sum(caption_h + c[3] for c in cards) + bottom_h

    fig = plt.figure(figsize=(fig_width, fig_h))
    # alternate spacer rows (for captions) and card rows, with heights proportional to inches
    ratios = [h for c in cards for h in (caption_h, c[3])]
    grid = fig.add_gridspec(2 * len(cards), 1, height_ratios=ratios, hspace=0,
                            left=margin, right=1 - margin,
                            top=1 - title_h / fig_h, bottom=bottom_h / fig_h)
    fig.suptitle(f"Method: {method}, Description: {desc}, {which.capitalize()} {n}",
                 fontsize=fontsize, y=1 - 0.04 / fig_h, va="top")

    for r, (row, img_id, wrapped, _) in enumerate(cards):
        _draw_card(fig, grid[2 * r + 1, 0], images[int(img_id[3:]) - 1], wrapped,
                   f"#{r + 1} · {img_id} · score {row['Score']:.4f}", fontsize)
    plt.show()
    pass

#endregion

#region Experiment 4 

def plot_per_chunk(per_chunk, ycol="xmd", ylabel="XMD (matched audio)",
                   title="Per-chunk XMD", panels=None, axes=None, sharey=True, figsize=None):

    d = per_chunk.sort_values("start_s")
    if "duration_s" in d:                                   # ragged chunks: use real durations
        widths = d["duration_s"].to_numpy()
    else:
        step = np.median(np.diff(d["start_s"])) if len(d) > 1 else 1.0
        widths = np.full(len(d), step)

    if axes is None:
        fig, axes = plt.subplots(1, len(panels), figsize=figsize or (3.5 * len(panels), 2.6), sharey=sharey)
    else:
        fig = np.atleast_1d(axes)[0].figure
    axes = np.atleast_1d(axes)

    start, y = d["start_s"].to_numpy(), d[ycol].to_numpy()
    for i, (ax, (key, panel)) in enumerate(zip(axes, panels.items())):
        for split, (label, color) in panel.items():
            m = (d["split"] == split).to_numpy()
            ax.bar(start[m], y[m], width=widths[m] * 0.85, align="edge",
                   label=label, color=color, alpha=0.8)
        ax.set_xlabel("Time in Video (s)")
        ax.annotate(str(key), xy=(0.98, 0.95), xycoords="axes fraction",
                    ha="right", va="top", fontsize=8)
        if i == 0:
            ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, axis="y", linestyle="--")
        ax.minorticks_on()
        ax.legend(frameon=True, loc="upper left")
        # ax.set_ylim(0, 1)
    
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    return fig, axes

def plot_shift_curve(curves, colors=None, ax=None, title=""):
    """Overlay one or more shift curves.

    curves: a dict {label: curve}.
    colors: dict {label: color} to override the default color cycle.
    """
    labels, curves = list(curves.keys()), list(curves.values())

    ax = ax or plt.subplots(figsize=(6, 4.2))[1]
    for i, curve in enumerate(curves):
        ax.errorbar(curve.ms, curve["mean"], yerr=curve["std"], marker="o", capsize=3, lw=1.6, alpha=0.8,
                    color=colors[labels[i]] if colors is not None and labels[i] in colors else f"C{i}")
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("Audio-Visual Desync (ms)")
    ax.set_ylabel(r"XMD $\leftarrow$")
    ax.set_title(title)
    ax.grid(alpha=0.3)

    ax.minorticks_on()

    return ax

def plot_manipulations(manip, labels=None, colors=None, ax=None):
    
    def summarize_manipulations(manip):
        # Copy paste becaus of import issue
        g = manip.drop(columns="chunk").groupby("set", sort=False)
        return g.mean().T, g.std().T                         # rows: conditions, columns: sets

    mean, std = summarize_manipulations(manip)

    ax = ax or plt.subplots(figsize=(6, 4.2))[1]
    x, n = np.arange(len(mean)), mean.shape[1]
    w = 0.8 / n
    for i, s in enumerate(mean.columns):
        ax.bar(x + (i - (n - 1) / 2) * w, mean[s], w, yerr=std[s], capsize=3, label=None if labels is None else labels[s], 
               color=colors[s] if colors is not None and s in colors else None, alpha=0.8)
    ax.set_xticks(x, mean.index, rotation=20, ha="right")
    ax.grid(alpha=0.3, axis="y", linestyle="--")
    ax.legend()
    return ax

#endregion