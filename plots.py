# Description: Script for holding the plotting functions for visualisations for the codebooks.
# Author: Anton D. Lautrup
# Date: 26-05-2026

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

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