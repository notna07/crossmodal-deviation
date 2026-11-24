# Description: We found that using the shuffle experiment on held out true data pairs was helpful in finding the optimal hyperparameters for the XMD model. This script implements a simple version of the shuffle experiment that can be imported and used in other scripts.

# Author: Anton D. Lautrup
# Date: 24-11-2026

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

plt.rcParams.update({
    "font.family": 'serif',
    "font.size": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _take_rows(data, idx: np.ndarray):
    """Reorder the first axis (samples) of `data` by `idx`, for any container type.
    Handles N-D arrays (e.g. images), DataFrames/Series, lists/tuples of samples, and array-likes (tensors, h5py)."""
    if isinstance(data, (pd.DataFrame, pd.Series)):
        return data.iloc[idx]
    if isinstance(data, np.ndarray):
        return np.take(data, idx, axis=0)
    if isinstance(data, (list, tuple)):
        return [data[k] for k in idx]
    try:
        return data[idx]
    except Exception:   # e.g. h5py datasets or other array-likes without fancy indexing
        return np.take(np.asarray(data), idx, axis=0)

def plot_calibration_curve(
        xmd, left_view, right_view, label: str = "XMD", use_weighted_metric: bool = True,
        num_repeats: int = 1, num_levels: int = 11, fig_title: str = "XMD vs Shuffle Level",
        color: str = "tab:blue", save_fig: bool = False, save_path: str = "xmd_vs_shuffle_level",
        save_format: str = "pdf", seed: int = None
    ) -> np.ndarray:
    """Shuffle an increasing fraction of the left view's rows relative to the right view, score each
    with a fitted CrossModalDeviation object, and plot XMD vs. shuffle level.

    Args:
        xmd: Fitted CrossModalDeviation (already holds source data and preprocessors).
        left_view, right_view: New (query) data with matching sample order along the first axis
            (N-D arrays such as images, DataFrames, or lists of samples).
        label: Legend label for the curve.
        seed: Optional seed for reproducible shuffling.

    Returns:
        np.ndarray of shape (num_repeats, num_levels) with the XMD scores.

    Example usage:
        xmd = CrossModalDeviation(source=(src_left, src_right), max_components=10, corrs_cutoff=0.4,
                          left_preprocessor=lp, right_preprocessor=rp)
        scores = plot_calibration_curve(xmd, new_left, new_right, label="PCA", seed=0)
    """
    rng = np.random.default_rng(seed)
    shuffle_levels = np.linspace(0, 1, num_levels)
    scores = np.zeros((num_repeats, num_levels))
    n_samples = len(left_view)

    for j, shuffle_level in enumerate(shuffle_levels):
        n_rows_to_shuffle = int(shuffle_level * n_samples)
        for i in range(num_repeats):
            # permute a random subset of row positions among themselves
            perm = np.arange(n_samples)
            subset = rng.choice(n_samples, size=n_rows_to_shuffle, replace=False)
            perm[subset] = rng.permutation(subset)
            left_shuffled = _take_rows(left_view, perm)

            scores[i, j] = xmd.compare(query=(left_shuffled, right_view), weighted=use_weighted_metric)

    # ---- plotting ----
    df_results = pd.DataFrame({
        "Difference Metric": scores.flatten(),
        "Shuffle Level": np.tile(shuffle_levels, num_repeats),
    })

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2), gridspec_kw={'width_ratios': [1, 1]}, constrained_layout=True)
    axes[0].axis('off')
    ax = axes[1]

    sns.lineplot(data=df_results, x="Shuffle Level", y="Difference Metric", marker='o', color=color, ax=ax)
    ax.plot(shuffle_levels, shuffle_levels, color='gray', linestyle='--', alpha=0.5, linewidth=1)  # ideal y = x

    ax.minorticks_on()
    ax.tick_params(axis='both', which='major', labelsize=7)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_box_aspect(1)
    ax.set_title(fig_title, fontsize=7)
    ax.set_xlabel("Shuffle Level")
    ax.set_ylabel(r"XMD $\leftarrow$")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(0.2))
        axis.set_minor_locator(MultipleLocator(0.05))

    # Legend panel: label + the source canonical correlations kept by the fitted XMD
    legend_label = label + ":\n" + ', '.join(f'{c:.2f}' for c in xmd.source_corrs_cut)
    if len(legend_label) > 48:
        legend_label = legend_label[:45] + "..."
    legend = axes[0].legend(handles=[ax.get_lines()[0]], labels=[legend_label], loc='center', frameon=False,
                            fontsize=6, title="Feature Representation", alignment='left', title_fontsize=7,
                            bbox_to_anchor=(0.5, 0.5))
    legend.set_in_layout(False)

    # Grow the figure height if the legend doesn't fit
    fig.canvas.draw()
    bb = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    w, h = fig.get_size_inches()
    pad = 0.1
    if bb.height + pad > h:
        fig.set_size_inches(w, bb.height + pad)

    if save_fig:
        fig.savefig(f"{save_path}.{save_format}", dpi=300)
    else:
        plt.show()

    return scores




