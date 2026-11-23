
# Description: Implementation of the XMD measure for quantifying cross-modal deviation, based on CCA. 
# The measure compares the canonical correlations of a query dataset to those of a source dataset, 
# with options for weighting, chance correction, and reversing direction.

# Author: Mads B. Nielsen, Muhammad Rajabinasab & Anton D. Lautrup 
# Date: 24-05-2026

import numpy as np

from sklearn.cross_decomposition import CCA

from typing import Optional
from .utils.features import Preprocessor, IdentityPreprocessor
from .utils.auxiliaries import calculate_distance_to_diagonal

class CrossModalDeviation:
    def __init__(self, source: tuple, max_components: int, corrs_cutoff: float = 0.3,
                 left_preprocessor: Optional[Preprocessor] = None, right_preprocessor: Optional[Preprocessor] = None, 
                 verbose: bool = False):
        """
        Initialize the CrossModalDeviation with the source data.

        Args:
            source (tuple): The source data (left, right) view of the data.
            max_components (int): The maximum number of components to use for CCA.
            corrs_cutoff (float): The cutoff value for the canonical correlations.
            left_preprocessor (Preprocessor): Optional preprocessor/feature extraction module for the left view.
            right_preprocessor (Preprocessor): Optional preprocessor/feature extraction module for the right view.
            verbose (bool): Whether to enable verbose output during initialization and comparison.
        """
        self.source_left, self.source_right = source
        self.max_components = max_components
        self.corrs_cutoff = corrs_cutoff
        self.verbose = verbose

        self.left_preprocessor = left_preprocessor if left_preprocessor is not None else IdentityPreprocessor()
        self.right_preprocessor = right_preprocessor if right_preprocessor is not None else IdentityPreprocessor()

        self.left_preprocessor.fit(self.source_left)
        self.right_preprocessor.fit(self.source_right)
        self.source_left = self.left_preprocessor(self.source_left)
        self.source_right = self.right_preprocessor(self.source_right)

        if self.verbose:
            print(f"Number of features after preprocessing/feature extraction, left: {self.source_left.shape[1]}, right: {self.source_right.shape[1]}")

        n_components = min(max_components, self.source_left.shape[1], self.source_right.shape[1])
        self.cca = CCA(n_components=n_components)
        self.cca.fit(self.source_left, self.source_right)
        source_left_c, source_right_c = self.cca.transform(self.source_left, self.source_right)

        # Normalize canonical variates to unit variance (sklearn does not guarantee this)
        self.source_left_c_std = np.std(source_left_c, axis=0, keepdims=True)
        self.source_right_c_std = np.std(source_right_c, axis=0, keepdims=True)
        
        # Avoid division by zero: replace zero stds with 1 (no normalization needed for constant columns)
        self.source_left_c_std = np.where(self.source_left_c_std == 0, 1, self.source_left_c_std)
        self.source_right_c_std = np.where(self.source_right_c_std == 0, 1, self.source_right_c_std)
        
        self.source_left_c = source_left_c / self.source_left_c_std
        self.source_right_c = source_right_c / self.source_right_c_std

        with np.errstate(invalid='ignore'):
            self.source_corrs = np.array([
                np.corrcoef(self.source_left_c[:, i], self.source_right_c[:, i])[0, 1]
                for i in range(self.source_left_c.shape[1])
            ])
        
        # Replace NaN correlations (e.g., from constant columns) with 0
        self.source_corrs = np.nan_to_num(self.source_corrs, nan=0.0)

        # Rank components by absolute correlation strength and keep only strong ones.
        self.sorted_indices = np.argsort(np.abs(self.source_corrs))[::-1]
        self.selected_indices = self.sorted_indices[np.abs(self.source_corrs[self.sorted_indices]) > self.corrs_cutoff]

        if len(self.selected_indices) == 0:
            raise ValueError(
                f"No CCA components passed cutoff={self.corrs_cutoff}. "
                "Lower cutoff or increase data quality/size."
            )

        self.source_corrs_cut = self.source_corrs[self.selected_indices]

        self.weights = np.abs(self.source_corrs_cut)
    
    def get_loadings(self, feature_names_left: Optional[list], feature_names_right: Optional[list], loadings_cutoff: float = 0.3) -> dict:
        """
        Get the top contributing features for each of the selected CCA components.

        Args:
            feature_names_left (list): The list of feature names for the left view.
            feature_names_right (list): The list of feature names for the right view.
            loading_cutoff (float): The cutoff for the absolute value of loadings to be considered significant.

        Returns:
            dict: A dictionary mapping each selected CCA component to its top contributing features.
        """
        if feature_names_left is None:
            feature_names_left = [f"L{i}" for i in range(self.source_left.shape[1])]

        if feature_names_right is None:
            feature_names_right = [f"R{i}" for i in range(self.source_right.shape[1])]

        true_left_loadings = np.corrcoef(self.source_left, self.source_left_c, rowvar=False)[:self.source_left.shape[1], self.source_left.shape[1]:]
        true_right_loadings = np.corrcoef(self.source_right, self.source_right_c, rowvar=False)[:self.source_right.shape[1], self.source_right.shape[1]:]

        rules = {}
        for i, idx in enumerate(self.selected_indices):
            # Get the loadings for the current component
            left_loadings = true_left_loadings[:, idx]
            right_loadings = true_right_loadings[:, idx]

            # Get the indices of the features with loadings above the cutoff for each view
            top_left_features = np.where(np.abs(left_loadings) > loadings_cutoff)[0]
            top_right_features = np.where(np.abs(right_loadings) > loadings_cutoff)[0]
            
            rules[idx] = {
                "left": {feature_names_left[j]: left_loadings[j].round(2) for j in top_left_features},
                "right": {feature_names_right[j]: right_loadings[j].round(2) for j in top_right_features}
            }

        return rules

    def _compute_single_cca_distances(self, left_view, right_view, verbose=False):
        """
        Helper function to compute distances for a single (left_view, right_view) pair.
        
        Returns:
        - distances: List of distances for each CCA component
        - mean_distance: Mean distance across all components
        """
        left_view_enc = self.left_preprocessor(left_view)
        right_view_enc = self.right_preprocessor(right_view)
        
        query_left_c, query_right_c = self.cca.transform(left_view_enc, right_view_enc)
        
        query_left_c = query_left_c / self.source_left_c_std
        query_right_c = query_right_c / self.source_right_c_std
        
        distances = []
        for i in range(len(self.source_corrs_cut)):
            point_coords = (query_left_c[0, i], query_right_c[0, i])
            distance = calculate_distance_to_diagonal(point_coords)
            distances.append(distance)
            
            if verbose:
                print(f"CCA component {i}: Distance to diagonal = {distance:.4f}")
        
        mean_distance = np.mean(distances)
        if verbose:
            print(f"Average distance to diagonal: {mean_distance:.4f}")
        
        return distances, mean_distance

    def compute_diagonal_distances(self, query: tuple, verbose=True) -> tuple:
        """
        Compute distances to the diagonal line y = x for CCA components.
        
        Can process single or multiple (left_view, right_view) pairs.
        
        Parameters:
        - xmd_model: CrossModalDeviation object with fitted CCA
        - left_view: Single or list of left modality data (e.g., tabular data as DataFrame)
        - right_view: Single or list of right modality data (e.g., text data as list)
        - verbose: Whether to print component-wise distances
        
        Returns:
        - If single input: Tuple of (distances, mean_distance)
        - If multiple inputs: List of mean distances [mean_distance, ...]
        """

        left_view, right_view = query

        # Check if we have multiple inputs
        is_multiple = isinstance(left_view, list) and isinstance(right_view, list)
        
        if is_multiple:
            results = []
            for i, (lv, rv) in enumerate(zip(left_view, right_view)):
                if verbose:
                    print(f"\n--- Processing item {i} ---")
                distances, mean_distance = self._compute_single_cca_distances(self, lv, rv, verbose=verbose)
                results.append(mean_distance)
            return results
        else:
            return self._compute_single_cca_distances(self, left_view, right_view, verbose=verbose)

    def compare(self, query: tuple, weighted: bool = True, 
                chance_corrected: bool = True, as_similarity: bool = False) -> float:
        """
        Compare the query data to the source data using XMD.

        Args:
            query (tuple): The query data (left, right) views.
            weighted (bool): Whether to weight by absolute source canonical correlations.
            chance_corrected (bool): Whether to apply kappa-style chance correction.
            as_similarity (bool): Whether to return cross-modal adherence (XMA = 1 - XMD) instead.

        Returns:
            float: The XMD score.
        """
        query_left, query_right = query

        query_left = self.left_preprocessor(query_left)
        query_right = self.right_preprocessor(query_right)

        query_left_c, query_right_c = self.cca.transform(query_left, query_right)
        query_left_c = query_left_c / self.source_left_c_std
        query_right_c = query_right_c / self.source_right_c_std
        
        with np.errstate(invalid='ignore'):
            self.query_corrs = np.array([
                np.corrcoef(query_left_c[:, i], query_right_c[:, i])[0, 1]
                for i in range(query_left_c.shape[1])
            ])
        
        # Replace NaN correlations with 0
        self.query_corrs = np.nan_to_num(self.query_corrs, nan=0.0)
        self.query_corrs_cut = self.query_corrs[self.selected_indices]

        abs_diffs = np.abs(self.source_corrs_cut - self.query_corrs_cut)
        weights = np.abs(self.source_corrs_cut) if weighted else np.ones(len(self.source_corrs_cut))

        if chance_corrected:
            if as_similarity:
                return float(1 - np.sum(weights)/np.sum(np.square(weights)) * np.average(abs_diffs, weights=weights))
            else:
                return float(np.sum(weights)/np.sum(np.square(weights)) * np.average(abs_diffs, weights=weights))
        else:
            if as_similarity:
                return 1 - float(np.average(abs_diffs, weights=weights))
            else:
                return float(np.average(abs_diffs, weights=weights))