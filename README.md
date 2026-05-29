# A Measure of Cross-Modal Deviation

This repository contains the code for the paper "A Measure of Cross-Modal Deviation: Quantifying Adherence to Cross-Modal Patterns in Multimodal Data". The main contribution of the paper is the introduction of a novel measure, Cross-Modal Deviation (XMD), which quantifies the degree to which two views of data (e.g., tabular and time series) deviate from each other in terms of their shared information. The measure is based on Canonical Correlation Analysis (CCA) and includes options for weighting, chance correction, and reversing direction to quantify adherence instead of deviation. The repository includes implementations of the XMD measure, as well as scripts for reproducing the experiments and figures presented in the paper. 

The code is repository is organized as follows:

| Notebook | Description |
| --- | --- |
| [00_data_generation.ipynb](00_data_generation.ipynb) | Code for generating the Circles and Waves dataset |
| [01_cca_calculation.ipynb](01_cca_calculation.ipynb) | Code demonstrating how CCA can relate two views of data |
| [02_crossmodal_deviation.ipynb](02_crossmodal_deviation.ipynb) | Code demonstrating how difference in CCA components can be used to quantify cross-modal deviation |
| [03_feature_extraction.ipynb](03_feature_extraction.ipynb) | Code for exploring how different feature extraction methods for image and time series data, and their impact on cross-modal deviation |


