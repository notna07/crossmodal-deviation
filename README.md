# A Measure of Cross-Modal Deviation

This repository contains the code for the paper "A Measure of Cross-Modal Deviation: Quantifying Adherence to Cross-Modal Patterns in the Comparison of Multimodal Datasets". The main contribution of the paper is the introduction of a novel measure, Cross-Modal Deviation (XMD), which quantifies the degree to which two datasets with multiple views of data (e.g., tabular and time series) deviate from each other in terms of the connection between modalities. The measure is based on Canonical Correlation Analysis (CCA) and includes options for weighting, chance correction, and reversing direction to quantify adherence instead of deviation. The repository includes implementations of the XMD measure, as well as scripts for reproducing the experiments and figures presented in the paper. 

The code is repository is organized as follows:

| Notebook | Description | Fig. refs. |
| --- | --- | --- |
| [00_dummy_data.ipynb](00_dummy_data.ipynb) | Code for generating the Circles and Waves dataset | - | 
| [01_cca_calculation.ipynb](01_cca_calculation.ipynb) | Code demonstrating how CCA can relate two views of data | - |
| [02_crossmodal_deviation.ipynb](02_crossmodal_deviation.ipynb) | Code demonstrating how difference in CCA components can be used to quantify cross-modal deviation | Fig. 2, 3 |
| [03_feature_extraction.ipynb](03_feature_extraction.ipynb) | Code for exploring how different feature extraction methods for image and time series data, and their impact on cross-modal deviation | Fig. 4a, 4b |
| [04_stability_evaluation.ipynb](04_stability_evaluation.ipynb) | Code for evaluating the sample size stability of the proposed cross-modal deviation | Fig. 5 |
| [E1_generative_models.ipynb](E1_generative_models.ipynb) | Example application of XMD in the evaluation of realistic multimodal synthetic data generation | Fig. 4c, 7 |
| [E2_streaming_anomalies.ipynb](E2_streaming_anomalies.ipynb) | Example application of XMD in the detection of streaming anomalies in multimodal data | Fig. 8 |
| [E3_text_consistency.ipynb](E3_text_consistency.ipynb) | Example application of XMD in the evaluation of text-image consistency | Tab. 1, Fig. 9 |
| [E4_video_sound_modality.ipynb](E4_video_sound_modality.ipynb) | Demonstration of XMD for video-sound modality alignment, and for continous speech monitoring | Tab. 2, Fig. 10 |

## Installation
The main functional components of the framework are implemented in the `src/xmd` module, which can be installed as a package using pip.

```bash
pip install .
```
or 
```bash
pip install git+https://github.com/notna07/crossmodal-adherence.git
```

The modules can be used as follows:

```python
from xmd import CrossModalDeviation
from xmd.utils.features import StandardScalerPreprocessor, DAISYFeatureDescriptor

tabular_features_reference, tabular_features_query = ...
img_features_reference, img_features_query = ...

# N.B.: make sure that the features as they are input to XMD are compatible with the chosen preprocessor
xmd = CrossModalDeviation(
    source=(tabular_features_reference, img_features_reference), 
    max_components=3, corrs_cutoff=0.3, 
    left_preprocessor=StandardScalerPreprocessor(), 
    right_preprocessor=DAISYFeatureDescriptor()
    )

xmd.compare(query=(tabular_features_query, img_features_query))
```
for more details and examples, please refer to the notebooks in the repository.

## Citing
If you use this code in your research, please cite the following paper:

```
@article{Nielsen2026_xmd,
    title={A Measure of Cross-Modal Deviation: Quantifying Adherence to Cross-Modal Patterns in the Comparison of Multimodal Datasets},
    author={Mads Benjamin Nielsen and Daniel Skovgaard Rasmussen and Francesco De Luca and Connor Simpson and Muhammad Rajabinasab and Anton Danholt Lautrup"},
    journal={},
    year={2026}
}
```