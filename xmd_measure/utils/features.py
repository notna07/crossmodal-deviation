# Description: Script for holding the various preprocessing / feature extraction modules used in the XMD measure.
# This includes the base Preprocessor class, basic modules such as the identity and standard scaler, as well as the advanced algorithms and embedding techniques.

# Author: Anton D. Lautrup & Francesco De Luca
# Date: 26-05-2026

import torch
import numpy as np

from typing import Union
from abc import ABC, abstractmethod

class Preprocessor(ABC):
    """ Abstract base class for data preprocessors and feature extractors."""
    @abstractmethod
    def fit(self, data: Union[np.ndarray, any]) -> None:
        pass

    @abstractmethod
    def __call__(self, data: Union[np.ndarray, any]) -> Union[np.ndarray, any]:
        pass

#region ### Basic Preprocessors ###

class IdentityPreprocessor(Preprocessor):
    """ Dummy preprocessor that returns the data unchanged. """
    def fit(self, data: any):
        pass

    def __call__(self, data: any) -> any:
        return data

class StandardScalerPreprocessor(Preprocessor):
    """ Standardize features by removing the mean and scaling to unit variance. 
    
    Meant for tabular data in 2D array format (n_samples, n_features)."""
    def fit(self, data: np.ndarray):
        self.mean = data.mean(axis=0)
        self.std = data.std(axis=0)
        return self

    def __call__(self, data: np.ndarray) -> np.ndarray:
        return (data - self.mean) / (self.std + 1e-8)
    
class PCAFeatures(Preprocessor):
    """ Extract features using Principal Component Analysis (PCA).
    
    Can be used for any data that can be reshaped into 2D format (n_samples, n_features), such as images or tabular data. """
    def __init__(self, n_components: int = 50):
        self.n_components = n_components
        self.pca = None

    def fit(self, data: any):
        from sklearn.decomposition import PCA
        self.pca = PCA(n_components=self.n_components)

        # Reshape if data is not already 2D (e.g., images)
        if data.ndim != 2:
            data_flat = data.reshape(data.shape[0], -1)  # Flatten images
        else:
            data_flat = data

        self.pca.fit(data_flat)
        return self

    def __call__(self, data: any) -> np.ndarray:
        if self.pca is None:
            raise ValueError("PCAFeatures must be fitted before calling.")
        if data.ndim != 2:
            data_flat = data.reshape(data.shape[0], -1)  # Flatten images
        else:
            data_flat = data
        return self.pca.transform(data_flat)
    
#endregion

#region ### IMAGE FEATURE EXTRACTORS ###

class DAISYFeatureDescriptor(Preprocessor):
    """
    Extract DAISY feature descriptors from images. Using the implementation from scikit-image.
    Based on the original DAISY descriptor by Tola et al. (2010).

    > Tola et al. "Daisy: An efficient dense descriptor applied to wide- baseline stereo." 
    Pattern Analysis and Machine Intelligence, IEEE Transactions on 32.5 (2010): 815-830.
    """
    def __init__(self, radius=48, step=8, rings=2, n_histograms=2, n_orientations=2):
        self.radius = radius
        self.step = step
        self.rings = rings
        self.histograms = n_histograms
        self.orientations = n_orientations

    def fit(self, data: np.ndarray):
        pass

    def __call__(self, data: np.ndarray) -> np.ndarray:
        from skimage.feature import daisy
        features = []
        for img in data:
            img_gray = np.mean(img, axis=2)  # Convert to grayscale
            daisy_features = daisy(img_gray, radius=self.radius, step=self.step, rings=self.rings, histograms=self.histograms, orientations=self.orientations)
            collapse_features = daisy_features.mean(axis=(0, 1))
            features.append(collapse_features.flatten())
        features = np.array(features)
        return features
    
class SIFTFeatureDescriptor(Preprocessor):
    """
    Extract SIFT feature descriptors from images. Using the implementation from scikit-image.
    Based on the original SIFT descriptor by David Lowe (2004).
    
    > Lowe, David G. "Distinctive image features from scale-invariant keypoints." 
    International journal of computer vision 60.2 (2004): 91-110.
    """
    def __init__(self, n_scales=5, n_histograms=8, n_orientations=8):
        self.n_scales = n_scales
        self.n_histograms = n_histograms
        self.n_orientations = n_orientations

    def fit(self, data: np.ndarray):
        pass

    def __call__(self, data: np.ndarray) -> np.ndarray:
        from skimage.feature import SIFT
        features = []
        for img in data:
            img_gray = np.mean(img, axis=2)  # Convert to grayscale
            descriptor_extractor = SIFT(n_scales=self.n_scales, n_hist=self.n_histograms, n_ori=self.n_orientations)
            descriptor_extractor.detect_and_extract(img_gray)
            descriptors = descriptor_extractor.descriptors
            features.append(descriptors.mean(axis=0))  # Average descriptors to get a fixed-length feature vector
        return np.array(features)

class CLIPFeatureExtraction(Preprocessor):
    """
    Extract features using the CLIP model from OpenAI. Uses the ViT-B/32 variant from Hugging Face.

    > Radford, Alec, et al. "Learning transferable visual models from natural language supervision." 
    International Conference on Machine Learning. PMLR, 2021.
    """
    def __init__(self, device=None, batch_size: int = 32):
        from transformers import CLIPProcessor, CLIPModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.model.eval()

    def fit(self, data: np.ndarray):
        pass

    def __call__(self, data: np.ndarray) -> np.ndarray:
        features_batches = []
        for i in range(0, len(data), self.batch_size):
            batch = list(data[i:i + self.batch_size])
            inputs = self.processor(images=batch, return_tensors="pt")['pixel_values'].to(self.device)
            with torch.no_grad():
                img_features_output = self.model.get_image_features(inputs)
                img_features = img_features_output.pooler_output.squeeze().cpu().numpy()
            features_batches.append(img_features)
        features = np.vstack(features_batches) if features_batches else np.empty((0, 0))
        return np.array(features)

class DINOv2FeatureExtraction(Preprocessor):
    """
    Extract features using the DINOv2 model from Facebook AI Research. Uses the small variant from Hugging Face.
    
    > Maxime Oquab et al.: DINOv2: Learning Robust Visual Features without Supervision. 
    Trans. Mach. Learn. Res. 2024 (2024)
    """
    def __init__(self, device=None, batch_size: int = 32):
        from transformers import AutoImageProcessor, AutoModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.processor = AutoImageProcessor.from_pretrained('facebook/dinov2-small')
        self.model = AutoModel.from_pretrained('facebook/dinov2-small').to(self.device)
        self.model.eval()

    def fit(self, data: np.ndarray):
        return self

    def __call__(self, data: np.ndarray) -> np.ndarray:
        features_batches = []
        for i in range(0, len(data), self.batch_size):
            batch = list(data[i:i + self.batch_size])
            inputs = self.processor(images=batch, return_tensors="pt")['pixel_values'].to(self.device)
            with torch.no_grad():
                last_hidden_states = self.model(inputs).last_hidden_state
                batch_feats = last_hidden_states.mean(dim=1).cpu().numpy()
            features_batches.append(batch_feats)
        features = np.vstack(features_batches) if features_batches else np.empty((0, 0))
        return features
    
#endregion