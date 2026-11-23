# Description: Script for holding the various preprocessing / feature extraction modules used in the XMD measure.
# This includes the base Preprocessor class, basic modules such as the identity and standard scaler, as well as the advanced algorithms and embedding techniques.

# Author: Anton D. Lautrup & Francesco De Luca
# Date: 26-05-2026

import torch
import numpy as np
import pandas as pd

from typing import Union
from collections import defaultdict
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

class PipelinePreprocessor(Preprocessor):
    """ Chain preprocessors; each step is fit on the output of the previous one. """
    def __init__(self, *steps: Preprocessor):
        self.steps = steps

    def fit(self, data):
        for step in self.steps:
            step.fit(data)
            data = step(data)   # only the transformed output feeds the next step
        return self

    def __call__(self, data):
        for step in self.steps:
            data = step(data)
        return data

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

#region ### Tabular Data Feature Extractors ###

class TabularPreprocessor(Preprocessor):
    """ 
    Takes tabular data in dataframe format, and preprocesses it to be suitable for CCA. 
    This includes automatic handling categorical/string variables with ordinal encoding, 
    and scaling numerical features with standardization. 
    """
    def __init__(self):
        self.categorical_cols = []
        self.numerical_cols = []

    def fit(self, data: pd.DataFrame):
        from sklearn.preprocessing import OrdinalEncoder, StandardScaler
        data = data.copy()

        for col in data.columns:    # Treat any non-numerical column as categorical.
            if data[col].dtype == "object" or str(data[col].dtype).startswith("string"):
                data[col] = data[col].astype("string")
            else:
                data[col] = np.asarray(data[col], dtype=np.float32)

        self.categorical_cols = [col for col in data.columns if data[col].dtype.name in {"object", "string"}]
        self.numerical_cols = [col for col in data.columns if col not in self.categorical_cols]

        if self.categorical_cols:
            self.ordinal_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            data[self.categorical_cols] = self.ordinal_encoder.fit_transform(data[self.categorical_cols].astype("string"))
        else:
            self.ordinal_encoder = None

        if self.numerical_cols:
            self.scaler = StandardScaler()
            data[self.numerical_cols] = self.scaler.fit_transform(data[self.numerical_cols].apply(pd.to_numeric, errors="coerce"))
        else:
            self.scaler = None

        return self

    def __call__(self, data: pd.DataFrame) -> np.ndarray:
        data = data.copy()

        if self.categorical_cols:
            data[self.categorical_cols] = self.ordinal_encoder.transform(data[self.categorical_cols].astype("string"))
        if self.numerical_cols:
            data[self.numerical_cols] = self.scaler.transform(data[self.numerical_cols].apply(pd.to_numeric, errors="coerce"))

        return data.to_numpy(dtype=np.float32)

#endregion

#region ### Image Feature Extractors ###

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
    Based on the original SIFT descriptor by Lowe (2004).
    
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

def _as_tensor(out):
    return out if isinstance(out, torch.Tensor) else out.pooler_output

class _CLIPBase(Preprocessor):
    def __init__(self, device=None, batch_size: int = 32, normalize: bool = True):
        from transformers import CLIPProcessor, CLIPModel
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.normalize = normalize
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device).eval()

    def fit(self, data):
        return self

    def _finalize(self, batches):
        if not batches:
            return np.empty((0, 512), dtype=np.float32)
        feats = np.concatenate(batches).astype(np.float32)
        assert feats.shape[1] == 512, f"expected {512}-d projected features, got {feats.shape[1]}"
        if self.normalize:
            feats /= np.linalg.norm(feats, axis=1, keepdims=True).clip(min=1e-12)
        return feats

class CLIPImageFeatureExtraction(_CLIPBase):
    @staticmethod
    def _prep(data):
        data = np.asarray(data)
        # accepts (H,W), (H,W,C), (N,H,W) or (N,H,W,C); grayscale is replicated to 3 channels
        if data.ndim == 2:
            data = data[None, :, :, None]
        elif data.ndim == 3:
            data = data[None] if data.shape[-1] in (1, 3) else data[..., None]
        if data.shape[-1] == 1:
            data = np.repeat(data, 3, axis=-1)
        if data.dtype != np.uint8:
            data = (data * 255 if data.max() <= 1.0 else data).clip(0, 255).astype(np.uint8)
        return data

    def __call__(self, data):
        data = self._prep(data)
        batches = []
        for i in range(0, len(data), self.batch_size):
            pixel_values = self.processor(images=list(data[i:i + self.batch_size]),
                                          return_tensors="pt")["pixel_values"].to(self.device)
            with torch.inference_mode():
                f = _as_tensor(self.model.get_image_features(pixel_values=pixel_values))
            batches.append(f.cpu().numpy())
        return self._finalize(batches)

class CLIPVideoFeatureExtraction(CLIPImageFeatureExtraction):
    def __init__(self, n_frames=8, **kw):
        super().__init__(**kw)
        self.n_frames = n_frames

    def _sample(self, video):
        video = np.asarray(video)                       # (T, H, W) grayscale or (T, H, W, C)
        idx = np.linspace(0, len(video) - 1, min(self.n_frames, len(video))).round().astype(int)
        return video[idx]

    def __call__(self, data):
        # data: one video (T,H,W) / (T,H,W,C), a batch (N,T,H,W) / (N,T,H,W,C),
        # or a list of videos with differing T
        if isinstance(data, np.ndarray):
            is_batch = data.ndim == 5 or (data.ndim == 4 and data.shape[-1] not in (1, 3))
            videos = list(data) if is_batch else [data]
        else:
            videos = list(data)
        out = []
        for v in videos:
            f = super().__call__(self._sample(v))       # (n, 512), already L2-normalised
            m = f.mean(0)
            out.append(m / max(np.linalg.norm(m), 1e-12))
        return np.stack(out).astype(np.float32) if out else np.empty((0, 512), np.float32)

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

#region ### Time Series Feature Extractors ###

class StatisticalFeatures(Preprocessor):
    """ Extract basic statistical features from time series data, such as mean, median, variance, skewness, and kurtosis. """
    def __init__(self):
        """Initialize Statistical Features preprocessor."""
        self.fitted = False

    def fit(self, data: np.ndarray):
        if data.ndim != 2:
            raise ValueError(
                f"Expected 2D input data, got shape {data.shape}. "
                f"Data should have shape (num_examples, time_series_length)"
            )
        pass

    def __call__(self, data: np.ndarray) -> np.ndarray:
        from scipy import stats
        data_float = data.astype(np.float64)

        num_examples = data_float.shape[0]
        features = np.zeros((num_examples, 8), dtype=np.float64)
        for i in range(num_examples):
            ts = data_float[i]
            features[i, 0] = np.mean(ts)
            features[i, 1] = np.median(ts)
            features[i, 2] = np.var(ts)
            features[i, 3] = np.std(ts)
            features[i, 4] = np.max(ts)
            features[i, 5] = np.min(ts)
            features[i, 6] = stats.skew(ts)
            features[i, 7] = stats.kurtosis(ts)
        return features

class FourierFeatures(Preprocessor):
    """ Extract Fourier transform coefficients as features from time series data. """
    def __init__(self, n_coefficients: int = 10):
        self.n_coefficients = n_coefficients
        self.selected_bins = None
        self.selected_freqs = None
        self.input_length = None

    def fit(self, data: np.ndarray):
        if data.ndim != 2:
            raise ValueError(
                f"Expected 2D input data, got shape {data.shape}. "
                f"Data should have shape (num_examples, time_series_length)"
            )
        # Compute rFFT magnitudes for all examples and average to find dominant bins
        data_float = data.astype(np.float64)
        num_examples, length = data_float.shape
        self.input_length = length

        mags = np.abs(np.fft.rfft(data_float, axis=1))
        mean_spectrum = mags.mean(axis=0)

        # Exclude the DC bin (index 0) when finding dominant oscillatory components
        if mean_spectrum.size <= 1:
            # trivial case: no frequency content beyond DC
            self.selected_bins = np.array([0], dtype=int)
        else:
            # consider bins 1..end
            candidate_idx = np.arange(1, mean_spectrum.size)
            candidate_mags = mean_spectrum[1:]
            k = min(self.n_coefficients, candidate_mags.size)
            # pick top-k bins by magnitude
            top_rel = np.argpartition(-candidate_mags, k - 1)[:k]
            top_bins = candidate_idx[top_rel]
            # sort bins by increasing frequency for consistency
            self.selected_bins = np.sort(top_bins)

        # store the corresponding normalized frequencies (cycles per sample)
        self.selected_freqs = np.fft.rfftfreq(self.input_length, d=1.0)[self.selected_bins]
        return self

    def __call__(self, data: np.ndarray) -> np.ndarray:
        if self.selected_bins is None or self.input_length is None:
            raise ValueError("FourierFeatures must be fitted before calling.")

        if data.shape[1] != self.input_length:
            raise ValueError(
                f"Input time series length {data.shape[1]} does not match "
                f"fitted length {self.input_length}"
            )

        data_float = data.astype(np.float64)
        mags = np.abs(np.fft.rfft(data_float, axis=1))

        features = mags[:, self.selected_bins]
        return np.array(features, dtype=np.float64)

class ROCKETKernelFeatures(Preprocessor):
    """
    Extract time series features using the ROCKET algorithm by Dempster et al. (2020).

    Dempster, A., Petitjean, F., & Webb, G. I. (2020). "ROCKET: Exceptionally fast and accurate time series classification using random convolutional kernels."
    Data Mining and Knowledge Discovery, 34(5), 1454-1495. https://doi.org/10.1007/s10618-020-00701-z
    """

    def __init__(self, num_kernels: int = 100_000, random_state: int = None):
        self.num_kernels = num_kernels
        self.random_state = random_state
        self.kernels = None
        self.input_length = None

    def fit(self, data: np.ndarray):
        from .auxiliaries import generate_kernels
        if data.ndim != 2:
            raise ValueError(
                f"Expected 2D input data, got shape {data.shape}."
                f"Data should have shape (num_examples, time_series_length)"
            )

        if self.random_state is not None:
            np.random.seed(self.random_state)

        self.input_length = data.shape[1]
        self.kernels = generate_kernels(self.input_length, self.num_kernels)
        pass

    def __call__(self, data: np.ndarray) -> np.ndarray:
        from .auxiliaries import apply_kernels
        if data.shape[1] != self.input_length:
            raise ValueError(
                f"Input time series length {data.shape[1]} does not match "
                f"fitted length {self.input_length}"
            )

        data_float = data.astype(np.float64)
        return apply_kernels(data_float, self.kernels)
    
class BOSSSubstructures(Preprocessor):
    """
    Extract time series substructures using the BOSS algorithm by Schäfer (2015).

    > Schäfer, P. (2015). "The BOSS is concerned with time series classification in the presence of noise". 
    Data Mining and Knowledge Discovery, 29(6). https://link.springer.com/article/10.1007/s10618-014-0377-7
    """
    def __init__(self, window_size: int = 10, word_length: int = 8, alphabet_size: int = 4,
                 norm: bool = False, use_asymmetric_distance: bool = True):
        self.window_size = window_size
        self.word_length = word_length
        self.alphabet_size = alphabet_size
        self.norm = norm
        self.use_asymmetric_distance = use_asymmetric_distance

        self.dictionary_ = None
        self.word_to_idx_ = None
        self._all_words = []

    def fit(self, data: np.ndarray):
        from .auxiliaries import apply_sfa_transform, build_word_dictionary
        if data.ndim != 2:
            raise ValueError(
                f"Expected 2D input data, got shape {data.shape}. "
                f"Data should have shape (num_examples, time_series_length)"
            )
        if self.window_size > data.shape[1]:
            raise ValueError(
                f"window_size ({self.window_size}) cannot be larger than "
                f"time series length ({data.shape[1]})"
            )
        
        data_float = data.astype(np.float64)

        self._all_words = []        # Extract 'words' from all time series
        for i in range(data_float.shape[0]):
            ts = data_float[i]
            words = apply_sfa_transform(
                ts,
                window_size=self.window_size,
                word_length=self.word_length,
                alphabet_size=self.alphabet_size,
                norm=self.norm
            )
            self._all_words.append(words)

        self.dictionary_ = build_word_dictionary(self._all_words)
        self.word_to_idx_ = {word: idx for idx, word in enumerate(self.dictionary_.keys())}
        pass

    def __call__(self, data: np.ndarray) -> np.ndarray:
        from .auxiliaries import apply_sfa_transform
        data_float = data.astype(np.float64)

        num_examples = data_float.shape[0]
        num_features = len(self.dictionary_)
        features = np.zeros((num_examples, num_features), dtype=np.float64)

        for i in range(num_examples):
            ts = data_float[i]
            words = apply_sfa_transform(
                ts,
                window_size=self.window_size,
                word_length=self.word_length,
                alphabet_size=self.alphabet_size,
                norm=self.norm
            )

            if len(words) > 0:
                word_counts = defaultdict(int)
                for word in words:
                    if word in self.word_to_idx_:
                        word_counts[word] += 1

                for word, count in word_counts.items():
                    idx = self.word_to_idx_[word]
                    features[i, idx] = count / len(words)

        return features


def _pool(feats: torch.Tensor, how: str = "mean") -> np.ndarray:
    """(T, D) -> (D,)"""
    if how == "mean":
        return feats.mean(0).cpu().numpy()
    if how == "meanstd":
        return torch.cat([feats.mean(0), feats.std(0, unbiased=False)]).cpu().numpy()
    raise ValueError(how)

def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)

class HuBERTAudioFeatureExtraction(Preprocessor):
    """ Extract audio features from audio data using the HuBERT model.

    > Hsu, W. (2021). "HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units".
    https://arxiv.org/abs/2106.07447
    """
    def __init__(self, model_id="microsoft/wavlm-base-plus", device=None,
                 batch_size=8, pool="mean", normalize=True, sample_rate=16000):
        from transformers import AutoFeatureExtractor, AutoModel
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size, self.pool, self.normalize, self.sr = batch_size, pool, normalize, sample_rate
        self.fe = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()
        self.dim = self.model.config.hidden_size * (2 if pool == "meanstd" else 1)

    def fit(self, data):
        return self

    def __call__(self, data):
        # data: one 1-D waveform or a list of them (float, 16 kHz, mono)
        wavs = [data] if isinstance(data, np.ndarray) and data.ndim == 1 else list(data)
        out = []
        for i in range(0, len(wavs), self.batch_size):
            batch = [np.asarray(w, dtype=np.float32) for w in wavs[i:i + self.batch_size]]
            inp = self.fe(batch, sampling_rate=self.sr, return_tensors="pt", padding=True,
                          return_attention_mask=True).to(self.device)
            with torch.inference_mode():
                h = self.model(**inp).last_hidden_state                       # (B, T', D)
            # frame-level mask so padding does not enter the pooled vector
            flen = self.model._get_feat_extract_output_lengths(inp["attention_mask"].sum(1))
            for b in range(h.shape[0]):
                out.append(_pool(h[b, : int(flen[b])], self.pool))
        feats = np.stack(out).astype(np.float32) if out else np.empty((0, self.dim), np.float32)
        return _l2(feats) if self.normalize and len(feats) else feats

#endregion

#region ### Text Feature Extractors ###

class StatisticalTextFeatures(Preprocessor):
    """
    Extract basic statistical features from text data.
    
    Features extracted:
    - Token count: number of words in the text
    - Unique token ratio: ratio of unique words to total words
    - Average token length: average length of words
    - Character count: total number of characters
    - Punctuation ratio: ratio of punctuation to total characters
    """
    def __init__(self):
        self.fitted = False
    
    def fit(self, data):
        # No fitting needed for statistical features
        return self
    
    def __call__(self, data):
        import string
        
        if isinstance(data, list):
            texts = data
        else:
            texts = [data]
        
        features = []
        for text in texts:
            text = str(text).strip()
            
            # Token count
            tokens = text.split()
            token_count = len(tokens)
            
            # Unique token ratio
            unique_tokens = len(set(tokens))
            unique_ratio = unique_tokens / (token_count + 1e-8)
            
            # Average token length
            avg_token_length = np.mean([len(t) for t in tokens]) if tokens else 0
            
            # Character count
            char_count = len(text)
            
            # Punctuation ratio
            punct_count = sum(1 for c in text if c in string.punctuation)
            punct_ratio = punct_count / (char_count + 1e-8)
            
            features.append([token_count, unique_ratio, avg_token_length, char_count, punct_ratio])
        
        return np.array(features, dtype=np.float32)

class CLIPTextFeatureExtraction(_CLIPBase):
    def __call__(self, data):
        texts = [data] if isinstance(data, (str, bytes)) else list(data)
        texts = [t.decode("utf-8") if isinstance(t, bytes) else str(t) for t in texts]
        batches = []
        for i in range(0, len(texts), self.batch_size):
            inputs = self.processor(text=texts[i:i + self.batch_size], return_tensors="pt",
                                    padding=True, truncation=True).to(self.device)
            with torch.inference_mode():
                f = _as_tensor(self.model.get_text_features(**inputs))
            batches.append(f.cpu().numpy())
        return self._finalize(batches)

#endregion