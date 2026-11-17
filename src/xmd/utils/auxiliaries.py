# Description: Script for holding auxiliaries for the preprocessor modules

# Author: Francesco De Luca & Anton D. Lautrup
# Date: 26-05-2026

import numpy as np

from typing import Tuple, Dict, List
from collections import defaultdict

def calculate_distance_to_diagonal(point_coords):
    """
    Calculate the shortest distance of a point to the diagonal line y = x in a 2D space.
    
    Parameters:
    - point_coords: A tuple (x, y) representing the coordinates of the point.
    
    Returns:
    - distance: The shortest distance from the point to the diagonal line.
    """
    x, y = point_coords
    # Coefficients for the line y = x can be represented as Ax + By + C = 0
    A, B, C = 1, -1, 0  # Coefficients of x, y, and constant term
    # Calculate the distance using the formula: distance = |Ax + By + C| / sqrt(A^2 + B^2)
    distance = abs(A * x + B * y + C) / np.sqrt(A**2 + B**2)
    return distance

def generate_kernels(input_length: int, num_kernels: int) -> Tuple:
    """
    Generate random convolutional kernels for ROCKET.

    Parameters
    ----------
    input_length : int
        Length of the time series
    num_kernels : int
        Number of random kernels to generate

    Returns
    -------
    tuple
        (weights, lengths, biases, dilations, paddings)
    """
    candidate_lengths = np.array((7, 9, 11), dtype=np.int32)
    lengths = np.random.choice(candidate_lengths, num_kernels)

    weights = []
    biases = np.zeros(num_kernels, dtype=np.float64)
    dilations = np.zeros(num_kernels, dtype=np.int32)
    paddings = np.zeros(num_kernels, dtype=np.int32)

    for i in range(num_kernels):
        _length = lengths[i]
        _weights = np.random.normal(0, 1, _length)

        # Center the weights
        weights.append(_weights - _weights.mean())

        biases[i] = np.random.uniform(-1, 1)

        dilation = 2 ** np.random.uniform(0, np.log2((input_length - 1) / (_length - 1)))
        dilation = int(dilation)
        dilations[i] = dilation

        padding = ((_length - 1) * dilation) // 2 if np.random.randint(2) == 1 else 0
        paddings[i] = padding

    return weights, lengths, biases, dilations, paddings


def apply_kernel(X: np.ndarray, weights: np.ndarray, bias: float,
                 dilation: int, padding: int) -> Tuple[float, float]:
    """
    Apply a single convolutional kernel to a time series.

    Parameters
    ----------
    X : np.ndarray
        1D time series
    weights : np.ndarray
        Kernel weights
    bias : float
        Kernel bias
    dilation : int
        Dilation factor
    padding : int
        Padding size

    Returns
    -------
    tuple
        (proportion_positive_values, maximum_convolution_output)
    """
    kernel_length = len(weights)
    input_length = len(X)

    output_length = (input_length + (2 * padding)) - ((kernel_length - 1) * dilation)

    _ppv = 0
    _max = -np.inf

    end = (input_length + padding) - ((kernel_length - 1) * dilation)

    for i in range(-padding, end):
        _sum = bias

        for j in range(kernel_length):
            index = i + j * dilation

            if 0 <= index < input_length:
                _sum = _sum + weights[j] * X[index]

        if _sum > _max:
            _max = _sum

        if _sum > 0:
            _ppv += 1

    return _ppv / output_length, _max


def apply_kernels(X: np.ndarray, kernels: Tuple) -> np.ndarray:
    """
    Apply all kernels to all time series.

    Parameters
    ----------
    X : np.ndarray
        2D array of shape (num_examples, time_series_length)
    kernels : tuple
        Kernel parameters (weights, lengths, biases, dilations, paddings)

    Returns
    -------
    np.ndarray
        Transformed features of shape (num_examples, num_kernels * 2)
    """
    weights, lengths, biases, dilations, paddings = kernels

    num_examples, _ = X.shape
    num_kernels = len(lengths)

    _X = np.zeros((num_examples, num_kernels * 2), dtype=np.float64)

    for i in range(num_examples):
        for j in range(num_kernels):
            ppv, max_val = apply_kernel(
                X[i],
                weights[j],
                biases[j],
                dilations[j],
                paddings[j]
            )

            _X[i, 2*j] = ppv
            _X[i, 2*j + 1] = max_val

    return _X

def apply_sfa_transform(
    ts: np.ndarray,
    window_size: int,
    word_length: int,
    alphabet_size: int,
    norm: bool = False
) -> List[str]:

    ts_length = len(ts)

    # Handle edge cases
    if window_size > ts_length:
        return []

    words = []

    # Slide window across time series
    for i in range(ts_length - window_size + 1):
        window = ts[i:i + window_size]

        # Compute DFT
        fft_coeffs = np.fft.fft(window)

        # Take magnitude (power) of coefficients
        power = np.abs(fft_coeffs[:word_length])

        # Normalize if requested (drop first coefficient)
        if norm and len(power) > 0:
            power = power[1:]

        # Discretize to symbols
        # Simple approach: use quantiles
        quantiles = np.linspace(0, 100, alphabet_size + 1)
        symbols = np.digitize(power, np.percentile(power, quantiles)) - 1

        # Clip to valid alphabet range
        symbols = np.clip(symbols, 0, alphabet_size - 1)

        # Convert to word string
        word = ''.join([str(s) for s in symbols])
        words.append(word)

    return words


def build_word_dictionary(
    words_list: List[List[str]]
) -> Dict[str, int]:

    dictionary = defaultdict(int)

    for words in words_list:
        for word in words:
            dictionary[word] += 1

    return dict(dictionary)


def extract_boss_features(
    words: List[str],
    dictionary: Dict[str, int]
) -> np.ndarray:

    # Create feature vector based on dictionary
    feature_vector = np.zeros(len(dictionary), dtype=np.float64)

    # Count word occurrences
    word_to_idx = {word: idx for idx, word in enumerate(dictionary.keys())}

    for word in words:
        if word in word_to_idx:
            feature_vector[word_to_idx[word]] += 1

    # Normalize by number of windows
    if len(words) > 0:
        feature_vector = feature_vector / len(words)

    return feature_vector, word_to_idx


def boss_distance(
    hist1: np.ndarray,
    hist2: np.ndarray,
    use_asymmetric: bool = True
) -> float:

    if use_asymmetric:
        # Asymmetric BOSS distance
        # Only penalize words that appear in hist1 but not in hist2
        diff = np.maximum(hist1 - hist2, 0)
        return np.sum(diff)
    else:
        # Euclidean distance
        return np.linalg.norm(hist1 - hist2)