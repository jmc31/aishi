"""
Handcrafted Feature Engineering

Computes three groups of features from a skin image:
  1. Texture metrics  — GLCM contrast, dissimilarity, homogeneity, energy, entropy
  2. Color statistics — HSV channel means and variances (6 values)
  3. Edge / pore density — Sobel magnitude mean + Laplacian variance

Total: 12 float32 features per image.
"""

from __future__ import annotations

import logging
from typing import Tuple

import cv2
import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

logger = logging.getLogger(__name__)

_GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
_GLCM_DISTANCES = [1, 3]
_GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]


def _to_cv2_bgr(image: Image.Image) -> np.ndarray:
    """Convert PIL Image → uint8 BGR numpy array."""
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# 1. Texture (GLCM)
# ---------------------------------------------------------------------------

def extract_texture_features(gray: np.ndarray) -> np.ndarray:
    """
    Compute GLCM-based texture metrics.

    Parameters
    ----------
    gray : np.ndarray  (H, W), uint8

    Returns
    -------
    np.ndarray  shape (6,)
        [contrast_mean, dissimilarity_mean, homogeneity_mean,
         energy_mean, correlation_mean, entropy]
    """
    glcm = graycomatrix(
        gray,
        distances=_GLCM_DISTANCES,
        angles=_GLCM_ANGLES,
        levels=256,
        symmetric=True,
        normed=True,
    )

    features = []
    for prop in _GLCM_PROPS:
        values = graycoprops(glcm, prop).flatten()
        features.append(float(values.mean()))

    # Shannon entropy of the GLCM
    glcm_norm = glcm / (glcm.sum() + 1e-10)
    entropy = float(-np.sum(glcm_norm * np.log2(glcm_norm + 1e-10)))
    features.append(entropy)

    return np.array(features, dtype=np.float32)  # (6,)


# ---------------------------------------------------------------------------
# 2. Color statistics (HSV)
# ---------------------------------------------------------------------------

def extract_color_features(bgr: np.ndarray) -> np.ndarray:
    """
    Compute HSV channel mean and variance.

    Parameters
    ----------
    bgr : np.ndarray  (H, W, 3), uint8

    Returns
    -------
    np.ndarray  shape (6,)
        [H_mean, S_mean, V_mean, H_var, S_var, V_var]
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    features = []
    for ch in range(3):
        channel = hsv[:, :, ch]
        features.append(float(channel.mean()))
        features.append(float(channel.var()))
    return np.array(features, dtype=np.float32)  # (6,)


# ---------------------------------------------------------------------------
# 3. Edge / pore density (Sobel + Laplacian)
# ---------------------------------------------------------------------------

def extract_edge_features(gray: np.ndarray) -> np.ndarray:
    """
    Compute edge and pore density proxies.

    Parameters
    ----------
    gray : np.ndarray  (H, W), uint8

    Returns
    -------
    np.ndarray  shape (2,)
        [sobel_mean_magnitude, laplacian_variance]
    """
    # Sobel
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    sobel_mean = float(sobel_mag.mean())

    # Laplacian variance (focus / pore sharpness proxy)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(laplacian.var())

    return np.array([sobel_mean, lap_var], dtype=np.float32)  # (2,)


# ---------------------------------------------------------------------------
# Public extractor class
# ---------------------------------------------------------------------------

class HandcraftedFeatureExtractor:
    """
    Combines texture, color, and edge features into a single feature vector.

    Feature layout (14 values total):
        [0:6]   Texture (GLCM contrast, dissimilarity, homogeneity,
                         energy, correlation, entropy)
        [6:12]  Color   (HSV H_mean, S_mean, V_mean, H_var, S_var, V_var)
        [12:14] Edge    (Sobel mean magnitude, Laplacian variance)
    """

    FEATURE_DIM = 14
    FEATURE_NAMES = [
        "glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity",
        "glcm_energy", "glcm_correlation", "glcm_entropy",
        "hsv_h_mean", "hsv_s_mean", "hsv_v_mean",
        "hsv_h_var",  "hsv_s_var",  "hsv_v_var",
        "sobel_mean", "laplacian_var",
    ]

    def extract(self, image: Image.Image) -> np.ndarray:
        """
        Extract all handcrafted features from a PIL image.

        Returns
        -------
        np.ndarray  shape (14,), float32
        """
        bgr  = _to_cv2_bgr(image)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        texture = extract_texture_features(gray)   # (6,)
        color   = extract_color_features(bgr)      # (6,)
        edge    = extract_edge_features(gray)      # (2,)

        return np.concatenate([texture, color, edge])  # (14,)

    def extract_batch(self, images: list[Image.Image]) -> np.ndarray:
        """
        Extract features from a list of PIL images.

        Returns
        -------
        np.ndarray  shape (N, 14), float32
        """
        return np.stack([self.extract(img) for img in images])
