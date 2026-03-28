"""
Feature Combiner

Merges DermFoundation embeddings (6144-d) with handcrafted features (14-d)
into a single feature vector (6158-d) ready for scaling and classification.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .derm_extractor import DermFoundationExtractor
from .handcrafted import HandcraftedFeatureExtractor


class FeatureCombiner:
    """
    Combines DermFoundation embeddings with handcrafted features.

    Final feature layout:
        [0    : 6144]  DermFoundation BiT-M ResNet101x3 embedding
        [6144 : 6158]  Handcrafted (GLCM ×6, HSV ×6, Sobel/Laplacian ×2)
        Total          6158 float32 values

    Parameters
    ----------
    derm_extractor : DermFoundationExtractor
    handcrafted_extractor : HandcraftedFeatureExtractor
    """

    def __init__(
        self,
        derm_extractor: DermFoundationExtractor,
        handcrafted_extractor: HandcraftedFeatureExtractor,
    ):
        self.derm = derm_extractor
        self.hc   = handcrafted_extractor
        self.feature_dim = derm_extractor.embedding_dim + HandcraftedFeatureExtractor.FEATURE_DIM

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, image: Image.Image) -> np.ndarray:
        """
        Extract and concatenate all features for a single image.

        Returns
        -------
        np.ndarray  shape (6158,), float32
        """
        derm_vec = self.derm.extract(image)   # (6144,)
        hc_vec   = self.hc.extract(image)     # (14,)
        return np.concatenate([derm_vec, hc_vec]).astype(np.float32)

    def extract_batch(self, images: list[Image.Image]) -> np.ndarray:
        """
        Extract combined features for a list of images.

        Returns
        -------
        np.ndarray  shape (N, 6158), float32
        """
        derm_batch = self.derm.extract_batch(images)   # (N, 6144)
        hc_batch   = self.hc.extract_batch(images)     # (N, 14)
        return np.concatenate([derm_batch, hc_batch], axis=1).astype(np.float32)
