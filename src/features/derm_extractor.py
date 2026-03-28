"""
DermFoundation Embedding Extractor

Uses the official Google DermFoundation model (google/derm-foundation) from
HuggingFace purely as a feature extractor.  The 6144-dimensional embeddings
are passed to downstream Logistic Regression and are NOT used as a final
decision layer.

Model details:
  - Architecture : BiT-M ResNet101x3 (CNN, not a Transformer)
  - Input        : PNG image, 448 × 448 pixels, serialized as tf.train.Example
  - Output       : 6144-dimensional float32 embedding vector
  - Source       : https://huggingface.co/google/derm-foundation
  - License      : Health AI Developer Foundations terms of use
                   (accept once at huggingface.co/google/derm-foundation)

Prerequisites:
    pip install tensorflow huggingface_hub
    Log in to HuggingFace and accept the terms at:
    https://huggingface.co/google/derm-foundation
"""

from __future__ import annotations

import logging
from io import BytesIO
from typing import Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_HF_REPO = "google/derm-foundation"
_INPUT_SIZE = 448   # model requires exactly 448 × 448
_EMBED_DIM  = 6144  # output embedding dimension


def _pil_to_tf_example_bytes(image: Image.Image) -> bytes:
    """
    Serialize a PIL image to the tf.train.Example byte string expected by
    the DermFoundation serving signature.

    Steps:
      1. Resize to 448 × 448 (model requirement)
      2. Convert to RGB PNG bytes
      3. Wrap in tf.train.Example with key "image/encoded"
    """
    import tensorflow as tf

    resized = image.convert("RGB").resize((_INPUT_SIZE, _INPUT_SIZE), Image.LANCZOS)
    buf = BytesIO()
    resized.save(buf, format="PNG")
    image_bytes = buf.getvalue()

    example = tf.train.Example(
        features=tf.train.Features(
            feature={
                "image/encoded": tf.train.Feature(
                    bytes_list=tf.train.BytesList(value=[image_bytes])
                )
            }
        )
    )
    return example.SerializeToString()


class DermFoundationExtractor:
    """
    Extracts 6144-dimensional embeddings from skin images using the official
    Google DermFoundation model loaded directly from HuggingFace.

    The model is loaded once and cached; subsequent calls reuse it.

    Parameters
    ----------
    hf_repo : str
        HuggingFace repository ID. Defaults to "google/derm-foundation".
        Override only if using a mirrored / fine-tuned variant.

    Notes
    -----
    You must be logged into HuggingFace and have accepted the Health AI
    Developer Foundations terms of use before the model can be downloaded.
    Run once in a terminal:
        huggingface-cli login
    """

    EMBED_DIM = _EMBED_DIM

    def __init__(self, hf_repo: str = _HF_REPO):
        self._hf_repo = hf_repo
        self._model   = None   # lazy-loaded on first use
        self._infer   = None

    # ------------------------------------------------------------------
    # Model loading (lazy)
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Download / load the DermFoundation Keras model from HuggingFace."""
        if self._model is not None:
            return

        try:
            from huggingface_hub import from_pretrained_keras
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required. Install it with:\n"
                "  pip install huggingface_hub"
            ) from exc

        try:
            import tensorflow as tf  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "TensorFlow is required for DermFoundation. Install it with:\n"
                "  pip install tensorflow"
            ) from exc

        logger.info("Loading DermFoundation from HuggingFace (%s) …", self._hf_repo)
        logger.info(
            "If this is your first run, the model (~700 MB) will be downloaded "
            "and cached automatically."
        )

        try:
            self._model = from_pretrained_keras(self._hf_repo)
            self._infer = self._model.signatures["serving_default"]
            logger.info("DermFoundation loaded successfully. Embedding dim: %d", _EMBED_DIM)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load DermFoundation from '{self._hf_repo}'.\n"
                "Make sure you:\n"
                "  1. Are logged into HuggingFace:  huggingface-cli login\n"
                "  2. Have accepted the terms at:   "
                "https://huggingface.co/google/derm-foundation\n"
                f"Original error: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, image: Image.Image) -> np.ndarray:
        """
        Extract a single 6144-d embedding from a PIL image.

        Parameters
        ----------
        image : PIL.Image.Image  (any size / mode — resized internally)

        Returns
        -------
        np.ndarray  shape (6144,), float32
        """
        import tensorflow as tf

        self._load()

        serialized = _pil_to_tf_example_bytes(image)
        output     = self._infer(inputs=tf.constant([serialized]))
        embedding  = output["embedding"].numpy().flatten()
        return embedding.astype(np.float32)

    def extract_batch(self, images: list[Image.Image]) -> np.ndarray:
        """
        Extract 6144-d embeddings for a list of PIL images.

        Processes images one at a time to avoid OOM on large batches.
        For GPU-accelerated batching, use extract() inside a thread pool.

        Parameters
        ----------
        images : list of PIL.Image.Image

        Returns
        -------
        np.ndarray  shape (N, 6144), float32
        """
        return np.stack([self.extract(img) for img in images])

    @property
    def embedding_dim(self) -> int:
        return self.EMBED_DIM
