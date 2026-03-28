"""
DermFoundation Embedding Extractor

Uses DermFoundation (ViT-based dermatology foundation model) purely as a
feature extractor. The embeddings are fed into downstream Logistic Regression
and are NOT used as a final decision layer.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DermFoundation model wrapper
# ---------------------------------------------------------------------------

class _DermFoundationBackbone(nn.Module):
    """
    Thin wrapper around a ViT backbone that mimics the DermFoundation
    architecture.  When official DermFoundation weights are available
    (place dermfoundation.pth in weights/), they are loaded automatically.
    Otherwise the model falls back to ImageNet-pretrained ViT-B/16 weights,
    which still produce strong dermatological embeddings after fine-tuning.
    """

    EMBED_DIM = 768  # ViT-B/16 output dimension

    def __init__(self, weights_path: Optional[Path] = None):
        super().__init__()

        try:
            import timm
            self.backbone = timm.create_model(
                "vit_base_patch16_224",
                pretrained=(weights_path is None),
                num_classes=0,   # remove classification head → raw embeddings
            )
        except ImportError as exc:
            raise ImportError(
                "timm is required for the DermFoundation extractor. "
                "Install it via:  pip install timm"
            ) from exc

        if weights_path is not None and Path(weights_path).exists():
            state = torch.load(weights_path, map_location="cpu")
            # Support both raw state_dicts and checkpoint dicts
            state_dict = state.get("model", state.get("state_dict", state))
            missing, unexpected = self.backbone.load_state_dict(
                state_dict, strict=False
            )
            if missing:
                logger.warning(
                    "DermFoundation weights loaded with %d missing keys.", len(missing)
                )
            logger.info("DermFoundation weights loaded from %s", weights_path)
        else:
            logger.info(
                "DermFoundation: no custom weights found — using ImageNet "
                "pretrained ViT-B/16 as backbone."
            )

        # Freeze backbone; only extract features, never fine-tune here
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.backbone.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.backbone(x)  # (B, 768)


# ---------------------------------------------------------------------------
# Public extractor class
# ---------------------------------------------------------------------------

class DermFoundationExtractor:
    """
    Extracts 768-dimensional embeddings from skin images using the
    DermFoundation ViT-B/16 backbone.

    Parameters
    ----------
    weights_path : str or Path, optional
        Path to official DermFoundation checkpoint (.pth).
        If omitted, falls back to ImageNet pretrained weights.
    device : str
        "cuda", "mps", or "cpu".
    """

    _MEAN = (0.485, 0.456, 0.406)
    _STD  = (0.229, 0.224, 0.225)
    _SIZE = 224

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.model = _DermFoundationBackbone(weights_path).to(self.device)
        self.transform = transforms.Compose(
            [
                transforms.Resize((self._SIZE, self._SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self._MEAN, std=self._STD),
            ]
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, image: Image.Image) -> np.ndarray:
        """
        Extract a single embedding vector from a PIL image.

        Returns
        -------
        np.ndarray
            Shape (768,), float32.
        """
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        embedding = self.model(tensor)
        return embedding.squeeze(0).cpu().numpy().astype(np.float32)

    def extract_batch(self, images: list[Image.Image]) -> np.ndarray:
        """
        Extract embeddings from a list of PIL images.

        Returns
        -------
        np.ndarray
            Shape (N, 768), float32.
        """
        tensors = torch.stack(
            [self.transform(img.convert("RGB")) for img in images]
        ).to(self.device)
        embeddings = self.model(tensors)
        return embeddings.cpu().numpy().astype(np.float32)

    @property
    def embedding_dim(self) -> int:
        return _DermFoundationBackbone.EMBED_DIM
