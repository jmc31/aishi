"""
Image Preprocessor

Steps:
  1. Quality Check  — blur detection, brightness range, minimum resolution
  2. ROI Extraction — skin region isolation via YCbCr / HSV skin mask
  3. Normalization  — resize, histogram equalization (CLAHE on L channel)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class PreprocessResult:
    image: Image.Image           # preprocessed PIL image ready for feature extraction
    passed_quality: bool
    quality_reason: str          # empty string if passed
    roi_coverage: float          # fraction of image that is detected skin (0–1)


# ---------------------------------------------------------------------------
# Quality thresholds (tunable)
# ---------------------------------------------------------------------------

_MIN_RESOLUTION = (64, 64)         # width × height in pixels
_LAPLACIAN_VAR_THRESHOLD = 50.0    # below → too blurry
_MIN_BRIGHTNESS = 20               # 0–255 mean pixel value
_MAX_BRIGHTNESS = 235


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_quality(bgr: np.ndarray) -> Tuple[bool, str]:
    """Return (passed, reason_string)."""
    h, w = bgr.shape[:2]
    if w < _MIN_RESOLUTION[0] or h < _MIN_RESOLUTION[1]:
        return False, f"Resolution too low: {w}×{h} (min {_MIN_RESOLUTION[0]}×{_MIN_RESOLUTION[1]})"

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_score < _LAPLACIAN_VAR_THRESHOLD:
        return False, f"Image too blurry (Laplacian var={blur_score:.1f} < {_LAPLACIAN_VAR_THRESHOLD})"

    brightness = float(gray.mean())
    if brightness < _MIN_BRIGHTNESS:
        return False, f"Image too dark (mean={brightness:.1f})"
    if brightness > _MAX_BRIGHTNESS:
        return False, f"Image too bright / overexposed (mean={brightness:.1f})"

    return True, ""


def _skin_mask_ycbcr(bgr: np.ndarray) -> np.ndarray:
    """
    Detect skin pixels using YCbCr thresholding.
    Returns a binary mask (uint8, 0 or 255).
    """
    ycbcr = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = ycbcr[:, :, 0], ycbcr[:, :, 1], ycbcr[:, :, 2]
    mask = (
        (y  >= 80)  & (y  <= 240) &
        (cr >= 133) & (cr <= 173) &
        (cb >= 77)  & (cb <= 127)
    ).astype(np.uint8) * 255

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    return mask


def _extract_roi(bgr: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Crop the tightest bounding box around the largest skin region.
    Returns (cropped_bgr, skin_coverage_fraction).
    Falls back to the original frame if no skin is detected.
    """
    coverage = float(mask.sum()) / (mask.size * 255)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        logger.warning("No skin region detected; using full image as ROI.")
        return bgr, coverage

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    # Add a small margin (5 %)
    pad_x = max(1, int(w * 0.05))
    pad_y = max(1, int(h * 0.05))
    img_h, img_w = bgr.shape[:2]
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)

    return bgr[y1:y2, x1:x2], coverage


def _normalize(bgr: np.ndarray, target_size: int = 448) -> np.ndarray:
    """
    Normalize image:
      - Resize to target_size × target_size
      - Apply CLAHE on L channel (LAB color space) for contrast enhancement
    """
    resized = cv2.resize(bgr, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)

    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return enhanced


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class ImagePreprocessor:
    """
    Runs quality check → ROI extraction → normalization on a PIL image.

    Parameters
    ----------
    target_size : int
        Output image size (square). Default 448 (matches DermFoundation input).
    skip_quality_check : bool
        If True, bypass the quality check (useful for batch training).
    """

    def __init__(self, target_size: int = 448, skip_quality_check: bool = False):
        self.target_size = target_size
        self.skip_quality_check = skip_quality_check

    def process(self, image: Image.Image) -> PreprocessResult:
        """
        Full preprocessing pipeline for a single image.

        Returns
        -------
        PreprocessResult
        """
        bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)

        # --- Quality Check ---
        if not self.skip_quality_check:
            passed, reason = _check_quality(bgr)
        else:
            passed, reason = True, ""

        if not passed:
            # Return the original (resized) image; caller decides what to do
            fallback = cv2.resize(bgr, (self.target_size, self.target_size))
            pil_out  = Image.fromarray(cv2.cvtColor(fallback, cv2.COLOR_BGR2RGB))
            return PreprocessResult(
                image=pil_out,
                passed_quality=False,
                quality_reason=reason,
                roi_coverage=0.0,
            )

        # --- Skin Mask & ROI ---
        mask   = _skin_mask_ycbcr(bgr)
        roi, coverage = _extract_roi(bgr, mask)

        # --- Normalization ---
        normalized = _normalize(roi, self.target_size)

        pil_out = Image.fromarray(cv2.cvtColor(normalized, cv2.COLOR_BGR2RGB))
        return PreprocessResult(
            image=pil_out,
            passed_quality=True,
            quality_reason="",
            roi_coverage=coverage,
        )
