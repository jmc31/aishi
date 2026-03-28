"""
SkinAnalysisPipeline — Full End-to-End Inference Pipeline

Flow:
    Image (PIL)
      → ImagePreprocessor  (quality check, ROI, CLAHE normalization)
      → FeatureCombiner    (DermFoundation 768-d + Handcrafted 14-d → 782-d)
      → SkinClassifier     (StandardScaler → LogisticRegression → confidence filter)
      → build_recommendation
      → AnalysisOutput
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class AnalysisOutput:
    """Complete result of a single skin analysis."""

    # Image quality
    passed_quality: bool
    quality_reason: str
    roi_coverage_pct: float

    # Prediction
    condition: str
    is_certain: bool
    confidence_pct: float
    all_probabilities: Dict[str, float]

    # Recommendation
    description: str
    severity: str
    recommendations: List[str]
    see_doctor: bool
    urgency: Optional[str]

    # Meta
    inference_time_ms: float = 0.0

    def to_dict(self) -> Dict:
        d = asdict(self)
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def __str__(self) -> str:
        lines = [
            "=" * 60,
            "  SKIN ANALYSIS REPORT",
            "=" * 60,
            f"  Condition   : {self.condition}",
            f"  Confidence  : {self.confidence_pct:.1f} %",
            f"  Severity    : {self.severity}",
            f"  See Doctor  : {'YES' if self.see_doctor else 'No'}",
        ]
        if self.urgency:
            lines.append(f"  Urgency     : {self.urgency}")
        lines += [
            "",
            "  Recommendations:",
        ]
        for i, rec in enumerate(self.recommendations, 1):
            lines.append(f"    {i}. {rec}")
        if not self.passed_quality:
            lines += [
                "",
                f"  [!] Quality warning: {self.quality_reason}",
            ]
        lines += [
            "",
            f"  Inference time: {self.inference_time_ms:.1f} ms",
            "=" * 60,
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pipeline class
# ---------------------------------------------------------------------------

class SkinAnalysisPipeline:
    """
    Assembles all pipeline stages into a single callable object.

    Parameters
    ----------
    preprocessor   : ImagePreprocessor
    feature_combiner : FeatureCombiner
    classifier     : SkinClassifier
    """

    def __init__(self, preprocessor, feature_combiner, classifier):
        from ..utils.recommendations import build_recommendation

        self.preprocessor  = preprocessor
        self.features      = feature_combiner
        self.classifier    = classifier
        self._recommend    = build_recommendation

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, image: Image.Image) -> AnalysisOutput:
        """
        Run the full pipeline on a single PIL image.

        Parameters
        ----------
        image : PIL.Image.Image

        Returns
        -------
        AnalysisOutput
        """
        t0 = time.perf_counter()

        # 1. Preprocess
        prep = self.preprocessor.process(image)

        # 2. Extract combined features (even if quality failed — still run,
        #    but caller can decide to surface the quality warning)
        feature_vec = self.features.extract(prep.image)

        # 3. Classify
        result = self.classifier.predict(feature_vec)

        # 4. Build recommendation
        rec = self._recommend(result.label, result.confidence)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not prep.passed_quality:
            logger.warning(
                "Quality check failed: %s — result may be unreliable.",
                prep.quality_reason,
            )

        return AnalysisOutput(
            passed_quality=prep.passed_quality,
            quality_reason=prep.quality_reason,
            roi_coverage_pct=round(prep.roi_coverage * 100, 1),
            condition=result.label,
            is_certain=result.is_certain,
            confidence_pct=round(result.confidence * 100, 1),
            all_probabilities={k: round(v * 100, 2) for k, v in result.all_probs.items()},
            description=rec["description"],
            severity=rec["severity"],
            recommendations=rec["recommendations"],
            see_doctor=rec["see_doctor"],
            urgency=rec["urgency"],
            inference_time_ms=round(elapsed_ms, 1),
        )

    def analyze_path(self, image_path: str | Path) -> AnalysisOutput:
        """Convenience wrapper that opens an image file and runs analyze()."""
        image = Image.open(image_path)
        return self.analyze(image)

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def save_classifier(self, path: str | Path) -> None:
        """Save only the trained classifier bundle (scaler + LR model)."""
        self.classifier.save(path)

    @classmethod
    def build(
        cls,
        classifier_path: str | Path,
        derm_weights_path: Optional[str | Path] = None,
        device: str = "cpu",
        confidence_threshold: float = 0.80,
    ) -> "SkinAnalysisPipeline":
        """
        Factory: build a pipeline from a saved classifier file.

        Parameters
        ----------
        classifier_path     : path to .joblib classifier bundle
        derm_weights_path   : optional DermFoundation checkpoint
        device              : "cpu", "cuda", or "mps"
        confidence_threshold: override the saved threshold if desired
        """
        from ..features import DermFoundationExtractor, FeatureCombiner, HandcraftedFeatureExtractor
        from ..model   import SkinClassifier
        from .preprocessor import ImagePreprocessor

        preprocessor = ImagePreprocessor(target_size=224)
        derm_ext     = DermFoundationExtractor(weights_path=derm_weights_path, device=device)
        hc_ext       = HandcraftedFeatureExtractor()
        combiner     = FeatureCombiner(derm_ext, hc_ext)
        classifier   = SkinClassifier.load(classifier_path)
        classifier.confidence_threshold = confidence_threshold

        return cls(preprocessor, combiner, classifier)
