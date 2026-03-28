"""
Training Script — DermFoundation + Logistic Regression Skin Classifier

Usage:
    python train.py --data_dir data/raw --output weights/classifier.joblib

Expected data directory layout:
    data/raw/
        acne/
            img001.jpg
            img002.jpg
            ...
        eczema/
            img001.jpg
            ...
        healthy/
            ...
        ... (one folder per class)

The script will:
  1. Walk the data directory and collect (image_path, label) pairs
  2. Split into train / val sets (80/20 stratified)
  3. Extract combined features (DermFoundation + handcrafted) for every image
  4. Train SkinClassifier (scaler → outlier removal → LR)
  5. Evaluate on validation set and print metrics
  6. Save classifier bundle to output path
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent))

from src.features import DermFoundationExtractor, FeatureCombiner, HandcraftedFeatureExtractor
from src.model import SkinClassifier
from src.pipeline import ImagePreprocessor
from src.utils import setup_logging

logger = logging.getLogger(__name__)

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def collect_samples(data_dir: Path) -> Tuple[List[Path], List[str]]:
    """Walk data_dir, returning (paths, labels) lists."""
    paths, labels = [], []
    for class_dir in sorted(data_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name
        images = [
            f for f in class_dir.iterdir()
            if f.suffix.lower() in SUPPORTED_EXTS
        ]
        if not images:
            logger.warning("No images found in %s — skipping.", class_dir)
            continue
        paths.extend(images)
        labels.extend([label] * len(images))
        logger.info("  %s: %d images", label, len(images))
    return paths, labels


def extract_features(
    paths: List[Path],
    labels: List[str],
    combiner: FeatureCombiner,
    preprocessor: ImagePreprocessor,
    cache_path: Path | None = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Extract combined features for all images.
    Optionally caches to .npz to avoid recomputing on re-runs.
    """
    if cache_path and cache_path.exists():
        logger.info("Loading cached features from %s", cache_path)
        data   = np.load(cache_path, allow_pickle=True)
        X      = data["X"].astype(np.float32)
        y      = list(data["y"])
        return X, y

    X_list: List[np.ndarray] = []
    y_out:  List[str]        = []

    for i, (path, label) in enumerate(zip(paths, labels)):
        if i % 50 == 0:
            logger.info("  Extracting features: %d / %d", i, len(paths))
        try:
            img  = Image.open(path)
            prep = preprocessor.process(img)
            if not prep.passed_quality:
                logger.debug("Quality fail (%s): %s", path.name, prep.quality_reason)
            vec  = combiner.extract(prep.image)
            X_list.append(vec)
            y_out.append(label)
        except Exception as exc:
            logger.warning("Skipping %s: %s", path, exc)

    X = np.stack(X_list).astype(np.float32)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=X, y=np.array(y_out))
        logger.info("Features cached to %s", cache_path)

    return X, y_out


# ---------------------------------------------------------------------------
# Hyperparameter search
# ---------------------------------------------------------------------------

def tune_C(
    X_train: np.ndarray,
    y_train: List[str],
    C_grid: List[float] | None = None,
) -> float:
    """
    Simple k-fold cross-validation to select the best C value.

    Returns the C with the highest mean CV accuracy.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    if C_grid is None:
        C_grid = [0.001, 0.01, 0.1, 1.0, 5.0, 10.0]

    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    enc    = LabelEncoder()
    y_enc  = enc.fit_transform(y_train)

    best_C, best_score = 1.0, 0.0
    for C in C_grid:
        fold_accs = []
        for train_idx, val_idx in skf.split(X_train, y_enc):
            scaler = StandardScaler()
            X_tr   = scaler.fit_transform(X_train[train_idx])
            X_va   = scaler.transform(X_train[val_idx])
            clf    = LogisticRegression(
                C=C, max_iter=1000, class_weight="balanced",
                multi_class="multinomial", solver="lbfgs", n_jobs=-1,
            )
            clf.fit(X_tr, y_enc[train_idx])
            acc = float((clf.predict(X_va) == y_enc[val_idx]).mean())
            fold_accs.append(acc)
        mean_acc = float(np.mean(fold_accs))
        logger.info("  C=%-6s  CV accuracy=%.4f", C, mean_acc)
        if mean_acc > best_score:
            best_score = mean_acc
            best_C     = C

    logger.info("Best C=%s  (CV accuracy=%.4f)", best_C, best_score)
    return best_C


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DermFoundation + LR skin classifier")
    p.add_argument("--data_dir",   type=Path, default=Path("data/raw"),
                   help="Root directory with one sub-folder per class")
    p.add_argument("--output",     type=Path, default=Path("weights/classifier.joblib"),
                   help="Output path for the classifier bundle")
    p.add_argument("--derm_weights", type=Path, default=None,
                   help="Optional DermFoundation .pth checkpoint")
    p.add_argument("--device",     type=str,  default="cpu",
                   choices=["cpu", "cuda", "mps"])
    p.add_argument("--test_size",  type=float, default=0.20,
                   help="Fraction of data held out for evaluation (default 0.20)")
    p.add_argument("--C",          type=float, default=None,
                   help="LR regularization C (if omitted, auto-tuned via CV)")
    p.add_argument("--threshold",  type=float, default=0.80,
                   help="Confidence threshold for predictions (default 0.80)")
    p.add_argument("--cache_features", action="store_true",
                   help="Cache extracted features to data/processed/features.npz")
    p.add_argument("--outlier_strategy", default="iqr", choices=["iqr", "zscore"])
    p.add_argument("--log_file",   type=Path, default=None)
    p.add_argument("--seed",       type=int,  default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(log_file=args.log_file)
    random.seed(args.seed)
    np.random.seed(args.seed)

    logger.info("=" * 60)
    logger.info("  Skin Analysis Training — DermFoundation + LR")
    logger.info("=" * 60)

    # --- Collect data ---
    logger.info("Scanning data directory: %s", args.data_dir)
    paths, labels = collect_samples(args.data_dir)
    if not paths:
        logger.error("No images found under %s. Aborting.", args.data_dir)
        sys.exit(1)
    logger.info("Total images: %d, classes: %d", len(paths), len(set(labels)))

    # --- Build feature extractors ---
    logger.info("Building feature extractors (device=%s) ...", args.device)
    preprocessor = ImagePreprocessor(target_size=224, skip_quality_check=True)
    derm_ext     = DermFoundationExtractor(
        weights_path=args.derm_weights, device=args.device
    )
    hc_ext   = HandcraftedFeatureExtractor()
    combiner = FeatureCombiner(derm_ext, hc_ext)

    # --- Extract features ---
    cache_path = Path("data/processed/features.npz") if args.cache_features else None
    logger.info("Extracting features ...")
    X, y = extract_features(paths, labels, combiner, preprocessor, cache_path)
    logger.info("Feature matrix shape: %s", X.shape)

    # --- Train / val split ---
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )
    logger.info(
        "Train: %d  |  Val: %d", len(X_train), len(X_val)
    )

    # --- Hyperparameter tuning ---
    if args.C is None:
        logger.info("Auto-tuning C via 5-fold cross-validation ...")
        best_C = tune_C(X_train, y_train)
    else:
        best_C = args.C
        logger.info("Using provided C=%s", best_C)

    # --- Train classifier ---
    logger.info("Training classifier (C=%s, outlier=%s) ...", best_C, args.outlier_strategy)
    clf = SkinClassifier(
        confidence_threshold=args.threshold,
        C=best_C,
        max_iter=1000,
        class_weight="balanced",
        outlier_strategy=args.outlier_strategy,
    )
    clf.fit(X_train, y_train, remove_outliers=True)

    # --- Evaluate ---
    logger.info("Evaluating on validation set (%d samples) ...", len(X_val))
    metrics = clf.evaluate(X_val, y_val)
    logger.info("─" * 40)
    logger.info("  Accuracy        : %.4f  (%.1f %%)", metrics["accuracy"], metrics["accuracy"] * 100)
    logger.info("  Macro Precision : %.4f", metrics["macro_precision"])
    logger.info("  Macro Recall    : %.4f", metrics["macro_recall"])
    logger.info("  Macro F1        : %.4f", metrics["macro_f1"])
    logger.info("─" * 40)

    acc = metrics["accuracy"]
    if acc >= 0.90:
        logger.info("Accuracy >= 90 %% — excellent.")
    elif acc >= 0.80:
        logger.info("Accuracy >= 80 %% — meets minimum target.")
    else:
        logger.warning(
            "Accuracy %.1f %% is below the 80 %% target. "
            "Consider more data, better DermFoundation weights, or C tuning.",
            acc * 100,
        )

    # --- Save ---
    clf.save(args.output)
    logger.info("Classifier saved to %s", args.output)
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
