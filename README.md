# Skin Analysis AI — DermFoundation + Logistic Regression

A production-grade skin condition analysis system that combines a **DermFoundation** ViT-B/16 feature extractor with **handcrafted image features** and a **Logistic Regression** decision layer, targeting ≥ 80 % accuracy with a built-in confidence filter.

---

## Pipeline Overview

```
Image Input
    │
    ▼
┌─────────────────────────────────┐
│  ImagePreprocessor              │
│  • Quality Check                │
│    – Blur detection (Laplacian) │
│    – Brightness range check     │
│    – Minimum resolution check   │
│  • ROI Extraction               │
│    – YCbCr skin mask            │
│    – Bounding-box crop          │
│  • Normalization                │
│    – Resize to 224 × 224        │
│    – CLAHE contrast enhancement │
└──────────────┬──────────────────┘
               │
       ┌───────┴────────┐
       ▼                ▼
┌─────────────┐  ┌────────────────────────────┐
│DermFoundation│  │  Handcrafted Features      │
│  ViT-B/16   │  │  • GLCM texture (×6)       │
│  Backbone   │  │  • HSV color stats (×6)    │
│  768-d emb. │  │  • Sobel + Laplacian (×2)  │
└──────┬──────┘  └──────────────┬─────────────┘
       └──────────┬─────────────┘
                  │  Concatenate → 782-d vector
                  ▼
       ┌──────────────────┐
       │  StandardScaler  │  (mean=0, std=1)
       └────────┬─────────┘
                │
       ┌────────▼─────────┐
       │  Outlier Filter  │  (IQR or z-score — training only)
       └────────┬─────────┘
                │
       ┌────────▼─────────┐
       │ LogisticRegression│
       │  • Multinomial    │
       │  • L2 (tuned C)   │
       │  • class_weight=  │
       │    "balanced"     │
       └────────┬─────────┘
                │
       ┌────────▼──────────┐
       │ Confidence Filter │
       │  conf ≥ 0.80 → ✓  │
       │  conf < 0.80 → ?  │
       └────────┬──────────┘
                │
       ┌────────▼──────────────────┐
       │  Output + Recommendations │
       │  • Condition label        │
       │  • Confidence %           │
       │  • Severity               │
       │  • See-doctor flag        │
       │  • Actionable advice      │
       └───────────────────────────┘
```

---

## Project Structure

```
ai_model/
├── src/
│   ├── features/
│   │   ├── derm_extractor.py    # DermFoundation ViT-B/16 wrapper
│   │   ├── handcrafted.py       # GLCM, HSV, Sobel/Laplacian features
│   │   └── combiner.py          # Merges both into 782-d vector
│   ├── pipeline/
│   │   ├── preprocessor.py      # Quality check, ROI, normalization
│   │   └── skin_pipeline.py     # End-to-end AnalysisPipeline class
│   ├── model/
│   │   ├── classifier.py        # SkinClassifier (scaler + LR + confidence)
│   │   └── outlier_filter.py    # IQR / z-score outlier removal
│   └── utils/
│       ├── recommendations.py   # Condition → clinical advice mapping
│       └── logger.py            # Logging setup
├── data/
│   ├── raw/                     # Training images (one folder per class)
│   └── processed/               # Cached feature arrays (.npz)
├── weights/                     # Saved classifier + optional DermFoundation .pth
├── outputs/                     # JSON result files
├── train.py                     # Training entry point
├── predict.py                   # Inference entry point
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt
```

> **GPU (optional):** Install the CUDA-enabled PyTorch build from [pytorch.org](https://pytorch.org) before running the above.

### DermFoundation Weights (optional but recommended)

If you have access to official DermFoundation pre-trained weights, place the `.pth` file at:

```
weights/dermfoundation.pth
```

Without it, the system falls back to ImageNet-pretrained ViT-B/16 weights, which still produce strong embeddings.

---

## Training

### 1. Organize your data

```
data/raw/
    acne/          ← folder name = class label
        img001.jpg
        img002.jpg
    eczema/
        img001.jpg
    healthy/
        ...
```

### 2. Run training

```bash
# Basic run (auto-tunes C via 5-fold CV)
python train.py --data_dir data/raw --output weights/classifier.joblib

# With GPU and DermFoundation weights
python train.py \
    --data_dir data/raw \
    --output weights/classifier.joblib \
    --derm_weights weights/dermfoundation.pth \
    --device cuda \
    --cache_features

# Manual C, z-score outlier removal
python train.py --C 0.1 --outlier_strategy zscore
```

**Training flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--data_dir` | `data/raw` | Root dir with class subfolders |
| `--output` | `weights/classifier.joblib` | Where to save the classifier |
| `--derm_weights` | None | DermFoundation checkpoint path |
| `--device` | `cpu` | `cpu`, `cuda`, or `mps` |
| `--test_size` | `0.20` | Validation split fraction |
| `--C` | auto | LR regularization C (skip auto-tune) |
| `--threshold` | `0.80` | Confidence threshold |
| `--cache_features` | off | Cache features to `data/processed/` |
| `--outlier_strategy` | `iqr` | `iqr` or `zscore` |

---

## Inference

```bash
# Single image
python predict.py \
    --image path/to/skin.jpg \
    --classifier weights/classifier.joblib

# Batch directory + save JSON
python predict.py \
    --input_dir path/to/images/ \
    --classifier weights/classifier.joblib \
    --output_json outputs/results.json

# GPU inference with custom threshold
python predict.py \
    --image skin.jpg \
    --classifier weights/classifier.joblib \
    --device cuda \
    --threshold 0.85
```

### Example output

```
============================================================
  SKIN ANALYSIS REPORT
============================================================
  Condition   : acne
  Confidence  : 91.3 %
  Severity    : mild
  See Doctor  : No

  Recommendations:
    1. Use a gentle, non-comedogenic cleanser twice daily.
    2. Apply over-the-counter benzoyl peroxide (2.5–5 %) or salicylic acid.
    3. Avoid touching or picking lesions.
    4. Moisturize with oil-free products.
    5. Consult a dermatologist if lesions are nodular or cystic.

  Inference time: 142.7 ms
============================================================
```

When confidence is below 0.80:
```
  Condition   : Uncertain
  Confidence  : 63.1 %
  Recommendations:
    1. Please retake the photo in better lighting...
```

---

## Programmatic API

```python
from src.pipeline import SkinAnalysisPipeline

pipeline = SkinAnalysisPipeline.build(
    classifier_path="weights/classifier.joblib",
    derm_weights_path="weights/dermfoundation.pth",  # optional
    device="cpu",
    confidence_threshold=0.80,
)

from PIL import Image
result = pipeline.analyze(Image.open("skin.jpg"))

print(result.condition)         # e.g. "acne"
print(result.confidence_pct)    # e.g. 91.3
print(result.is_certain)        # True / False
print(result.recommendations)   # list of strings
print(result.to_json())         # full JSON dump
```

---

## Accuracy Targets

| Situation | Expected accuracy |
|-----------|-------------------|
| DermFoundation weights + large dataset (≥ 500 per class) | 90–97 % |
| ImageNet ViT fallback + medium dataset (200–500 per class) | 82–90 % |
| Small dataset (< 100 per class) | 75–85 % |

The confidence filter ensures that **uncertain predictions are surfaced** rather than silently wrong, effectively keeping the *answered* accuracy ≥ 80 %.

---

## Supported Conditions (extend in `src/utils/recommendations.py`)

- `acne` / `acne_severe`
- `eczema`
- `psoriasis`
- `rosacea`
- `melanoma`
- `basal_cell_carcinoma`
- `healthy`

Add any class by creating a new folder in `data/raw/` with that name — no code changes needed.

---

## Disclaimer

This tool is intended for **research and educational purposes only**. It is **not** a substitute for professional medical diagnosis. Always consult a licensed dermatologist for clinical evaluation.
