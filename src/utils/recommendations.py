"""
Recommendation Engine

Maps predicted skin condition labels to structured clinical guidance.
Extend CONDITION_ADVICE with your own labels and recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ConditionAdvice:
    description: str
    severity: str                          # "mild" | "moderate" | "severe"
    recommendations: List[str]
    see_doctor: bool = False
    urgency: Optional[str] = None          # e.g. "within 1 week"


# ---------------------------------------------------------------------------
# Condition knowledge base
# ---------------------------------------------------------------------------

CONDITION_ADVICE: Dict[str, ConditionAdvice] = {
    "acne": ConditionAdvice(
        description="Acne vulgaris — inflammatory skin condition involving hair follicles.",
        severity="mild",
        recommendations=[
            "Use a gentle, non-comedogenic cleanser twice daily.",
            "Apply over-the-counter benzoyl peroxide (2.5–5 %) or salicylic acid.",
            "Avoid touching or picking lesions.",
            "Moisturize with oil-free products.",
            "Consult a dermatologist if lesions are nodular or cystic.",
        ],
        see_doctor=False,
    ),
    "acne_severe": ConditionAdvice(
        description="Severe / cystic acne — deep, painful nodules at risk of scarring.",
        severity="severe",
        recommendations=[
            "Seek dermatologist evaluation promptly.",
            "Do not squeeze or lance cysts.",
            "Prescription treatments (retinoids, antibiotics, isotretinoin) may be required.",
        ],
        see_doctor=True,
        urgency="within 1–2 weeks",
    ),
    "eczema": ConditionAdvice(
        description="Atopic dermatitis (eczema) — chronic inflammatory skin condition.",
        severity="moderate",
        recommendations=[
            "Moisturize frequently with thick creams or ointments.",
            "Avoid known triggers (allergens, harsh soaps, stress).",
            "Use mild, fragrance-free detergent.",
            "Short, lukewarm showers preferred.",
            "Topical corticosteroids may be prescribed by a doctor.",
        ],
        see_doctor=False,
    ),
    "psoriasis": ConditionAdvice(
        description="Psoriasis — autoimmune condition causing rapid skin cell buildup.",
        severity="moderate",
        recommendations=[
            "Keep skin moisturized to reduce scaling.",
            "Avoid triggers: stress, smoking, certain medications.",
            "Topical treatments and phototherapy are available.",
            "Consult a dermatologist for a personalized treatment plan.",
        ],
        see_doctor=True,
        urgency="within 2–4 weeks",
    ),
    "rosacea": ConditionAdvice(
        description="Rosacea — chronic skin condition causing redness and visible blood vessels.",
        severity="mild",
        recommendations=[
            "Use SPF 30+ sunscreen daily.",
            "Avoid triggers: heat, spicy foods, alcohol.",
            "Use gentle, fragrance-free skincare products.",
            "Metronidazole or azelaic acid creams may help (prescription).",
        ],
        see_doctor=False,
    ),
    "melanoma": ConditionAdvice(
        description="Suspected melanoma — potentially malignant skin lesion.",
        severity="severe",
        recommendations=[
            "Seek immediate dermatological or oncological evaluation.",
            "Do NOT use home remedies or delay medical care.",
            "A biopsy is required for definitive diagnosis.",
        ],
        see_doctor=True,
        urgency="URGENT — within 48–72 hours",
    ),
    "basal_cell_carcinoma": ConditionAdvice(
        description="Basal cell carcinoma — most common form of skin cancer.",
        severity="severe",
        recommendations=[
            "Consult a dermatologist or oncologist as soon as possible.",
            "Surgical excision is the primary treatment.",
            "Avoid prolonged sun exposure; use SPF 50+ sunscreen.",
        ],
        see_doctor=True,
        urgency="within 1 week",
    ),
    "healthy": ConditionAdvice(
        description="No significant skin abnormality detected.",
        severity="mild",
        recommendations=[
            "Continue regular skincare routine.",
            "Apply broad-spectrum SPF 30+ sunscreen daily.",
            "Stay hydrated and maintain a balanced diet.",
            "Schedule annual skin checks with a dermatologist.",
        ],
        see_doctor=False,
    ),
    "Uncertain": ConditionAdvice(
        description="Model confidence is below the reliability threshold.",
        severity="mild",
        recommendations=[
            "Please retake the photo in better lighting with the skin area in clear focus.",
            "Ensure the image is sharp and the skin is clean and unobstructed.",
            "If concern persists, consult a dermatologist directly.",
        ],
        see_doctor=False,
    ),
}

_DEFAULT_ADVICE = ConditionAdvice(
    description="Skin condition detected — analysis inconclusive.",
    severity="mild",
    recommendations=[
        "Consult a dermatologist for a professional evaluation.",
    ],
    see_doctor=True,
)


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

def build_recommendation(label: str, confidence: float) -> Dict:
    """
    Build a structured recommendation dict for a prediction result.

    Parameters
    ----------
    label      : predicted class label (or "Uncertain")
    confidence : model confidence (0.0–1.0)

    Returns
    -------
    dict with keys:
        condition, description, severity, confidence_pct, recommendations,
        see_doctor, urgency
    """
    advice = CONDITION_ADVICE.get(label, _DEFAULT_ADVICE)
    return {
        "condition":       label,
        "description":     advice.description,
        "severity":        advice.severity,
        "confidence_pct":  round(confidence * 100, 1),
        "recommendations": advice.recommendations,
        "see_doctor":      advice.see_doctor,
        "urgency":         advice.urgency,
    }
