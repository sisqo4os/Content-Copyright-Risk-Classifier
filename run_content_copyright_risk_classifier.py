#!/usr/bin/env python3
# =========================================================
# Model  603: Content Copyright Risk Classifier
# Domain : Social Media & Content
# File   : content_copyright_risk_classifier.onnx
# Output : copyright_risk_score
# =========================================================
# Flags uploaded content with elevated copyright infringement risk from five signal types.
#
# Input features (shape [1, 5]):
#   [0] audio_match                    — Audio fingerprint match score 0–1
#   [1] visual_similarity              — Visual similarity to known content 0–1
#   [2] text_overlap                   — Text overlap with protected works 0–1
#   [3] source_unknown                 — Original source unknown 0 or 1
#   [4] prior_claims                   — Prior copyright claims on account 0–1
#
# Score < 0.5 → LOW COPYRIGHT RISK ✅
# Score ≥ 0.5 → COPYRIGHT RISK ⚠️
#
# Run : py run_content_copyright_risk_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "content_copyright_risk_classifier.onnx")

print(f"\nLoading content_copyright_risk_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "COPYRIGHT RISK ⚠️" if score >= 0.5 else "LOW COPYRIGHT RISK ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Content Copyright Risk Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Original content", "values": [0.0, 0.0, 0.0, 0.0, 0.0], "expected": "LOW RISK"},
    {"label": "Reposted music", "values": [0.9, 0.5, 0.1, 1.0, 0.3], "expected": "COPYRIGHT RISK"},
    {"label": "Borderline derivative", "values": [0.3, 0.5, 0.4, 0.5, 0.1], "expected": "COPYRIGHT RISK"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: audio_match, visual_similarity, text_overlap, source_unknown, prior_claims\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
