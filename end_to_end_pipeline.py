#!/usr/bin/env python3
"""
End-to-End Skin Analysis and Skincare Recommendation Pipeline
Combines:
1. YOLOv8 face-cropping lesion detection + Cascade false-positive filtering
2. Trained Random Forest recommender model (recommender_model.pkl)
"""

import os
import sys
import pickle
import numpy as np
from pathlib import Path

# Add project root to python path if not present
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ensemble_web_integration import predict_acne_from_image

PROJECT_ROOT = Path(__file__).parent
MODEL_PATH = PROJECT_ROOT / "recommender_model.pkl"
DEFAULT_IMAGE = PROJECT_ROOT / "data-2" / "test" / "images" / "acne-102_jpeg.rf.d15b34dc9a1e69aa996118a4c1a173ef.jpg"

def load_recommender(model_path):
    if not os.path.exists(model_path):
        print(f"[ERROR] Recommender model not found at {model_path}")
        print("Please run 'python generate_synthetic_data.py' first to train the Random Forest.")
        return None
    with open(model_path, "rb") as f:
        return pickle.load(f)

def run_end_to_end(image_path, skin_type, age_group, budget, recommender_bundle=None):
    print("=" * 60)
    print("  RUNNING END-TO-END ACNE DETECTION & ROUTINE RECOMMENDATION")
    print("=" * 60)
    print(f"  Input Image: {Path(image_path).name}")
    print(f"  User Profile: Skin={skin_type} | Age={age_group} | Budget={budget}")
    print("-" * 60)

    # 1. Load recommender bundle if not provided
    if recommender_bundle is None:
        recommender_bundle = load_recommender(MODEL_PATH)
        if recommender_bundle is None:
            return None

    # 2. Run YOLOv8 + Facial Cascade Filtering Pipeline
    print("[STEP 1] Running YOLOv8 Detection & OpenCV Cascade Filtering...")
    if not os.path.exists(image_path):
        print(f"[ERROR] Image path does not exist: {image_path}")
        return None

    yolo_result = predict_acne_from_image(str(image_path))

    # Check for face detection error or general error
    if "error" in yolo_result:
        print(f"[ERROR] YOLO Pipeline failed: {yolo_result['error']}")
        return yolo_result

    lesion_count = yolo_result.get("count", 0)
    severity = yolo_result.get("severity", "clear")
    confidence = yolo_result.get("confidence", 0.0)
    face_detected = yolo_result.get("face_detected", False)

    print(f"[YOLO SUCCESS] Face Detected: {face_detected}")
    print(f"               Lesion Count : {lesion_count}")
    print(f"               Derived Severity: {severity.upper()}")
    print(f"               Confidence   : {confidence * 100:.2f}%")
    print("-" * 60)

    # 3. Predict Routine using Random Forest Recommender
    print("[STEP 2] Running Random Forest Skincare Recommender...")
    
    # Map categorical inputs using trained label encoders
    row = {}
    try:
        for col, val in zip(
            ["severity", "skin_type", "age_group", "budget"],
            [severity,   skin_type,   age_group,   budget]
        ):
            encoder = recommender_bundle["cat_encoders"][col]
            # Handle unseen categorical variables safely
            if val not in encoder.classes_:
                print(f"[WARNING] Unseen value '{val}' for column '{col}'. Defaulting to first class.")
                row[col] = 0
            else:
                row[col] = encoder.transform([val])[0]
        row["lesion_count"] = lesion_count

        # Build feature vector
        X = np.array([[row[c] for c in recommender_bundle["feature_cols"]]])
        pred = recommender_bundle["model"].predict(X)[0]
        routine_label = recommender_bundle["label_enc"].inverse_transform([pred])[0]
    except Exception as e:
        print(f"[ERROR] Random Forest prediction failed: {e}")
        return None

    # Get specific products from the generator's product map
    # Using a helper map for quick retrieval or matching
    from generate_synthetic_data import PRODUCTS
    products = PRODUCTS.get((severity, skin_type), {
        "cleanser": "Gentle Cleanser",
        "moisturizer": "Gentle Moisturizer",
        "treatment": "None",
        "spf": "Broad Spectrum SPF"
    })

    # 4. Print final output
    print("\n" + "=" * 60)
    print("  FINAL INTEGRATED ANALYSIS RESULTS")
    print("=" * 60)
    print(f"  Detected Lesions : {lesion_count}")
    print(f"  Severity Level   : {severity.upper()} (Model Confidence: {confidence * 100:.1f}%)")
    print(f"  Target Skin Type : {skin_type.upper()}")
    print(f"  Budget & Age     : {budget.upper()} | {age_group.upper()}")
    print("-" * 60)
    print(f"  Recommended Routine Label: {routine_label}")
    print(f"  Daily Products:")
    print(f"    - Cleanser   : {products.get('cleanser', '-')}")
    print(f"    - Moisturizer : {products.get('moisturizer', '-')}")
    print(f"    - Treatment  : {products.get('treatment', '-')}")
    print(f"    - SPF        : {products.get('spf', '-')}")
    print("=" * 60 + "\n")

    return {
        "yolo_result": yolo_result,
        "recommendation": {
            "routine_label": routine_label,
            **products
        }
    }

if __name__ == "__main__":
    # Test profile
    test_img = DEFAULT_IMAGE
    skin = "oily"
    age = "teen"
    budget = "mid"

    # Allow custom inputs via arguments
    if len(sys.argv) > 1:
        test_img = Path(sys.argv[1])
    if len(sys.argv) > 2:
        skin = sys.argv[2]
    if len(sys.argv) > 3:
        age = sys.argv[3]
    if len(sys.argv) > 4:
        budget = sys.argv[4]

    run_end_to_end(test_img, skin, age, budget)
