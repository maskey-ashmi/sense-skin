import os
import cv2
import joblib
import traceback
import numpy as np
from datetime import datetime

from flask import Blueprint, current_app, jsonify, request
from flask_login import login_required, current_user

from database.db import db
from database.user_models import User, Prediction, Routine

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ensemble_web_integration import predict_acne_from_image

# Enhanced routine functions
def get_enhanced_basic_routine(age, skin_type, severity, class_scores):
    """Enhanced basic routine with age and skin type customization"""
    # Age-based customization
    if age < 20:
        morning_base = ["Gentle cleanser", "Light moisturizer", "SPF 30+"]
    elif age < 30:
        morning_base = ["Gentle cleanser", "Balanced moisturizer", "SPF 30+"]
    else:
        morning_base = ["Anti-aging cleanser", "Rich moisturizer", "SPF 50+"]
    
    # Skin type customization
    if skin_type.lower() == "oily":
        morning_base.append("Oil-control primer")
    elif skin_type.lower() == "dry":
        morning_base.append("Hydrating serum")
    elif skin_type.lower() == "combination":
        morning_base.append("Balancing toner")
    elif skin_type.lower() == "sensitive":
        morning_base = ["Ultra-gentle cleanser", "Soothing moisturizer", "Mineral SPF 30+"]
    
    return {
        "morning": morning_base,
        "evening": get_evening_basic(age, skin_type),
        "weekly": get_weekly_basic(severity)
    }

def get_enhanced_active_routine(age, skin_type, severity, class_scores):
    """Enhanced active treatment routine"""
    # Severity-based intensity
    if severity == "severe":
        active_ingredients = ["Benzoyl peroxide", "Retinol", "Salicylic acid"]
        base_products = ["Medicated cleanser", "Oil-free gel moisturizer"]
    elif severity == "moderate":
        active_ingredients = ["Niacinamide", "BHA", "Tea tree oil"]
        base_products = ["Gentle cleanser", "Lightweight moisturizer"]
    else:
        active_ingredients = ["Gentle BHA", "Light spot treatment"]
        base_products = ["Gentle cleanser", "Lightweight moisturizer"]
    
    # Skin type adaptation
    if skin_type.lower() == "oily":
        base_products = ["Oil-free cleanser", "Gel moisturizer"]
    elif skin_type.lower() == "dry":
        base_products = ["Cream cleanser", "Rich moisturizer"]
    elif skin_type.lower() == "sensitive":
        active_ingredients = ["Azelaic acid", "Green tea extract"]
    
    return {
        "morning": base_products + ["SPF 30+"],
        "evening": base_products + active_ingredients[:2],
        "weekly": ["Clay mask", "Chemical exfoliant"]
    }

def get_evening_basic(age, skin_type):
    """Evening routine for basic skincare"""
    if skin_type.lower() == "oily":
        return ["Oil-control cleanser", "Lightweight moisturizer"]
    elif skin_type.lower() == "dry":
        return ["Cream cleanser", "Nourishing cream"]
    else:
        return ["Gentle cleanser", "Moisturizer"]

def get_weekly_basic(severity):
    """Weekly treatment based on severity"""
    if severity == "severe":
        return ["Calming mask", "Gentle exfoliation"]
    elif severity == "moderate":
        return ["Hydrating mask", "Light exfoliation"]
    else:
        return ["Face mask", "Exfoliation"]

def get_enhanced_routine(user, rf_prediction, result, class_scores, age, skin_type):
    """Hybrid Random Forest + enhanced hardcoded rules"""
    severity = result.get("severity", "mild")
    
    if rf_prediction == 1:  # Active Treatment
        return get_enhanced_active_routine(age, skin_type, severity, class_scores)
    else:  # Basic Routine
        return get_enhanced_basic_routine(age, skin_type, severity, class_scores)

prediction_bp = Blueprint("prediction_bp", __name__)

YOLO_CLASSES   = ['Acne']
YOLO_MODEL     = "yolov8"
YOLO_WEIGHTS   = "models/best_acne_yolov8s_single_class.pt"
CONF_THRESHOLD = 0.05

# Load Random Forest model for basic vs active treatment prediction
try:
    rf_data = joblib.load("models/basic_vs_active_rf.pkl")
    RF_MODEL = rf_data["model"]
    RF_SKIN_MAP = rf_data["skin_map"]
    RF_FEATURE_COLS = rf_data["feature_cols"]
    print("Random Forest model loaded successfully!")
except Exception as e:
    RF_MODEL = None
    print(f"Random Forest model not loaded: {e}")


def _display(yolo_type: str) -> str:
    return "Acne"


def _safe_float(v, default=0.0):
    try:    return float(v)
    except: return default


# ── face verification (quick pre-check before running YOLO) ──────────────────
_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def verify_human_face(image_path: str) -> bool:
    img = cv2.imread(image_path)
    if img is None:
        return False
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(gray, 1.1, 3, minSize=(50, 50))
    return len(faces) > 0


# ── routine recommender (simplified using Random Forest) ────────────────────


# ── main endpoint ─────────────────────────────────────────────────────────────
@prediction_bp.route("/api/predict", methods=["POST"])
@login_required
def predict_api():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image provided"}), 400

        age       = current_user.age
        skin_type = current_user.skin_type
        if not age or not skin_type:
            return jsonify({"error": "Your profile is missing age or skin type."}), 400

        # save file
        upload_folder = current_app.config["UPLOAD_FOLDER"]
        os.makedirs(upload_folder, exist_ok=True)
        image_file = request.files["image"]
        ext        = (os.path.splitext(image_file.filename or "")[1].lower()) or ".jpg"
        filename   = f"user_{current_user.id}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}{ext}"
        save_path  = os.path.join(upload_folder, filename)
        
        try:
            from PIL import Image, ImageOps
            img = Image.open(image_file)
            img = ImageOps.exif_transpose(img)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img.save(save_path)
        except Exception as e:
            current_app.logger.warning(f"PIL EXIF correction failed: {e}")
            image_file.seek(0)
            image_file.save(save_path)

        # quick face check
        if not verify_human_face(save_path):
            os.remove(save_path)
            return jsonify({"error": "No face detected. Please look directly at the camera."}), 400

        # ensemble prediction
        try:
            result = predict_acne_from_image(save_path)
        except Exception as exc:
            if os.path.exists(save_path):
                os.remove(save_path)
            return jsonify({"error": str(exc)}), 500

        if "error" in result:
            if os.path.exists(save_path):
                os.remove(save_path)
            return jsonify({"error": result["error"]}), 500

        # extract results
        severity = result.get("severity", "mild")

        # confidence from ensemble_web_integration is 0-1 – do NOT ×100
        overall_conf = round(min(max(_safe_float(result.get("confidence", 0.0)), 0.0), 1.0), 4)

        # filter low-confidence detections
        filtered = [
            {
                "type":       d.get("type", "unknown"),
                "confidence": _safe_float(d.get("confidence", 0.0)),
                "bbox":       d.get("bbox"),
            }
            for d in (result.get("detections") or [])
            if isinstance(d, dict) and _safe_float(d.get("confidence", 0.0)) >= CONF_THRESHOLD
        ]
        count = len(filtered)

        # class scores – avg confidence per YOLO class (0-100 %)
        class_sum   = {c: 0.0 for c in YOLO_CLASSES}
        class_count = {c: 0   for c in YOLO_CLASSES}
        for d in filtered:
            t = d["type"]
            if t in class_sum:
                class_sum[t]   += d["confidence"]
                class_count[t] += 1

        class_scores = {
            _display(yc): round((class_sum[yc] / class_count[yc] * 100) if class_count[yc] > 0 else 0.0, 2)
            for yc in YOLO_CLASSES
        }

        # primary insight
        if not filtered:
            primary_insight = "Clear Skin"
            primary_conf    = 1.0  # 100% confident it's clear!
            # For class scores, keep them at 0 (no lesions detected)
        else:
            primary_insight = max(class_scores, key=class_scores.get)
            primary_conf    = round(class_scores[primary_insight] / 100.0, 4)

        # Generate both Basic and Advanced Routine
        basic_routine = get_enhanced_basic_routine(age, skin_type, severity, class_scores)
        advanced_routine = get_enhanced_active_routine(age, skin_type, severity, class_scores)
        
        # Determine which one is recommended (based on severity)
        rf_prediction_label = "Active Treatment" if severity in ["moderate", "severe"] else "Basic Routine"
        rf_prediction = 1 if severity in ["moderate", "severe"] else 0

        # Use the recommended one as the main routine
        routine_data = advanced_routine if rf_prediction == 1 else basic_routine

        # persist
        rel_path = os.path.join("static", "uploads", filename)
        db.session.add(Prediction(
            user_id    = current_user.id,
            image_path = rel_path,
            acne_type  = primary_insight,
            confidence = overall_conf,
            severity   = count,
        ))
        routine_text = "\n\n".join(
            f"{k.capitalize()}:\n" + "\n".join(v)
            for k, v in (routine_data or {}).items() if v
        )
        db.session.add(Routine(
            user_id   = current_user.id,
            acne_type = primary_insight,
            age       = age,
            skin_type = skin_type,
            steps     = routine_text,
        ))
        db.session.commit()

        return jsonify({
            "primary_insight":    primary_insight,
            "primary_confidence": primary_conf,
            "class_scores":       class_scores,
            "detections":         filtered,
            "count":              count,
            "severity":           severity,
            "routine":            routine_data,
            "basic_routine":      basic_routine,
            "advanced_routine":   advanced_routine,
            "image_path":         rel_path,
            "model": {"name": YOLO_MODEL, "weights": YOLO_WEIGHTS, "classes": YOLO_CLASSES},
            "random_forest_prediction": rf_prediction_label,
            "random_forest_prediction_raw": rf_prediction,
            # legacy aliases
            "acne_type":  primary_insight,
            "label":      severity,
            "confidence": overall_conf,
            "clear_skin_threshold": CONF_THRESHOLD,
        })

    except Exception:
        current_app.logger.exception("Unhandled error in /api/predict")
        return jsonify({"error": "Server error.", "detail": traceback.format_exc()}), 500
