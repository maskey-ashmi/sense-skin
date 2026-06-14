"""
Routine Recommender using trained Random Forest models.
Loads pickled models and generates personalized skincare routines.
"""

import pickle
import os
import numpy as np


class RoutineRecommender:
    """
    Recommends personalized skincare routines based on:
    - Age
    - Skin Type
    - Acne Detection Confidence Scores
    """

    def __init__(self):
        """Initialize by loading trained models and mappings."""
        model_dir = os.path.dirname(__file__)
        
        # Load trained forests
        with open(os.path.join(model_dir, "morning_forests.pkl"), "rb") as f:
            self.m_forests = pickle.load(f)
        with open(os.path.join(model_dir, "night_forests.pkl"), "rb") as f:
            self.n_forests = pickle.load(f)
        with open(os.path.join(model_dir, "weekly_forests.pkl"), "rb") as f:
            self.w_forests = pickle.load(f)
        
        # Load metadata
        with open(os.path.join(model_dir, "morning_map.pkl"), "rb") as f:
            self.morning_map = pickle.load(f)
        with open(os.path.join(model_dir, "night_map.pkl"), "rb") as f:
            self.night_map = pickle.load(f)
        with open(os.path.join(model_dir, "weekly_map.pkl"), "rb") as f:
            self.weekly_map = pickle.load(f)
        
        with open(os.path.join(model_dir, "skin_map.pkl"), "rb") as f:
            self.skin_map = pickle.load(f)
        
        # Thresholds
        self.daily_threshold = 0.4
        self.weekly_threshold = 0.15

    def recommend(self, age, skin_type, class_scores=None, **kwargs):
        """
        Generate a personalized skincare routine.
        
        Args:
            age (int): User's age
            skin_type (str): User's skin type (e.g., 'oily', 'dry', 'sensitive')
            class_scores (dict): Optional dict of acne type confidence scores
                Expected keys: 'blackheads_conf', 'dark_spot_conf', 'nodules_conf',
                              'papules_conf', 'pustules_conf', 'whiteheads_conf'
            **kwargs: Additional arguments (ignored for compatibility)
        
        Returns:
            dict: Routine recommendations with keys 'morning', 'evening', 'weekly'
        """
        try:
            # Encode skin type
            skin_type_enc = self.skin_map.get(skin_type.lower(), 0)
            
            # Extract confidence scores (default to 0 if not provided)
            if class_scores is None:
                class_scores = {}
            
            # Map confidence scores to the 6 acne types used in training
            # Order: [age, skin_type_enc, blackheads, dark_spot, nodules, papules, pustules, whiteheads]
            acne_conf_values = [
                float(class_scores.get('blackheads_conf', 0.0)),
                float(class_scores.get('dark_spot_conf', 0.0)),
                float(class_scores.get('nodules_conf', 0.0)),
                float(class_scores.get('papules_conf', 0.0)),
                float(class_scores.get('pustules_conf', 0.0)),
                float(class_scores.get('whiteheads_conf', 0.0)),
            ]
            
            # Build feature vector [age, skin_type_enc, conf1, conf2, conf3, conf4, conf5, conf6]
            user_features = [float(age), float(skin_type_enc)] + acne_conf_values
            
            # Predict using forests
            pred_morning = [
                step for step, rf in zip(self.morning_map.keys(), self.m_forests)
                if rf.predict_p(user_features) >= self.daily_threshold
            ]
            
            pred_night = [
                step for step, rf in zip(self.night_map.keys(), self.n_forests)
                if rf.predict_p(user_features) >= self.daily_threshold
            ]
            
            pred_weekly = [
                step for step, rf in zip(self.weekly_map.keys(), self.w_forests)
                if rf.predict_p(user_features) >= self.weekly_threshold
            ]
            
            # Return routine
            routine = {
                "morning": pred_morning if pred_morning else ["Gentle cleanser", "Moisturizer", "Sunscreen SPF 30+"],
                "evening": pred_night if pred_night else ["Gentle cleanser", "Spot treatment", "Moisturizer"],
                "weekly": pred_weekly if pred_weekly else ["Face mask", "Gentle exfoliation"],
            }
            
            return routine
            
        except Exception as e:
            print(f"[RoutineRecommender] Error: {e}")
            import traceback
            traceback.print_exc()
            return None


# Legacy interface for old code
class RoutineRecommenderLegacy:
    """
    Legacy interface that works with the old class_index/probs format.
    """
    
    def __init__(self):
        self.recommender = RoutineRecommender()
    
    def recommend(self, age, skin_type, class_index=None, probs=None, **kwargs):
        """
        Legacy interface for backward compatibility.
        
        Args:
            age (int): User's age
            skin_type (str): User's skin type
            class_index (int): Not used (for compatibility)
            probs (list): Not used (for compatibility)
        
        Returns:
            dict: Routine recommendations
        """
        # Use default confidence scores based on severity
        class_scores = {
            'blackheads_conf': 0.5,
            'dark_spot_conf': 0.5,
            'nodules_conf': 0.3,
            'papules_conf': 0.5,
            'pustules_conf': 0.3,
            'whiteheads_conf': 0.5,
        }
        
        return self.recommender.recommend(age, skin_type, class_scores=class_scores)
