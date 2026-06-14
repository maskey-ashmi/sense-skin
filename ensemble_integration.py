#!/usr/bin/env python3
"""
Ensemble Integration Module
Combines Classification and Localization modules for comprehensive acne detection
"""

import os
import sys
import torch
import json
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import yaml
from tqdm import tqdm

# Import our modules
from ensemble_acne_detection import AcneSeverityClassifier, get_classification_transforms
from yolo_localization import predict_with_yolo, parse_yolo_predictions, get_best_yolo_weights

class EnsembleAcneDetector:
    """Ensemble acne detection system combining classification and localization"""
    
    def __init__(self, classification_weights_path, yolo_weights_path, data_yaml_path="data.yaml"):
        """
        Initialize the ensemble detector
        
        Args:
            classification_weights_path (str): Path to trained classification model
            yolo_weights_path (str): Path to trained YOLO model
            data_yaml_path (str): Path to data configuration
        """
        self.classification_weights_path = classification_weights_path
        self.yolo_weights_path = yolo_weights_path
        self.data_yaml_path = data_yaml_path
        
        # Load configuration
        self.load_config()
        
        # Initialize models
        self.classification_model = None
        self.yolo_weights_path = yolo_weights_path
        
        # Load models
        self.load_classification_model()
        
        # Setup transforms
        _, self.val_transform = get_classification_transforms()
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def load_config(self):
        """Load data configuration"""
        try:
            with open(self.data_yaml_path, 'r') as f:
                config = yaml.safe_load(f)
            self.class_names = config.get('names', [])
            print(f"Loaded {len(self.class_names)} classes: {self.class_names}")
        except Exception as e:
            print(f"Error loading config: {e}")
            self.class_names = ['blackheads', 'dark spot', 'nodules', 'papules', 'pustules', 'whiteheads']
    
    def load_classification_model(self):
        """Load the trained classification model"""
        try:
            print(f"Loading classification model from: {self.classification_weights_path}")
            
            # Create model instance
            self.classification_model = AcneSeverityClassifier(num_classes=3)
            
            # Load checkpoint
            checkpoint = torch.load(self.classification_weights_path, map_location=self.device)
            self.classification_model.load_state_dict(checkpoint['model_state_dict'])
            
            # Move to device and set to eval mode
            self.classification_model = self.classification_model.to(self.device)
            self.classification_model.eval()
            
            print("Classification model loaded successfully!")
            
        except Exception as e:
            print(f"Error loading classification model: {e}")
            self.classification_model = None
    
    def preprocess_image(self, image_path):
        """Preprocess image for classification model"""
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        transformed = self.val_transform(image=image)
        processed_image = transformed['image'].unsqueeze(0)  # Add batch dimension
        
        return processed_image, image
    
    def predict_severity_and_count(self, image_path):
        """Predict acne severity and count using classification model"""
        if self.classification_model is None:
            return None, None, None
        
        try:
            # Preprocess image
            processed_image, _ = self.preprocess_image(image_path)
            processed_image = processed_image.to(self.device)
            
            # Make prediction
            with torch.no_grad():
                severity_pred, count_pred, severity_probs = self.classification_model.predict(processed_image)
            
            # Convert to numpy
            severity_pred = severity_pred.cpu().numpy()[0]
            count_pred = count_pred.cpu().numpy()[0]
            severity_probs = severity_probs.cpu().numpy()[0]
            
            # Map severity to text
            severity_map = {0: 'Mild', 1: 'Moderate', 2: 'Severe'}
            severity_text = severity_map.get(severity_pred, 'Unknown')
            
            return severity_text, count_pred, severity_probs
            
        except Exception as e:
            print(f"Error in severity prediction: {e}")
            return None, None, None
    
    def predict_localization(self, image_path, conf_threshold=0.70):
        """Predict acne localization using YOLO model"""
        try:
            # Make YOLO prediction
            success = predict_with_yolo(
                self.yolo_weights_path, 
                image_path, 
                conf_threshold=conf_threshold,
                save_results=True
            )
            
            if success:
                # Parse predictions
                pred_dir = 'yolo_predictions/acne_detection'
                results = parse_yolo_predictions(pred_dir)
                
                if results:
                    return results[0]['detections']  # Return detections for the image
            
            return []
            
        except Exception as e:
            print(f"Error in localization prediction: {e}")
            return []
    
    def ensemble_predict(self, image_path, conf_threshold=0.70):
        """
        Make ensemble prediction combining classification and localization
        
        Args:
            image_path (str): Path to the image
            conf_threshold (float): Confidence threshold for YOLO detections
            
        Returns:
            dict: Combined prediction results
        """
        print(f"Making ensemble prediction on {image_path}")
        
        # Classification prediction
        severity, count, severity_probs = self.predict_severity_and_count(image_path)
        
        # Localization prediction
        detections = self.predict_localization(image_path, conf_threshold)
        
        # Combine results
        result = {
            'image_path': image_path,
            'classification': {
                'severity': severity,
                'predicted_count': count,
                'severity_probabilities': severity_probs.tolist() if severity_probs is not None else None
            },
            'localization': {
                'detections': detections,
                'detected_count': len(detections)
            },
            'ensemble': {
                'final_severity': severity,
                'final_count': len(detections) if detections else (count if count else 0),
                'confidence_score': np.mean([d['confidence'] for d in detections]) if detections else 0.0
            }
        }
        
        return result
    
    def visualize_results(self, image_path, result, save_path=None):
        """Visualize ensemble prediction results"""
        try:
            # Load original image
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Create figure
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
            
            # Original image
            ax1.imshow(image)
            ax1.set_title('Original Image')
            ax1.axis('off')
            
            # Results image with detections
            ax2.imshow(image)
            
            # Draw bounding boxes
            colors = ['red', 'blue', 'green', 'yellow', 'purple', 'orange']
            
            for detection in result['localization']['detections']:
                bbox = detection['bbox']  # [x_center, y_center, width, height] (normalized)
                class_id = detection['class_id']
                confidence = detection['confidence']
                
                # Convert to pixel coordinates (assuming 640x640 YOLO input)
                x_center = bbox[0] * image.shape[1]
                y_center = bbox[1] * image.shape[0]
                width = bbox[2] * image.shape[1]
                height = bbox[3] * image.shape[0]
                
                # Convert to [x1, y1, x2, y2] format
                x1 = x_center - width / 2
                y1 = y_center - height / 2
                x2 = x_center + width / 2
                y2 = y_center + height / 2
                
                # Get color and class name
                color = colors[class_id % len(colors)]
                class_name = self.class_names[class_id] if class_id < len(self.class_names) else f'Class {class_id}'
                
                # Draw rectangle
                rect = patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=2, edgecolor=color, facecolor='none'
                )
                ax2.add_patch(rect)
                
                # Add label
                label = f"{class_name}: {confidence:.2f}"
                ax2.text(
                    x1, y1 - 10, label,
                    color=color, fontsize=8, weight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8)
                )
            
            # Add ensemble information
            severity = result['classification']['severity']
            count = result['ensemble']['final_count']
            confidence = result['ensemble']['confidence_score']
            
            title = f"Ensemble Results\nSeverity: {severity} | Count: {count:.1f} | Confidence: {confidence:.3f}"
            ax2.set_title(title)
            ax2.axis('off')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, bbox_inches='tight', dpi=150)
                print(f"Visualization saved to: {save_path}")
            else:
                plt.show()
            
            plt.close()
            
        except Exception as e:
            print(f"Error in visualization: {e}")
    
    def batch_predict(self, image_dir, conf_threshold=0.70, save_visualizations=True):
        """Make batch predictions on directory of images"""
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(Path(image_dir).glob(f"*{ext}"))
            image_files.extend(Path(image_dir).glob(f"*{ext.upper()}"))
        
        if not image_files:
            print(f"No image files found in {image_dir}")
            return []
        
        print(f"Processing {len(image_files)} images...")
        
        results = []
        
        # Create output directory for visualizations
        if save_visualizations:
            output_dir = "ensemble_results"
            os.makedirs(output_dir, exist_ok=True)
        
        for image_file in tqdm(image_files, desc="Processing images"):
            try:
                # Make ensemble prediction
                result = self.ensemble_predict(str(image_file), conf_threshold)
                results.append(result)
                
                # Save visualization
                if save_visualizations:
                    viz_path = os.path.join(output_dir, f"{image_file.stem}_ensemble_result.png")
                    self.visualize_results(str(image_file), result, viz_path)
                
            except Exception as e:
                print(f"Error processing {image_file}: {e}")
        
        return results
    
    def analyze_ensemble_results(self, results):
        """Analyze ensemble prediction results"""
        
        if not results:
            return {}
        
        # Initialize statistics
        total_images = len(results)
        severity_counts = {'Mild': 0, 'Moderate': 0, 'Severe': 0}
        total_detections = 0
        confidence_scores = []
        
        for result in results:
            # Count severities
            severity = result['classification']['severity']
            if severity in severity_counts:
                severity_counts[severity] += 1
            
            # Count detections
            total_detections += result['ensemble']['final_count']
            
            # Collect confidence scores
            confidence = result['ensemble']['confidence_score']
            if confidence > 0:
                confidence_scores.append(confidence)
        
        # Calculate statistics
        avg_detections_per_image = total_detections / total_images if total_images > 0 else 0
        avg_confidence = np.mean(confidence_scores) if confidence_scores else 0
        
        analysis = {
            'total_images': total_images,
            'total_detections': total_detections,
            'avg_detections_per_image': avg_detections_per_image,
            'avg_confidence': avg_confidence,
            'severity_distribution': severity_counts,
            'confidence_scores': confidence_scores
        }
        
        return analysis
    
    def print_analysis(self, analysis):
        """Print analysis results"""
        
        print("\n" + "="*60)
        print("ENSEMBLE ACNE DETECTION RESULTS")
        print("="*60)
        
        print(f"Total images processed: {analysis['total_images']}")
        print(f"Total detections: {analysis['total_detections']}")
        print(f"Average detections per image: {analysis['avg_detections_per_image']:.2f}")
        print(f"Average confidence: {analysis['avg_confidence']:.3f}")
        
        print("\nSeverity Distribution:")
        for severity, count in analysis['severity_distribution'].items():
            percentage = (count / analysis['total_images']) * 100
            print(f"  {severity}: {count} ({percentage:.1f}%)")
        
        if analysis['confidence_scores']:
            print(f"\nConfidence Statistics:")
            print(f"  Min: {min(analysis['confidence_scores']):.3f}")
            print(f"  Max: {max(analysis['confidence_scores']):.3f}")
            print(f"  Median: {np.median(analysis['confidence_scores']):.3f}")
        
        print("="*60)

def main():
    """Main function for ensemble testing"""
    
    print("Ensemble Acne Detection System")
    print("=" * 50)
    
    # Check for trained models
    classification_weights = "best_classification_model.pth"
    yolo_weights = get_best_yolo_weights()
    
    if not os.path.exists(classification_weights):
        print(f"Classification model not found: {classification_weights}")
        print("Please train the classification module first using ensemble_acne_detection.py")
        return
    
    if not yolo_weights:
        print("YOLO model not found!")
        print("Please train the YOLO module first using yolo_localization.py")
        return
    
    print(f"Using classification model: {classification_weights}")
    print(f"Using YOLO model: {yolo_weights}")
    
    # Initialize ensemble detector
    ensemble_detector = EnsembleAcneDetector(
        classification_weights_path=classification_weights,
        yolo_weights_path=yolo_weights
    )
    
    # Test on single image
    test_image = "test/images"
    if os.path.exists(test_image):
        # Get first image for testing
        image_files = list(Path(test_image).glob("*.jpg")) + list(Path(test_image).glob("*.png"))
        if image_files:
            test_image_path = str(image_files[0])
            print(f"\nTesting ensemble on: {test_image_path}")
            
            # Make ensemble prediction
            result = ensemble_detector.ensemble_predict(test_image_path)
            
            # Print results
            print(f"Classification Results:")
            print(f"  Severity: {result['classification']['severity']}")
            print(f"  Predicted Count: {result['classification']['predicted_count']:.1f}")
            
            print(f"Localization Results:")
            print(f"  Detected Count: {result['localization']['detected_count']}")
            print(f"  Detections: {len(result['localization']['detections'])}")
            
            print(f"Ensemble Results:")
            print(f"  Final Severity: {result['ensemble']['final_severity']}")
            print(f"  Final Count: {result['ensemble']['final_count']}")
            print(f"  Confidence: {result['ensemble']['confidence_score']:.3f}")
            
            # Save visualization
            ensemble_detector.visualize_results(
                test_image_path, 
                result, 
                "ensemble_test_result.png"
            )
    
    # Batch processing
    print(f"\nRunning batch processing on test images...")
    results = ensemble_detector.batch_predict("test/images", save_visualizations=True)
    
    if results:
        # Analyze results
        analysis = ensemble_detector.analyze_ensemble_results(results)
        ensemble_detector.print_analysis(analysis)
        
        # Save results
        with open('ensemble_results.json', 'w') as f:
            json.dump({
                'results': results,
                'analysis': analysis
            }, f, indent=2)
        
        print("\nEnsemble results saved to ensemble_results.json")

if __name__ == "__main__":
    main() 