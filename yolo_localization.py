#!/usr/bin/env python3
"""
YOLOv5 Localization Module for Acne Detection
This module handles the localization of acne lesions using YOLOv5
"""

import os
import sys
import torch
import yaml
import json
from pathlib import Path
import subprocess
import shutil
from tqdm import tqdm

def setup_yolov5():
    """Setup YOLOv5 repository if not already present"""
    if not os.path.exists('yolov5'):
        print("Cloning YOLOv5 repository...")
        subprocess.run(['git', 'clone', 'https://github.com/ultralytics/yolov5.git'], check=True)
    
    # Install YOLOv5 requirements
    print("Installing YOLOv5 requirements...")
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'yolov5/requirements.txt'], check=True)
    
    # Download YOLOv5s pretrained weights if not present
    if not os.path.exists('yolov5s.pt'):
        print("Downloading YOLOv5s pretrained weights...")
        try:
            import urllib.request
            url = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt"
            urllib.request.urlretrieve(url, 'yolov5s.pt')
            print("YOLOv5s weights downloaded successfully!")
        except Exception as e:
            print(f"Warning: Could not download YOLOv5s weights: {e}")
            print("You may need to download them manually or use a different pretrained model.")

def create_yolo_dataset_config():
    """Create YOLO dataset configuration with absolute paths"""
    
    # Get absolute paths
    current_dir = os.getcwd()
    
    # Create YOLO-specific configuration with absolute paths
    yolo_config = {
        'path': current_dir,  # dataset root dir (absolute path)
        'train': os.path.join(current_dir, 'train/images'),  # train images (absolute path)
        'val': os.path.join(current_dir, 'valid/images'),  # val images (absolute path)
        'test': os.path.join(current_dir, 'test/images'),  # test images (absolute path)
        
        # Classes
        'nc': 6,  # number of classes
        'names': ['blackheads', 'dark spot', 'nodules', 'papules', 'pustules', 'whiteheads']
    }
    
    # Save YOLO config
    with open('yolo_data.yaml', 'w') as f:
        yaml.dump(yolo_config, f, default_flow_style=False)
    
    print(f"Created YOLO dataset config with absolute paths:")
    print(f"  Train: {yolo_config['train']}")
    print(f"  Val: {yolo_config['val']}")
    print(f"  Test: {yolo_config['test']}")
    
    return 'yolo_data.yaml'

def train_yolo_model(data_yaml_path, epochs=120, batch_size=32, img_size=640):
    """Train YOLOv5 model for acne localization"""
    
    print("Training YOLOv5 model for acne localization...")
    
    # Training command - run from current directory, not yolov5 subdirectory
    cmd = [
        sys.executable, 'yolov5/train.py',
        '--data', data_yaml_path,
        '--epochs', str(epochs),
        '--batch-size', str(batch_size),
        '--img-size', str(img_size),
        '--weights', 'yolov5s.pt',  # Start with pretrained YOLOv5s
        '--project', 'yolo_acne_detection',
        '--name', 'acne_localization',
        '--save-period', '10'
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print("YOLOv5 training completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error during YOLOv5 training: {e}")
        return False

def evaluate_yolo_model(weights_path, data_yaml_path, conf_threshold=0.25):
    """Evaluate YOLOv5 model performance"""
    
    print("Evaluating YOLOv5 model...")
    
    # Evaluation command
    cmd = [
        sys.executable, 'yolov5/val.py',
        '--data', data_yaml_path,
        '--weights', weights_path,
        '--conf-thres', str(conf_threshold),
        '--iou-thres', '0.5',
        '--project', 'yolo_acne_detection',
        '--name', 'evaluation'
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print("YOLOv5 evaluation completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error during YOLOv5 evaluation: {e}")
        return False

def predict_with_yolo(weights_path, image_path, conf_threshold=0.25, save_results=True):
    """Make predictions using trained YOLOv5 model"""
    
    print(f"Making predictions on {image_path}...")
    
    # Prediction command
    cmd = [
        sys.executable, 'yolov5/detect.py',
        '--weights', weights_path,
        '--source', image_path,
        '--conf-thres', str(conf_threshold),
        '--save-txt',
        '--save-conf'
    ]
    
    if save_results:
        cmd.extend(['--project', 'yolo_predictions', '--name', 'acne_detection'])
    
    try:
        subprocess.run(cmd, check=True)
        print("Prediction completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error during prediction: {e}")
        return False

def batch_predict_yolo(weights_path, image_dir, conf_threshold=0.25):
    """Make batch predictions on directory of images"""
    
    print(f"Making batch predictions on {image_dir}...")
    
    # Batch prediction command
    cmd = [
        sys.executable, 'yolov5/detect.py',
        '--weights', weights_path,
        '--source', image_dir,
        '--conf-thres', str(conf_threshold),
        '--save-txt',
        '--save-conf',
        '--project', 'yolo_predictions',
        '--name', 'batch_acne_detection'
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print("Batch prediction completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error during batch prediction: {e}")
        return False

def get_best_yolo_weights():
    """Get the path to the best trained YOLOv5 weights"""
    
    # Check for best weights in the training output
    best_weights_path = 'yolo_acne_detection/acne_localization/weights/best.pt'
    
    if os.path.exists(best_weights_path):
        return best_weights_path
    
    # Fallback to last weights
    last_weights_path = 'yolo_acne_detection/acne_localization/weights/last.pt'
    
    if os.path.exists(last_weights_path):
        return last_weights_path
    
    return None

def parse_yolo_predictions(prediction_dir):
    """Parse YOLOv5 prediction results"""
    
    results = []
    
    # Look for prediction files
    pred_dir = Path(prediction_dir)
    if not pred_dir.exists():
        return results
    
    # Parse text files with predictions
    for txt_file in pred_dir.glob('*.txt'):
        image_name = txt_file.stem + '.jpg'  # Assuming images are JPG
        
        detections = []
        with open(txt_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 6:  # class, x_center, y_center, width, height, confidence
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    confidence = float(parts[5])
                    
                    detection = {
                        'class_id': class_id,
                        'bbox': [x_center, y_center, width, height],
                        'confidence': confidence
                    }
                    detections.append(detection)
        
        results.append({
            'image_name': image_name,
            'detections': detections,
            'count': len(detections)
        })
    
    return results

def calculate_map_metrics(results, ground_truth_dir):
    """Calculate mAP metrics for YOLO predictions"""
    
    # This is a simplified mAP calculation
    # In practice, you would use the built-in YOLOv5 evaluation
    
    total_detections = sum(r['count'] for r in results)
    total_images = len(results)
    
    print(f"YOLO Localization Results:")
    print(f"Total images processed: {total_images}")
    print(f"Total detections: {total_detections}")
    print(f"Average detections per image: {total_detections / total_images:.2f}")
    
    return {
        'total_images': total_images,
        'total_detections': total_detections,
        'avg_detections_per_image': total_detections / total_images
    }

def integrate_with_classification(yolo_weights_path, classification_results, image_dir):
    """Integrate YOLO localization with classification results"""
    
    print("Integrating YOLO localization with classification results...")
    
    # Make YOLO predictions
    batch_predict_yolo(yolo_weights_path, image_dir)
    
    # Parse predictions
    pred_dir = 'yolo_predictions/batch_acne_detection'
    yolo_results = parse_yolo_predictions(pred_dir)
    
    # Combine with classification results
    integrated_results = []
    
    for yolo_result in yolo_results:
        image_name = yolo_result['image_name']
        
        # Find corresponding classification result
        classification_result = None
        for cls_result in classification_results:
            if cls_result.get('image_name') == image_name:
                classification_result = cls_result
                break
        
        integrated_result = {
            'image_name': image_name,
            'yolo_detections': yolo_result['detections'],
            'yolo_count': yolo_result['count'],
            'classification_severity': classification_result.get('severity') if classification_result else None,
            'classification_count': classification_result.get('count') if classification_result else None
        }
        
        integrated_results.append(integrated_result)
    
    return integrated_results

def main():
    """Main function for YOLO localization training and evaluation"""
    
    print("Starting YOLOv5 Localization Module")
    print("=" * 50)
    
    # Setup YOLOv5
    setup_yolov5()
    
    # Create dataset configuration
    data_yaml_path = create_yolo_dataset_config()
    print(f"Created YOLO dataset config: {data_yaml_path}")
    
    # Train YOLOv5 model
    print("\nTraining YOLOv5 model...")
    success = train_yolo_model(data_yaml_path, epochs=120, batch_size=32)
    
    if success:
        # Get best weights
        weights_path = get_best_yolo_weights()
        
        if weights_path:
            print(f"Using weights: {weights_path}")
            
            # Evaluate model
            print("\nEvaluating YOLOv5 model...")
            evaluate_yolo_model(weights_path, data_yaml_path)
            
            # Test predictions
            print("\nTesting predictions...")
            test_image = 'test/images'
            if os.path.exists(test_image):
                batch_predict_yolo(weights_path, test_image)
                
                # Parse and analyze results
                pred_dir = 'yolo_predictions/batch_acne_detection'
                results = parse_yolo_predictions(pred_dir)
                metrics = calculate_map_metrics(results, 'test/labels')
                
                # Save results
                with open('yolo_localization_results.json', 'w') as f:
                    json.dump({
                        'metrics': metrics,
                        'predictions': results
                    }, f, indent=2)
                
                print("YOLO localization results saved to yolo_localization_results.json")
        else:
            print("No trained weights found!")
    else:
        print("YOLOv5 training failed!")

if __name__ == "__main__":
    main() 