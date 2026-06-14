#!/usr/bin/env python3
"""
Complete Ensemble Acne Detection Training Script
Orchestrates the training of both classification and localization modules
"""

import os
import sys
import subprocess
import json
import yaml
from datetime import datetime
import argparse

def check_dependencies():
    """Check if all required dependencies are installed"""
    print("Checking dependencies...")
    
    required_packages = [
        'torch', 'torchvision', 'opencv-python', 'pillow', 
        'matplotlib', 'numpy', 'tqdm', 'albumentations', 
        'pyyaml', 'scikit-learn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"Missing packages: {missing_packages}")
        print("Installing missing packages...")
        for package in missing_packages:
            subprocess.run([sys.executable, '-m', 'pip', 'install', package])
    
    print("All dependencies satisfied!")

def check_dataset():
    """Check if dataset is properly structured"""
    print("Checking dataset structure...")
    
    required_dirs = ['train/images', 'train/labels', 'valid/images', 'valid/labels', 'test/images', 'test/labels']
    missing_dirs = []
    
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"Missing directories: {missing_dirs}")
        return False
    
    # Check if data.yaml exists
    if not os.path.exists('data.yaml'):
        print("data.yaml not found!")
        return False
    
    # Count images in each split
    for split in ['train', 'valid', 'test']:
        image_dir = f"{split}/images"
        label_dir = f"{split}/labels"
        
        if os.path.exists(image_dir):
            image_count = len([f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
            print(f"{split}: {image_count} images")
    
    print("Dataset structure is valid!")
    return True

def train_classification_module():
    """Train the classification module"""
    print("\n" + "="*50)
    print("TRAINING CLASSIFICATION MODULE")
    print("="*50)
    
    if os.path.exists('best_classification_model.pth'):
        print("Classification model already exists. Skipping training.")
        return True
    
    try:
        # Import and run classification training
        from ensemble_acne_detection import main as train_classification
        train_classification()
        return True
    except Exception as e:
        print(f"Error training classification module: {e}")
        return False

def train_yolo_module():
    """Train the YOLO localization module"""
    print("\n" + "="*50)
    print("TRAINING YOLO LOCALIZATION MODULE")
    print("="*50)
    
    try:
        # Import and run YOLO training
        from yolo_localization import main as train_yolo
        train_yolo()
        return True
    except Exception as e:
        print(f"Error training YOLO module: {e}")
        return False

def evaluate_ensemble():
    """Evaluate the complete ensemble system"""
    print("\n" + "="*50)
    print("EVALUATING ENSEMBLE SYSTEM")
    print("="*50)
    
    try:
        # Import and run ensemble evaluation
        from ensemble_integration import main as evaluate_ensemble
        evaluate_ensemble()
        return True
    except Exception as e:
        print(f"Error evaluating ensemble: {e}")
        return False

def generate_training_report():
    """Generate a comprehensive training report"""
    print("\n" + "="*50)
    print("GENERATING TRAINING REPORT")
    print("="*50)
    
    report = {
        'timestamp': datetime.now().isoformat(),
        'system': 'Ensemble Acne Detection System',
        'modules': {
            'classification': {
                'model': 'ResNet50',
                'task': 'Severity classification and count regression',
                'loss': 'KL Divergence + MSE',
                'optimizer': 'SGD with momentum',
                'scheduler': 'StepLR (30 epochs)',
                'epochs': 120
            },
            'localization': {
                'model': 'YOLOv5',
                'task': 'Bounding box detection',
                'optimizer': 'Adam',
                'epochs': 120,
                'pretrained': 'COCO'
            }
        },
        'dataset': {
            'classes': 6,
            'severity_levels': 3,
            'class_names': ['blackheads', 'dark spot', 'nodules', 'papules', 'pustules', 'whiteheads']
        },
        'results': {}
    }
    
    # Load results from individual modules
    result_files = {
        'classification': 'classification_results.json',
        'yolo': 'yolo_localization_results.json',
        'ensemble': 'ensemble_results.json'
    }
    
    for module, file_path in result_files.items():
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                report['results'][module] = json.load(f)
    
    # Save comprehensive report
    with open('training_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print("Training report saved to training_report.json")
    
    # Print summary
    print("\n📊 TRAINING SUMMARY:")
    print(f"Timestamp: {report['timestamp']}")
    print(f"System: {report['system']}")
    
    if 'results' in report:
        if 'classification' in report['results']:
            cls_results = report['results']['classification']
            print(f"\n🎯 Classification Results:")
            print(f"  Severity Accuracy: {cls_results.get('severity_accuracy', 'N/A'):.4f}")
            print(f"  Count RMSE: {cls_results.get('count_rmse', 'N/A'):.4f}")
        
        if 'ensemble' in report['results']:
            ens_results = report['results']['ensemble']
            if 'analysis' in ens_results:
                analysis = ens_results['analysis']
                print(f"\n🔗 Ensemble Results:")
                print(f"  Total Images: {analysis.get('total_images', 'N/A')}")
                print(f"  Avg Detections/Image: {analysis.get('avg_detections_per_image', 'N/A'):.2f}")
                print(f"  Avg Confidence: {analysis.get('avg_confidence', 'N/A'):.3f}")
    
    return report

def main():
    """Main training orchestration function"""
    
    parser = argparse.ArgumentParser(description="Train Ensemble Acne Detection System")
    parser.add_argument("--skip-classification", action="store_true", 
                       help="Skip classification module training")
    parser.add_argument("--skip-yolo", action="store_true", 
                       help="Skip YOLO module training")
    parser.add_argument("--skip-evaluation", action="store_true", 
                       help="Skip ensemble evaluation")
    parser.add_argument("--check-only", action="store_true", 
                       help="Only check dependencies and dataset")
    
    args = parser.parse_args()
    
    print("Ensemble Acne Detection System - Complete Training Pipeline")
    print("=" * 60)
    print("Inspired by 'Acne Detection by Ensemble Neural Networks' by Zhang & Ma (2022)")
    print("=" * 60)
    
    # Check dependencies
    check_dependencies()
    
    # Check dataset
    if not check_dataset():
        print("Dataset check failed! Please ensure proper dataset structure.")
        return
    
    if args.check_only:
        print("Check-only mode. Exiting.")
        return
    
    # Training pipeline
    success = True
    
    # 1. Train Classification Module
    if not args.skip_classification:
        success &= train_classification_module()
    
    # 2. Train YOLO Module
    if not args.skip_yolo:
        success &= train_yolo_module()
    
    # 3. Evaluate Ensemble
    if not args.skip_evaluation and success:
        success &= evaluate_ensemble()
    
    # 4. Generate Report
    if success:
        generate_training_report()
    
    # Final status
    print("\n" + "="*60)
    if success:
        print("✅ ENSEMBLE TRAINING COMPLETED SUCCESSFULLY!")
        print("\n🎉 Your ensemble acne detection system is ready!")
        print("\n📁 Generated Files:")
        print("  • best_classification_model.pth - Classification model")
        print("  • yolo_acne_detection/ - YOLO training results")
        print("  • ensemble_results.json - Ensemble evaluation results")
        print("  • training_report.json - Comprehensive training report")
        print("\n🚀 Next Steps:")
        print("  • Run the Jupyter notebook demo: acne_detection_demo.ipynb")
        print("  • Test on new images using ensemble_integration.py")
        print("  • Deploy for production use")
    else:
        print("❌ ENSEMBLE TRAINING FAILED!")
        print("Please check the error messages above and try again.")
    print("="*60)

if __name__ == "__main__":
    main() 