#!/usr/bin/env python3
"""
YOLOv5 Training Script
Trains YOLOv5 on the acne lesion dataset to detect 6 classes:
blackheads, dark spot, nodules, papules, pustules, whiteheads

Usage:
    python train_yolo.py
"""

import os
import sys
import torch
import yaml
import shutil
from pathlib import Path

# YOLOv5 path
yolo_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'yolov5'))
if yolo_path not in sys.path:
    sys.path.insert(0, yolo_path)

YOLO_CLASSES = ['blackheads', 'dark spot', 'nodules', 'papules', 'pustules', 'whiteheads']


def create_data_yaml():
    """Create data.yaml for training."""
    data_yaml = {
        'path': os.path.abspath('.'),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 6,
        'names': YOLO_CLASSES
    }
    
    yaml_path = 'data_train.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print(f"[OK] Created {yaml_path}")
    return yaml_path


def count_images():
    """Count images in train/val/test."""
    for split in ['train', 'valid', 'test']:
        img_dir = Path(split) / 'images'
        if img_dir.exists():
            count = len(list(img_dir.glob('*.jpg'))) + len(list(img_dir.glob('*.jpeg'))) + len(list(img_dir.glob('*.png')))
            print(f"  {split}: {count} images")
        else:
            print(f"  {split}: 0 images (directory not found)")


def main():
    print("=" * 60)
    print("YOLOv5 TRAINING FOR ACNE LESION DETECTION")
    print("=" * 60)
    
    # Check dataset
    print("\n[1] Checking dataset...")
    count_images()
    
    # Create data.yaml
    print("\n[2] Creating data configuration...")
    data_yaml = create_data_yaml()
    
    # Check for GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n[3] Device: {device.upper()}")
    
    # Import YOLOv5 training module
    print("\n[4] Importing YOLOv5 training module...")
    try:
        from train import run
        print("[OK] YOLOv5 train module loaded")
    except ImportError as e:
        print(f"[ERROR] Failed to import YOLOv5 train: {e}")
        print("Make sure yolov5/ directory exists with train.py")
        return
    
    # Training parameters
    print("\n[5] Starting training...")
    print("-" * 60)
    
    # Model configuration (YOLOv5s - small for speed)
    weights = 'yolov5s.pt'  # Start from pretrained weights
    epochs = 100
    batch_size = 16
    img_size = 640
    patience = 20  # Early stopping patience
    save_dir = 'runs/train'
    
    try:
        run(
            data=data_yaml,
            epochs=epochs,
            batch_size=batch_size,
            imgsz=img_size,
            weights=weights,
            device=device,
            patience=patience,
            project=save_dir,
            name='exp',
            exist_ok=True,
            verbose=True,
            amp=True,  # Mixed precision
            workers=4,
            cache=True,  # Cache images for faster training
        )
    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted by user")
        return
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Find best weights
    print("\n[6] Copying best model...")
    exp_dir = Path(save_dir) / 'exp'
    if exp_dir.exists():
        best_weights = exp_dir / 'weights' / 'best.pt'
        if best_weights.exists():
            shutil.copy(best_weights, 'models/best.pt')
            print(f"[OK] Best model saved to models/best.pt")
        
        last_weights = exp_dir / 'weights' / 'last.pt'
        if last_weights.exists():
            shutil.copy(last_weights, 'models/last.pt')
            print(f"[OK] Last model saved to models/last.pt")
    else:
        print("[WARN] Could not find trained weights directory")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print("\nTo evaluate the trained model:")
    print("  python evaluate_yolo.py")


if __name__ == "__main__":
    main()
