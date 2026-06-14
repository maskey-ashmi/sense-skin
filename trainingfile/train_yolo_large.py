#!/usr/bin/env python3
"""
YOLOv5 Training Script - LARGE MODEL (yolov5l.pt)
Designed to achieve the highest possible accuracy by using the large architecture.
"""

import os
import sys
import torch
import yaml
import shutil
from pathlib import Path

def main():
    print("=" * 60)
    print("YOLOv5 HIGH ACCURACY TRAINING (yolov5l - LARGE MODEL)")
    print("=" * 60)
    
    project_root = Path(__file__).parent
    yolo_path = project_root / "yolov5"
    
    # Force GPU usage with device '0' as requested
    device = '0'
    print(f"\n[1] Hardware Acceleration")
    print(f"    Targeting Device: CUDA:{device}")
    
    if not torch.cuda.is_available():
        print(f"    [WARNING] CUDA is not available. This will fall back to CPU and be EXTREMELY slow for a large model!")
    else:
        print(f"    Found GPU: {torch.cuda.get_device_name(0)}")

    # 1. Dataset Configuration
    print("\n[2] Setting up dataset configuration...")
    # Map to the true dataset folder
    dataset_yaml = {
        'path': str(project_root.absolute() / 'dataset'),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 6,
        'names': ['blackheads', 'dark spot', 'nodules', 'papules', 'pustules', 'whiteheads']
    }
    yaml_path = project_root / "data_train_large.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_yaml, f, default_flow_style=False)
    print(f"    [OK] Created {yaml_path}")
    
    # 2. Hyperparameters
    print("\n[3] Creating high-accuracy hyperparameters for Large Model...")
    hyp_yaml = {
        'lr0': 0.001,
        'lrf': 0.001,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 5.0,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'box': 0.05,
        'cls': 1.0,
        'cls_pw': 1.5,
        'obj': 1.0,
        'obj_pw': 1.0,
        'iou_t': 0.20,
        'anchor_t': 4.0,
        'fl_gamma': 2.0, # Focal loss to help with rare classes
        'hsv_h': 0.015,
        'hsv_s': 0.8,
        'hsv_v': 0.6,
        'degrees': 10.0,
        'translate': 0.2,
        'scale': 0.8,
        'shear': 5.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.3,
        'copy_paste': 0.3
    }
    hyp_path = project_root / "hyp_large.yaml"
    with open(hyp_path, 'w') as f:
        yaml.dump(hyp_yaml, f, default_flow_style=False)
    print(f"    [OK] Created {hyp_path}")
    
    # 3. Model Weights
    initial_weights = "yolov5l.pt" # This will download the large model automatically
    print(f"\n[4] Base model: {initial_weights}")

    # 4. Training
    print("\n[5] Training Parameters:")
    print(f"    Model: yolov5l.pt (Large)")
    print(f"    Epochs: 200")
    print(f"    Batch size: 8 (reduced to fit large model in GPU memory)")
    print(f"    Image size: 640")
    print(f"    Device: {device}")
    
    print("\n[6] Starting Training Process...")
    print("-" * 60)
    
    try:
        sys.path.insert(0, str(yolo_path))
        from train import run
        
        run(
            data=str(yaml_path),
            epochs=200,
            batch_size=8, # 8 is safe for YOLOv5l on most standard GPUs
            imgsz=640,
            weights=initial_weights,
            device=device,
            patience=50,
            project=str(project_root / "runs" / "train"),
            name='exp_large',
            exist_ok=True,
            resume=False,
            verbose=True,
            amp=True, # Automatic mixed precision (saves GPU memory)
            workers=4,
            cache=False, # Don't cache images for large model to save RAM
            hyp=str(hyp_path)
        )
        
        print("\n[7] Training complete!")
        
        # Save new models
        exp_dir = project_root / "runs" / "train" / "exp_large"
        if exp_dir.exists():
            best_w = exp_dir / "weights" / "best.pt"
            models_dir = project_root / "models"
            
            if best_w.exists():
                shutil.copy(best_w, models_dir / "best_large.pt")
                print(f"[OK] BEST LARGE MODEL SAVED TO: {models_dir / 'best_large.pt'}")
        
        print("\n" + "=" * 60)
        print("LARGE MODEL TRAINING COMPLETED!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
