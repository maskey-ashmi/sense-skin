
#!/usr/bin/env python3
"""
YOLOv5 Training Script - Focus on Rare Classes (Nodules & Blackheads)
Starts from best3.pt, applies augmentation focused on rare classes,
saves new models to best4.pt and last4.pt (no overwriting!)
"""

import os
import sys
import torch
import yaml
import shutil
from pathlib import Path

def main():
    print("=" * 60)
    print("YOLOv5 TRAINING - FOCUS ON RARE CLASSES (Nodules & Blackheads)")
    print("=" * 60)
    
    # Setup paths
    project_root = Path(__file__).parent
    gitignore_dir = project_root / ".gitignore"
    
    # Check for GPU
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f"\n[1] Device: {device.upper()}")
    if device == 'cuda':
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
    
    # Create data.yaml with correct paths
    print("\n[2] Creating data configuration...")
    data_yaml = {
        'path': str(gitignore_dir.absolute()),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 6,
        'names': ['blackheads', 'dark spot', 'nodules', 'papules', 'pustules', 'whiteheads']
    }
    
    yaml_path = project_root / "data_train_rare.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    print(f"[OK] Created {yaml_path}")
    
    # Create custom hyperparameters for rare class focus
    print("\n[3] Creating custom hyperparameters...")
    hyp_yaml = {
        'lr0': 0.01,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3.0,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'box': 0.05,
        'cls': 0.5,
        'cls_pw': 1.0,
        'obj': 1.0,
        'obj_pw': 1.0,
        'iou_t': 0.20,
        'anchor_t': 4.0,
        'fl_gamma': 0.0,
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.15,
        'copy_paste': 0.1
    }
    
    hyp_path = project_root / "hyp_rare_classes.yaml"
    with open(hyp_path, 'w') as f:
        yaml.dump(hyp_yaml, f, default_flow_style=False)
    print(f"[OK] Created {hyp_path}")
    
    # Check for best3.pt
    print("\n[4] Checking for weights...")
    initial_weights = gitignore_dir / "models" / "best3.pt"
    
    if initial_weights.exists():
        print(f"[OK] Found initial weights: {initial_weights}")
    else:
        print(f"[ERROR] best3.pt not found at {initial_weights}")
        print("Falling back to best2.pt")
        initial_weights = gitignore_dir / "models" / "best2.pt"
        if not initial_weights.exists():
            print("[ERROR] No weights found!")
            return
    
    # Check for YOLOv5
    print("\n[5] Checking YOLOv5...")
    yolo_path = project_root / "yolov5"
    if not yolo_path.exists():
        print(f"[INFO] YOLOv5 directory not found, cloning...")
        import subprocess
        subprocess.run([
            "git", "clone", "https://github.com/ultralytics/yolov5.git",
            str(yolo_path)
        ], check=True)
    
    # Training parameters
    print("\n[6] Training parameters:")
    print(f"    Initial weights: {initial_weights}")
    print(f"    Data: {yaml_path}")
    print(f"    Epochs: 150")
    print(f"    Batch size: 16")
    print(f"    Image size: 640")
    print(f"    Device: {device}")
    print(f"    Patience: 50")
    print(f"    Focus: Rare classes (nodules & blackheads)")
    print(f"    New models will be saved as: best4.pt and last4.pt")
    print(f"    [SAFE] No existing models will be overwritten!")
    
    # Train
    print("\n[7] Starting training...")
    print("-" * 60)
    
    try:
        sys.path.insert(0, str(yolo_path))
        from train import run
        
        # Run training
        run(
            data=str(yaml_path),
            epochs=150,
            batch_size=16,
            imgsz=640,
            weights=str(initial_weights),
            device=device,
            patience=50,
            project=str(project_root / "runs" / "train"),
            name='exp4',
            exist_ok=True,
            resume=False,
            verbose=True,
            amp=True,
            workers=4,
            cache=True,
            hyp=str(hyp_path)
        )
        
        print("\n[8] Training complete!")
        
        # Copy the trained models
        exp_dir = project_root / "runs" / "train" / "exp4"
        if exp_dir.exists():
            best_weights = exp_dir / "weights" / "best.pt"
            last_weights = exp_dir / "weights" / "last.pt"
            
            # Copy to models directory
            models_dir = gitignore_dir / "models"
            models_dir.mkdir(exist_ok=True)
            
            if best_weights.exists():
                shutil.copy(best_weights, models_dir / "best4.pt")
                print(f"[OK] New best model saved to: {models_dir / 'best4.pt'}")
            
            if last_weights.exists():
                shutil.copy(last_weights, models_dir / "last4.pt")
                print(f"[OK] Checkpoint saved to: {models_dir / 'last4.pt'}")
            
            print("\n[INFO] All previous models (best1.pt, best2.pt, best3.pt) are preserved!")
        
        print("\n" + "=" * 60)
        print("RARE CLASS FOCUSED TRAINING COMPLETE!")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted by user")
        exp_dir = project_root / "runs" / "train" / "exp4"
        last_weights = exp_dir / "weights" / "last.pt"
        if last_weights.exists():
            models_dir = gitignore_dir / "models"
            shutil.copy(last_weights, models_dir / "last4.pt")
            print(f"[OK] Checkpoint saved to: {models_dir / 'last4.pt'}")
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
