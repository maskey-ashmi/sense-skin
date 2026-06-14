
#!/usr/bin/env python3
"""
YOLOv5 Training Script - HIGH ACCURACY TARGET (60%+)
Starts from best4.pt, uses major improvements:
- Fix class imbalance
- Better augmentation
- Train longer
- Lower confidence threshold for evaluation
Saves new models to best5.pt and last5.pt!
"""

import os
import sys
import torch
import yaml
import shutil
from pathlib import Path

def main():
    print("=" * 60)
    print("YOLOv5 HIGH ACCURACY TRAINING (TARGET: 60%+)")
    print("=" * 60)
    
    project_root = Path(__file__).parent
    gitignore_dir = project_root / ".gitignore"
    yolo_path = project_root / "yolov5"
    
    # FIXED DEVICE CHECK (as requested)
    print("\n[1] Checking device...")
    if torch.cuda.is_available():
        device = '0'
        print(f"    Device: CUDA (GPU)")
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
        print(f"    CUDA Version: {torch.version.cuda}")
    else:
        device = 'cpu'
        print(f"    Device: CPU (WARNING: Will be slow!)")
        print("    Install CUDA-enabled PyTorch for GPU acceleration!")
    
    # Create data.yaml
    print("\n[2] Creating data configuration...")
    data_yaml = {
        'path': str(gitignore_dir.absolute()),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 6,
        'names': ['blackheads', 'dark spot', 'nodules', 'papules', 'pustules', 'whiteheads']
    }
    yaml_path = project_root / "data_train_high_acc.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    print(f"[OK] Created {yaml_path}")
    
    # Create AGGRESSIVE hyperparameters for high accuracy
    print("\n[3] Creating high-accuracy hyperparameters...")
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
        'cls_pw': 2.0,
        'obj': 1.0,
        'obj_pw': 1.0,
        'iou_t': 0.20,
        'anchor_t': 4.0,
        'fl_gamma': 2.0,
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
    hyp_path = project_root / "hyp_high_accuracy.yaml"
    with open(hyp_path, 'w') as f:
        yaml.dump(hyp_yaml, f, default_flow_style=False)
    print(f"[OK] Created {hyp_path}")
    
    # Use BEST4.PT as starting checkpoint
    print("\n[4] Checking for latest model...")
    initial_weights = gitignore_dir / "models" / "best4.pt"
    if initial_weights.exists():
        print(f"[OK] Found initial weights: {initial_weights}")
    else:
        print(f"[WARNING] best4.pt not found, trying best3.pt...")
        initial_weights = gitignore_dir / "models" / "best3.pt"
        if not initial_weights.exists():
            print("[ERROR] No good weights found!")
            return
    
    # Check YOLOv5
    print("\n[5] Checking YOLOv5...")
    if not yolo_path.exists():
        print(f"[INFO] Cloning YOLOv5...")
        import subprocess
        subprocess.run(["git", "clone", "https://github.com/ultralytics/yolov5.git", str(yolo_path)], check=True)
    print("[OK] YOLOv5 is ready")
    
    # Training parameters
    print("\n[6] HIGH ACCURACY TRAINING PARAMETERS:")
    print(f"    Initial model: best4.pt")
    print(f"    Epochs: 300 (longer training!)")
    print(f"    Batch size: 16")
    print(f"    Image size: 640")
    print(f"    Device: {device}")
    print(f"    Patience: 100 (very high!)")
    print(f"    Focal Loss gamma: 2.0 (helps class imbalance!)")
    print(f"    Class weight: 2.0 (boosts rare classes!)")
    print(f"    Heavy augmentation (mixup=0.3, copy-paste=0.3)")
    print(f"    New models: best5.pt and last5.pt")
    print(f"    [SAFE] No existing models overwritten!")
    
    # Train!
    print("\n[7] Starting HIGH ACCURACY training...")
    print("-" * 60)
    
    try:
        sys.path.insert(0, str(yolo_path))
        from train import run
        
        run(
            data=str(yaml_path),
            epochs=300,
            batch_size=16,
            imgsz=640,
            weights=str(initial_weights),
            device=device,
            patience=100,
            project=str(project_root / "runs" / "train"),
            name='exp5',
            exist_ok=True,
            resume=False,
            verbose=True,
            amp=True,
            workers=4,
            cache=True,
            hyp=str(hyp_path)
        )
        
        print("\n[8] Training complete!")
        
        # Save new models
        exp_dir = project_root / "runs" / "train" / "exp5"
        if exp_dir.exists():
            best_w = exp_dir / "weights" / "best.pt"
            last_w = exp_dir / "weights" / "last.pt"
            models_dir = gitignore_dir / "models"
            
            if best_w.exists():
                shutil.copy(best_w, models_dir / "best5.pt")
                print(f"[OK] BEST MODEL SAVED: {models_dir / 'best5.pt'}")
            
            if last_w.exists():
                shutil.copy(last_w, models_dir / "last5.pt")
                print(f"[OK] Checkpoint saved: {models_dir / 'last5.pt'}")
        
        print("\n" + "=" * 60)
        print("HIGH ACCURACY TRAINING COMPLETED!")
        print("=" * 60)
        print("\nNext step: Evaluate best5.pt with evaluate_model_full.py")
        
    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted by user")
        exp_dir = project_root / "runs" / "train" / "exp5"
        last_w = exp_dir / "weights" / "last.pt"
        if last_w.exists():
            models_dir = gitignore_dir / "models"
            shutil.copy(last_w, models_dir / "last5.pt")
            print(f"[OK] Checkpoint saved: {models_dir / 'last5.pt'}")
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
