
#!/usr/bin/env python3
"""
YOLOv5 Training Script - Longer Training
Trains from best2.pt with higher patience (or no early stopping)
Saves new models to best3.pt and last3.pt
"""

import os
import sys
import torch
import yaml
import shutil
from pathlib import Path

def main():
    print("=" * 60)
    print("YOLOv5 LONGER TRAINING FROM best2.pt")
    print("=" * 60)
    
    # Setup paths
    project_root = Path(__file__).parent
    gitignore_dir = project_root / ".gitignore"
    
    # Check for GPU
    # Use '0' for the YOLOv5 index, or 'cpu'
    device = '0' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n[1] Device: {device.upper()}")
    
    # Check for '0' here, since that's what we assigned above
    if device == '0': 
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("    [WARNING] GPU not available, using CPU.")
    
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
    
    yaml_path = project_root / "data_train_longer.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    print(f"[OK] Created {yaml_path}")
    
    # Check for best2.pt
    print("\n[3] Checking for weights...")
    initial_weights = gitignore_dir / "models" / "best2.pt"
    
    if initial_weights.exists():
        print(f"[OK] Found initial weights: {initial_weights}")
    else:
        print(f"[ERROR] best2.pt not found at {initial_weights}")
        print("Falling back to best1.pt")
        initial_weights = gitignore_dir / "models" / "best1.pt"
        if not initial_weights.exists():
            print("[ERROR] No weights found!")
            return
    
    # Check for YOLOv5
    print("\n[4] Checking YOLOv5...")
    yolo_path = project_root / "yolov5"
    if not yolo_path.exists():
        print(f"[INFO] YOLOv5 directory not found, cloning...")
        import subprocess
        subprocess.run([
            "git", "clone", "https://github.com/ultralytics/yolov5.git",
            str(yolo_path)
        ], check=True)
    
    # Training parameters
    print("\n[5] Training parameters:")
    print(f"    Initial weights: {initial_weights}")
    print(f"    Data: {yaml_path}")
    print(f"    Epochs: 200")  # More epochs
    print(f"    Batch size: 16")
    print(f"    Image size: 640")
    print(f"    Device: {device}")
    print(f"    Patience: 100 (way higher, almost no early stopping!)")
    print(f"    New models will be saved as: best3.pt and last3.pt")
    
    # Train
    print("\n[6] Starting longer training...")
    print("-" * 60)
    
    try:
        sys.path.insert(0, str(yolo_path))
        from train import run
        
        # Run training
        run(
            data=str(yaml_path),
            epochs=200,  # Train for 200 epochs
            batch_size=16,
            imgsz=640,
            weights=str(initial_weights),
            device=device,
            patience=100,  # Very high patience - almost no early stopping
            project=str(project_root / "runs" / "train"),
            name='exp3',
            exist_ok=True,
            resume=False,
            verbose=True,
            amp=True,
            workers=4,
            cache=True,
        )
        
        print("\n[7] Training complete!")
        
        # Copy the trained models
        exp_dir = project_root / "runs" / "train" / "exp3"
        if exp_dir.exists():
            best_weights = exp_dir / "weights" / "best.pt"
            last_weights = exp_dir / "weights" / "last.pt"
            
            # Copy to models directory
            models_dir = gitignore_dir / "models"
            models_dir.mkdir(exist_ok=True)
            
            if best_weights.exists():
                shutil.copy(best_weights, models_dir / "best3.pt")
                print(f"[OK] New best model saved to: {models_dir / 'best3.pt'}")
            
            if last_weights.exists():
                shutil.copy(last_weights, models_dir / "last3.pt")
                print(f"[OK] Checkpoint saved to: {models_dir / 'last3.pt'}")
            
            print("\n[INFO] Your original best1.pt and best2.pt are preserved!")
        
        print("\n" + "=" * 60)
        print("LONGER TRAINING COMPLETE!")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted by user")
        # Still try to save last checkpoint
        exp_dir = project_root / "runs" / "train" / "exp3"
        last_weights = exp_dir / "weights" / "last.pt"
        if last_weights.exists():
            models_dir = gitignore_dir / "models"
            shutil.copy(last_weights, models_dir / "last3.pt")
            print(f"[OK] Checkpoint saved to: {models_dir / 'last3.pt'}")
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
