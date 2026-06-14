#!/usr/bin/env python3
"""
YOLOv8 Acne Detection - 25-Epoch High-Res Test
Testing imgsz=800 on RTX 3050 before full 200-epoch run.
"""
import torch
import sys
import shutil
from pathlib import Path

def main():
    PROJECT_ROOT = Path(__file__).parent
    MODELS_DIR   = PROJECT_ROOT / "models"
    RUNS_DIR     = PROJECT_ROOT / "runs" / "train"
    yaml_path    = PROJECT_ROOT / "data.yaml"
    
    # Start from your current best weights
    prev_best = MODELS_DIR / 'best_acne_yolov8s_4class.pt'
    model_to_load = str(prev_best) if prev_best.exists() else 'yolov8s.pt'

    from ultralytics import YOLO
    model = YOLO(model_to_load)

    try:
        print(f"\n[STARTING] 75-Epoch Test at {800}px resolution...")
        
        results = model.train(
            data         = str(yaml_path),
            epochs       = 55,           # Short run to verify performance
            imgsz        = 800,          # High resolution check
            batch        = 2,            # Safe batch for 6GB VRAM
            device       = '0',
            
            # ── Hyperparameters ──
            lr0          = 0.001,
            warmup_epochs= 3.0,          # Shorter warmup for shorter run
            box          = 7.5,          
            cls          = 2.0,          
            
            # ── Management ──
            project      = str(RUNS_DIR),
            name         = 'acne_high_res_test',
            exist_ok     = True,
        )

        # Update backup if it actually improves in these 25 epochs
        new_best = RUNS_DIR / 'acne_high_res_test' / 'weights' / 'best.pt'
        if new_best.exists():
            shutil.copy(new_best, prev_best)
            print(f"\n[SUCCESS] Test complete. Weights updated: {prev_best}")

    except torch.cuda.OutOfMemoryError:
        print("\n[ERROR] CUDA Out of Memory! Your GPU cannot handle 800px. Change imgsz to 640.")
    except Exception as e:
        print(f"[ERROR] {e}")

if __name__ == '__main__':
    main()