#!/usr/bin/env python3
"""
Evaluate the integrated web model (best_acne_yolov8s_single_class.pt)
on data-2 validation and test splits.
"""
import os
import sys
from pathlib import Path
from ultralytics import YOLO
import torch

PROJECT_ROOT = Path(__file__).parent
DATA_YAML = PROJECT_ROOT / "data-2" / "data.yaml"
MODEL_PATH = PROJECT_ROOT / "models" / "best_acne_yolov8s_single_class.pt"
OUTPUT_DIR = PROJECT_ROOT / "evaluation_web_model"
OUTPUT_DIR.mkdir(exist_ok=True)

def main():
    print("=" * 60)
    print("  EVALUATING INTEGRATED WEB MODEL")
    print(f"  Model: {MODEL_PATH.name}")
    print(f"  Dataset Config: {DATA_YAML}")
    print("=" * 60)

    if not MODEL_PATH.exists():
        print(f"[ERROR] Integrated model not found at: {MODEL_PATH}")
        sys.exit(1)
        
    if not DATA_YAML.exists():
        print(f"[ERROR] Dataset configuration not found at: {DATA_YAML}")
        sys.exit(1)

    # Force CPU since PyTorch is not compiled with CUDA enabled
    device = 'cpu'
    print(f"[INFO] Evaluating on device: {device}")

    # Load YOLOv8 model
    model = YOLO(str(MODEL_PATH))

    # Evaluate on VALIDATION split
    print("\n--- Evaluating on VALIDATION split ---")
    val_results = model.val(
        data=str(DATA_YAML),
        split='val',
        imgsz=640,
        device=device,
        plots=True,
        project=str(OUTPUT_DIR),
        name='val_split',
        exist_ok=True,
        verbose=True
    )

    # Evaluate on TEST split
    print("\n--- Evaluating on TEST split ---")
    test_results = model.val(
        data=str(DATA_YAML),
        split='test',
        imgsz=640,
        device=device,
        plots=True,
        project=str(OUTPUT_DIR),
        name='test_split',
        exist_ok=True,
        verbose=True
    )

    # Print summary
    print("\n" + "=" * 60)
    print("  EVALUATION SUMMARY")
    print("=" * 60)
    print("  Split       | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall")
    print("  ------------+---------+--------------+-----------+--------")
    print(f"  Validation  | {val_results.box.map50*100:7.2f}% | {val_results.box.map*100:12.2f}% | {val_results.box.mp*100:9.2f}% | {val_results.box.mr*100:6.2f}%")
    print(f"  Test        | {test_results.box.map50*100:7.2f}% | {test_results.box.map*100:12.2f}% | {test_results.box.mp*100:9.2f}% | {test_results.box.mr*100:6.2f}%")
    print("=" * 60)

    print(f"\n[SUCCESS] Plots, curves, and confusion matrices are saved to:")
    print(f"  Validation: {OUTPUT_DIR}/val_split")
    print(f"  Test:       {OUTPUT_DIR}/test_split")
    print("=" * 60)

if __name__ == "__main__":
    main()
