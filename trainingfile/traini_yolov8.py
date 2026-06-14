#!/usr/bin/env python3
"""
YOLOv8 Acne Detection Training Script
Classes: blackheads, dark spot, nodules, papules, pustules, whiteheads
"""

import os
import sys
import shutil
import yaml
from pathlib import Path

# ─────────────────────────────────────────────
#  1. CHECK DEPENDENCIES
# ─────────────────────────────────────────────
try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] ultralytics not installed.")
    print("        Run: pip install ultralytics")
    sys.exit(1)

try:
    import torch
    print(f"[OK] PyTorch version : {torch.__version__}")
    if torch.cuda.is_available():
        print(f"[OK] GPU detected     : {torch.cuda.get_device_name(0)}")
        print(f"[OK] VRAM             : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        DEVICE = '0'
    else:
        print("[WARNING] No GPU found — training will be very slow on CPU!")
        DEVICE = 'cpu'
except ImportError:
    print("[ERROR] PyTorch not installed.")
    sys.exit(1)


# ─────────────────────────────────────────────
#  2. PATHS — EDIT THESE IF NEEDED
# ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
DATASET_DIR  = PROJECT_ROOT / "dataset"       # folder with train/valid/test
RUNS_DIR     = PROJECT_ROOT / "runs" / "train"
MODELS_DIR   = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
#  3. CREATE data.yaml AUTOMATICALLY
# ─────────────────────────────────────────────
data_yaml = {
    'path' : str(DATASET_DIR.absolute()),
    'train': 'train/images',
    'val'  : 'valid/images',
    'test' : 'test/images',
    'nc'   : 6,
    'names': ['blackheads', 'dark spot', 'nodules',
              'papules', 'pustules', 'whiteheads']
}

yaml_path = PROJECT_ROOT / "data_acne.yaml"
with open(yaml_path, 'w') as f:
    yaml.dump(data_yaml, f, default_flow_style=False)
print(f"[OK] data.yaml saved  : {yaml_path}")


# ─────────────────────────────────────────────
#  4. QUICK DATASET SANITY CHECK
# ─────────────────────────────────────────────
print("\n[INFO] Dataset class distribution:")
names = data_yaml['names']
for split in ['train', 'valid', 'test']:
    label_dir = DATASET_DIR / split / 'labels'
    if not label_dir.exists():
        print(f"  [WARNING] {split} labels folder not found: {label_dir}")
        continue
    counts = {i: 0 for i in range(6)}
    for f in label_dir.glob('*.txt'):
        for line in f.read_text().splitlines():
            parts = line.strip().split()
            if parts:
                counts[int(parts[0])] += 1
    total = sum(counts.values())
    print(f"\n  {split} ({total} instances):")
    for i, name in enumerate(names):
        bar = '█' * (counts[i] // max(total // 40, 1))
        print(f"    {name:<12} {counts[i]:>5}  {bar}")


# ─────────────────────────────────────────────
#  5. TRAINING
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("  STARTING YOLOv8m ACNE DETECTION TRAINING")
print("=" * 55)

model = YOLO('yolov8m.pt')  # medium — best balance for small datasets

try:
    results = model.train(
        data        = str(yaml_path),
        epochs      = 300,
        imgsz       = 1280,       # large input — critical for tiny acne spots
        batch       = 16,         # reduce to 8 if you get OOM errors
        device      = DEVICE,

        # ── Learning rate (fixed from yolov5 mistake) ──
        lr0         = 0.01,       # initial LR
        lrf         = 0.01,       # final LR factor → ends at lr0 * lrf = 0.0001
        cos_lr      = True,       # cosine annealing — much smoother decay

        # ── Regularisation ──
        weight_decay= 0.0005,
        dropout     = 0.0,

        # ── Early stopping ──
        patience    = 50,         # stop if no improvement for 50 epochs

        # ── Augmentation ──
        augment     = True,
        hsv_h       = 0.015,
        hsv_s       = 0.7,        # strong saturation aug for skin tone variety
        hsv_v       = 0.4,
        degrees     = 10.0,
        translate   = 0.1,
        scale       = 0.5,
        fliplr      = 0.5,
        flipud      = 0.0,
        mosaic      = 1.0,        # mosaic helps with small lesion detection
        mixup       = 0.1,        # mild mixup
        copy_paste  = 0.1,        # helps minority classes (blackheads!)

        # ── Output ──
        project     = str(RUNS_DIR),
        name        = 'acne_yolov8m',
        exist_ok    = True,
        verbose     = True,
        amp         = True,       # mixed precision — saves VRAM
        workers     = 4,
        save        = True,
        save_period = 50,         # save checkpoint every 50 epochs
    )

    # ─────────────────────────────────────────
    #  6. SAVE BEST MODEL
    # ─────────────────────────────────────────
    exp_dir  = RUNS_DIR / 'acne_yolov8m'
    best_pt  = exp_dir / 'weights' / 'best.pt'

    if best_pt.exists():
        dest = MODELS_DIR / 'best_acne_yolov8m.pt'
        shutil.copy(best_pt, dest)
        print(f"\n[OK] Best model saved : {dest}")
    else:
        print("\n[WARNING] best.pt not found — check runs folder manually")

    # ─────────────────────────────────────────
    #  7. QUICK EVALUATION ON TEST SET
    # ─────────────────────────────────────────
    print("\n[INFO] Running evaluation on test set...")
    best_model = YOLO(str(best_pt))
    metrics = best_model.val(
        data   = str(yaml_path),
        split  = 'test',
        imgsz  = 1280,
        device = DEVICE,
    )

    print("\n" + "=" * 55)
    print("  FINAL RESULTS")
    print("=" * 55)
    print(f"  mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95 : {metrics.box.map:.4f}")
    print(f"  Precision    : {metrics.box.mp:.4f}")
    print(f"  Recall       : {metrics.box.mr:.4f}")
    print("=" * 55)

    print("\n[INFO] Per-class results:")
    for i, name in enumerate(names):
        try:
            print(f"  {name:<12}  AP50: {metrics.box.ap50[i]:.4f}")
        except Exception:
            pass

    print(f"\n[DONE] Training complete. Check: {exp_dir}")

except torch.cuda.OutOfMemoryError:
    print("\n[ERROR] GPU out of memory!")
    print("  Fix: reduce batch size to 8 or imgsz to 640 and retry.")

except Exception as e:
    import traceback
    print(f"\n[ERROR] Training failed: {e}")
    traceback.print_exc()