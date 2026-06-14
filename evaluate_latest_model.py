
#!/usr/bin/env python3
"""
Evaluate the latest best acne detection model on the test set!
"""
from pathlib import Path
from ultralytics import YOLO
import torch

PROJECT_ROOT = Path(__file__).parent
yaml_path = PROJECT_ROOT / "data-2" / "data.yaml"
model_path = PROJECT_ROOT / "models" / "best_acne_yolov8s_4class.pt"

def check_device():
    if torch.cuda.is_available():
        print(f"[OK] GPU detected: {torch.cuda.get_device_name(0)}")
        return '0'
    else:
        print("[WARNING] No GPU found, using CPU")
        return 'cpu'

if __name__ == '__main__':
    DEVICE = check_device()

    print("\n" + "=" * 55)
    print("  EVALUATING LATEST MODEL ON TEST SET")
    print("=" * 55)

    model = YOLO(str(model_path))
    results = model.val(
        data=str(yaml_path),
        split='test',
        imgsz=640,
        device=DEVICE,
        verbose=True,
        workers=0
    )

    print("\n" + "=" * 55)
    print("  TEST SET EVALUATION RESULTS")
    print("=" * 55)
    print(f"  mAP@0.5      : {results.box.map50:.4f}")
    print(f"  mAP@0.5:0.95 : {results.box.map:.4f}")
    print(f"  Precision    : {results.box.mp:.4f}")
    print(f"  Recall       : {results.box.mr:.4f}")
    print("=" * 55)
