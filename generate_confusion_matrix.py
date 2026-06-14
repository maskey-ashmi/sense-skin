
#!/usr/bin/env python3
"""
Generate and visualize confusion matrix for the latest acne detection model!
"""
from pathlib import Path
from ultralytics import YOLO
import torch
import matplotlib.pyplot as plt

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
    print("  GENERATING CONFUSION MATRIX")
    print("=" * 55)

    model = YOLO(str(model_path))
    
    # Run validation with plots=True to auto-generate confusion matrix
    results = model.val(
        data=str(yaml_path),
        split='test',
        imgsz=640,
        device=DEVICE,
        verbose=True,
        workers=0,
        plots=True,
        conf=0.25,
        iou = 0.45
    )

    print("\n" + "=" * 55)
    print("  CONFUSION MATRIX GENERATED!")
    print("=" * 55)
    print(f"  Results saved to: {results.save_dir}")
    print(f"  - confusion_matrix.png")
    print(f"  - confusion_matrix_normalized.png")
    print("=" * 55)
