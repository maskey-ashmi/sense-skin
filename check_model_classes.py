
#!/usr/bin/env python3
"""
Check classes in YOLO models!
"""
from pathlib import Path
import torch
import functools
import pathlib
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).parent

def check_best4_classes():
    print("\n--- Checking best4.pt ---")
    weights_path = PROJECT_ROOT / "models" / "best4.pt"
    abs_path = str(weights_path)
    print(f"Weights path: {abs_path}")

    temp_posix = pathlib.PosixPath
    pathlib.PosixPath = pathlib.WindowsPath
    orig_load = torch.load
    torch.load = functools.partial(orig_load, weights_only=False)

    try:
        model = torch.hub.load('ultralytics/yolov5', 'custom', path=abs_path, verbose=False)
        print("Classes:", model.names)
    except Exception as e:
        print(f"Error: {e}")
    finally:
        torch.load = orig_load
        pathlib.PosixPath = temp_posix

def check_best_yolov8_classes():
    print("\n--- Checking best_acne_yolov8s_4class.pt ---")
    weights_path = PROJECT_ROOT / "models" / "best_acne_yolov8s_4class.pt"
    abs_path = str(weights_path)
    print(f"Weights path: {abs_path}")

    try:
        model = YOLO(abs_path)
        print("Classes:", model.names)
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_best4_classes()
    check_best_yolov8_classes()
