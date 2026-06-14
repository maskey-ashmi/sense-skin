import torch
from ultralytics import YOLO
import os
from pathlib import Path

# 1. Load your best model
model_path = r'D:\skin_project - Copy\models\best_acne_yolov8s_4class.pt'
model = YOLO(model_path)

# 2. Define path to your validation images
# Update this to your actual validation image folder
val_images_path = r'D:\skin_project - Copy\dataset\valid\images' 
output_path = r'D:\skin_project - Copy\label_audit_results'

def run_audit():
    print("--- Starting Label Audit ---")
    
    # Run prediction on validation set
    results = model.predict(
        source=val_images_path,
        conf=0.25,      # Show anything the model is 25% sure about
        save=True,      # Save images with boxes
        project=output_path,
        name='audit_run',
        exist_ok=True
    )
    
    print(f"--- Audit Complete! ---")
    print(f"Go to {output_path}/audit_run to see the images.")
    print("\nWHAT TO LOOK FOR:")
    print("1. Red boxes where you didn't put a label? -> You missed a spot in your dataset.")
    print("2. Model box is much tighter than your label? -> Your labels are 'loose'.")
    print("3. Model confused two types? -> Your classes are inconsistent.")

if __name__ == '__main__':
    run_audit()