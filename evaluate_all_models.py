#!/usr/bin/env python3
"""
Evaluate All Saved YOLOv5 Models
"""

import os
import sys
import torch
import cv2
import numpy as np
from collections import defaultdict
import pathlib

# Suppress ultralytics auto-update warning that causes pip errors on python 3.13
os.environ['YOLOv5_VERBOSE'] = 'False'

def load_yolo_model(weights_path):
    abs_path = os.path.abspath(weights_path)
    if not os.path.exists(abs_path):
        return None

    try:
        temp_posix = pathlib.PosixPath
        pathlib.PosixPath = pathlib.WindowsPath
        orig_load = torch.load
        
        import functools
        torch.load = functools.partial(orig_load, weights_only=False)

        hub_dir = os.path.join(os.path.dirname(__file__), "yolov5")
        if os.path.isdir(hub_dir):
            model = torch.hub.load(hub_dir, "custom", path=abs_path, source="local", verbose=False, force_reload=True)
        else:
            model = torch.hub.load("ultralytics/yolov5", "custom", path=abs_path, verbose=False, force_reload=True)

        torch.load = orig_load
        pathlib.PosixPath = temp_posix

        # Using confidence 0.25 for standard evaluation
        model.conf = 0.25
        model.iou = 0.45
        return model
    except Exception as e:
        print(f"Failed to load model {weights_path}: {e}")
        return None

def parse_label_file(label_path, img_width, img_height):
    boxes = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    xc = float(parts[1]) * img_width
                    yc = float(parts[2]) * img_height
                    w = float(parts[3]) * img_width
                    h = float(parts[4]) * img_height
                    boxes.append({'class_id': cls_id, 'bbox': [xc - w/2, yc - h/2, xc + w/2, yc + h/2]})
    return boxes

def compute_iou(box1, box2):
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = (box1[2]-box1[0])*(box1[3]-box1[1]) + (box2[2]-box2[0])*(box2[3]-box2[1]) - intersection
    return intersection / union if union > 0 else 0

def evaluate_dataset(model, images_dir, labels_dir, iou_t=0.5, conf_t=0.25):
    tp = 0
    fp = 0
    fn = 0
    
    image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
    
    for img_file in image_files:
        img_path = os.path.join(images_dir, img_file)
        label_path = os.path.join(labels_dir, os.path.splitext(img_file)[0]+'.txt')
        
        img = cv2.imread(img_path)
        if img is None: continue
        h, w = img.shape[:2]
        
        gt_boxes = parse_label_file(label_path, w, h)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = model(img_rgb)
        
        pred_boxes = []
        for det in results.xyxy[0].cpu().numpy():
            x1, y1, x2, y2, conf, cls = det
            if conf >= conf_t:
                pred_boxes.append({'class_id': int(cls), 'bbox': [x1,y1,x2,y2]})
                
        matched_gt = set()
        for p_idx, pred in enumerate(pred_boxes):
            best_iou, best_gt_idx = 0, -1
            for g_idx, gt in enumerate(gt_boxes):
                if g_idx in matched_gt or gt['class_id'] != pred['class_id']: continue
                iou = compute_iou(pred['bbox'], gt['bbox'])
                if iou > best_iou and iou >= iou_t:
                    best_iou, best_gt_idx = iou, g_idx
                    
            if best_gt_idx != -1:
                tp += 1
                matched_gt.add(best_gt_idx)
            else:
                fp += 1
                
        fn += len(gt_boxes) - len(matched_gt)
        
    return tp, fp, fn

def main():
    models_to_test = [
        "models/best.pt",
        "models/best1.pt",
        "models/best2.pt",
        "models/best3.pt",
        "models/best4.pt",
        "models/best5.pt"
        "runs/train/exp5/weights/best.pt",
        "runs/train/exp5/weights/last.pt",
    
    ]
    
    # Corrected dataset paths
    test_images = "dataset/test/images"
    test_labels = "dataset/test/labels"
    
    if not os.path.exists(test_images):
        print(f"[ERROR] Could not find {test_images}")
        return

    print("="*60)
    print("EVALUATING ALL MODELS ON TEST DATASET")
    print("="*60)
    print(f"{'Model':<18} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 55)

    best_f1 = 0
    best_model_name = ""

    for model_path in models_to_test:
        if not os.path.exists(model_path):
            continue
            
        model = load_yolo_model(model_path)
        if model is None:
            continue
            
        tp, fp, fn = evaluate_dataset(model, test_images, test_labels)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"{os.path.basename(model_path):<18} | {precision*100:>8.2f}% | {recall*100:>8.2f}% | {f1*100:>8.2f}%")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = os.path.basename(model_path)

    print("-" * 55)
    if best_model_name:
        print(f"\n🏆 Best Model: {best_model_name} (F1: {best_f1*100:.2f}%)")
    print("="*60)

if __name__ == "__main__":
    main()
