
#!/usr/bin/env python3
"""
Evaluate exp_large models with confusion matrices
"""

import os
import sys
import torch
import cv2
import numpy as np
from collections import defaultdict
import pathlib
import matplotlib.pyplot as plt
import seaborn as sns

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


def evaluate_dataset(model, images_dir, labels_dir, class_names, iou_t=0.5, conf_t=0.25):
    tp = 0
    fp = 0
    fn = 0
    num_classes = len(class_names)
    # Confusion matrix: (num_classes +1) x (num_classes +1) for TP/FP/FN
    cm = np.zeros((num_classes, num_classes), dtype=int)
    # Separate counters for FP and FN
    fp_per_class = np.zeros(num_classes, dtype=int)
    fn_per_class = np.zeros(num_classes, dtype=int)
    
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
        matched_pred = set()
        
        # First pass to find matches
        for p_idx, pred in enumerate(pred_boxes):
            best_iou, best_gt_idx = 0, -1
            for g_idx, gt in enumerate(gt_boxes):
                if g_idx in matched_gt or gt['class_id'] != pred['class_id']: continue
                iou = compute_iou(pred['bbox'], gt['bbox'])
                if iou > best_iou and iou >= iou_t:
                    best_iou, best_gt_idx = iou, g_idx
                    
            if best_gt_idx != -1:
                matched_gt.add(best_gt_idx)
                matched_pred.add(p_idx)
                gt_cls = gt_boxes[best_gt_idx]['class_id']
                pred_cls = pred['class_id']
                if 0 <= gt_cls < num_classes and 0 <= pred_cls < num_classes:
                    cm[gt_cls][pred_cls] += 1
                    tp +=1
        
        # False positives (unmatched predictions)
        for p_idx, pred in enumerate(pred_boxes):
            if p_idx not in matched_pred:
                pred_cls = pred['class_id']
                if 0 <= pred_cls < num_classes:
                    fp_per_class[pred_cls] += 1
                fp +=1
        
        # False negatives (unmatched GT)
        for g_idx, gt in enumerate(gt_boxes):
            if g_idx not in matched_gt:
                gt_cls = gt['class_id']
                if 0 <= gt_cls < num_classes:
                    fn_per_class[gt_cls] += 1
                fn +=1
        
    return tp, fp, fn, cm, fp_per_class, fn_per_class


def plot_confusion_matrix(cm, class_names, save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Confusion matrix saved to {save_path}")
    plt.close()


def main():
    class_names = ['blackheads', 'dark spot', 'nodules', 'papules', 'pustules', 'whiteheads']
    models_to_test = [
        ("models/best_large.pt", "best_large"),
    ]
    
    test_images = "dataset/test/images"
    test_labels = "dataset/test/labels"
    
    if not os.path.exists(test_images):
        print(f"[ERROR] Could not find {test_images}")
        return

    print("="*80)
    print("EVALUATING EXP_LARGE MODELS ON TEST DATASET")
    print("="*80)
    print(f"{'Model':<20} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-"*80)

    for model_path, model_name in models_to_test:
        if not os.path.exists(model_path):
            print(f"{model_name:<20} | {'- NOT FOUND':<10}")
            continue
            
        model = load_yolo_model(model_path)
        if model is None:
            continue
            
        tp, fp, fn, cm, fp_per_class, fn_per_class = evaluate_dataset(model, test_images, test_labels, class_names)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"{model_name:<20} | {precision*100:>8.2f}% | {recall*100:>8.2f}% | {f1*100:>8.2f}%")
        
        # Plot confusion matrix
        plot_confusion_matrix(cm, class_names, save_path=f'cm_{model_name}.png')

    print("="*80)

if __name__ == "__main__":
    main()
