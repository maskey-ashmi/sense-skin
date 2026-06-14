
#!/usr/bin/env python3
"""
High Accuracy Evaluation Script
Uses lower confidence threshold (0.15 instead of 0.25) to boost recall!
"""

import os
import sys
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
import argparse

def load_yolo_model(weights_path, device='cpu'):
    """Load YOLO model"""
    import torch
    import functools
    import pathlib
    abs_path = os.path.abspath(weights_path)
    if not os.path.exists(abs_path):
        print(f"[ERROR] Weights not found: {abs_path}")
        return None
    try:
        temp_posix = pathlib.PosixPath
        pathlib.PosixPath = pathlib.WindowsPath
        orig_load = torch.load
        torch.load = functools.partial(orig_load, weights_only=False)
        hub_dir = os.path.join(os.path.dirname(abs_path), "yolov5")
        if os.path.isdir(hub_dir):
            model = torch.hub.load(hub_dir, "custom", path=abs_path, source="local", verbose=False)
        else:
            model = torch.hub.load("ultralytics/yolov5", "custom", path=abs_path, verbose=False)
        torch.load = orig_load
        pathlib.PosixPath = temp_posix
        model.conf = 0.15
        model.iou = 0.45
        print(f"[OK] Loaded model: {abs_path}")
        print(f"[INFO] Using confidence threshold: 0.15 (LOWER to boost recall!)")
        return model
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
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


def evaluate_dataset(model, images_dir, labels_dir, class_names, iou_t=0.5, conf_t=0.15):
    num_classes = len(class_names)
    tp, fp, fn, all_gt, all_preds = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    cm = np.zeros((num_classes+1, num_classes+1), dtype=int)
    image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
    print(f"\nEvaluating {len(image_files)} images at conf_threshold={conf_t}...")
    for img_file in image_files:
        img_path = os.path.join(images_dir, img_file)
        label_path = os.path.join(labels_dir, os.path.splitext(img_file)[0]+'.txt')
        img = cv2.imread(img_path)
        if img is None: continue
        h, w = img.shape[:2]
        gt_boxes = parse_label_file(label_path, w, h)
        for gt in gt_boxes: all_gt[gt['class_id']] +=1
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = model(img_rgb)
        pred_boxes = []
        for det in results.xyxy[0].cpu().numpy():
            x1, y1, x2, y2, conf, cls = det
            if conf >= conf_t:
                cls = int(cls)
                pred_boxes.append({'class_id': cls, 'bbox': [x1,y1,x2,y2]})
                all_preds[cls] +=1
        matched_gt = set()
        matched_pred = set()
        for p_idx, pred in enumerate(pred_boxes):
            best_iou, best_gt_idx = 0, -1
            for g_idx, gt in enumerate(gt_boxes):
                if g_idx in matched_gt or gt['class_id'] != pred['class_id']: continue
                iou = compute_iou(pred['bbox'], gt['bbox'])
                if iou > best_iou and iou >= iou_t:
                    best_iou, best_gt_idx = iou, g_idx
            if best_gt_idx != -1:
                tp[pred['class_id']] +=1
                matched_gt.add(best_gt_idx)
                matched_pred.add(p_idx)
                cm[gt_boxes[best_gt_idx]['class_id']][pred['class_id']] +=1
            else:
                fp[pred['class_id']] +=1
                cm[num_classes][pred['class_id']] +=1
        for g_idx, gt in enumerate(gt_boxes):
            if g_idx not in matched_gt:
                fn[gt['class_id']] +=1
                cm[gt['class_id']][num_classes] +=1
    return tp, fp, fn, all_gt, all_preds, cm


def print_metrics(tp, fp, fn, all_gt, all_preds, class_names, name):
    print("\n" + "="*80)
    print(f"{name.upper()} DATASET RESULTS (confidence=0.15)")
    print("="*80)
    n_classes = len(class_names)
    total_tp, total_fp, total_fn = sum(tp.values()), sum(fp.values()), sum(fn.values())
    precision = total_tp/(total_tp+total_fp) if (total_tp+total_fp)>0 else 0
    recall = total_tp/(total_tp+total_fn) if (total_tp+total_fn)>0 else 0
    f1 = 2*(precision*recall)/(precision+recall) if (precision+recall)>0 else 0
    print(f"\nOVERALL METRICS:")
    print(f"  Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"  F1 Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"\nPER-CLASS METRICS:")
    print(f"{'Class':<15} {'Precision':<10} {'Recall':<10} {'F1':<10} {'GT':<8} {'Pred':<8}")
    print("-"*70)
    for cls_id in range(n_classes):
        cn = class_names[cls_id]
        tp_c, fp_c, fn_c = tp.get(cls_id,0), fp.get(cls_id,0), fn.get(cls_id,0)
        gt_c, pred_c = all_gt.get(cls_id,0), all_preds.get(cls_id,0)
        p = tp_c/(tp_c+fp_c) if (tp_c+fp_c)>0 else 0
        r = tp_c/(tp_c+fn_c) if (tp_c+fn_c)>0 else 0
        f = 2*(p*r)/(p+r) if (p+r)>0 else 0
        print(f"{cn:<15} {p*100:<10.2f} {r*100:<10.2f} {f*100:<10.2f} {gt_c:<8} {pred_c:<8}")
    return precision, recall, f1


def plot_cm(cm, class_names, name, save_path):
    labels = class_names + ['FP']
    plt.figure(figsize=(12,10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(f'Confusion Matrix - {name} (conf=0.15)')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\n[OK] Confusion matrix saved: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="High-Accuracy Evaluation (conf=0.15)")
    parser.add_argument("--weights", type=str, default=".gitignore/models/best5.pt", help="Model path")
    parser.add_argument("--test-images", type=str, default=".gitignore/test/images")
    parser.add_argument("--test-labels", type=str, default=".gitignore/test/labels")
    parser.add_argument("--val-images", type=str, default=".gitignore/valid/images")
    parser.add_argument("--val-labels", type=str, default=".gitignore/valid/labels")
    args = parser.parse_args()
    class_names = ['blackheads', 'dark spot', 'nodules', 'papules', 'pustules', 'whiteheads']
    print("="*80)
    print("HIGH ACCURACY EVALUATION (CONFIDENCE THRESHOLD = 0.15)")
    print("="*80)

    # If best5.pt doesn't exist, try best4.pt
    if not os.path.exists(args.weights):
        print(f"[INFO] {args.weights} not found, trying best4.pt...")
        args.weights = ".gitignore/models/best4.pt"

    model = load_yolo_model(args.weights)
    if model is None: return

    if os.path.exists(args.val_images) and os.path.exists(args.val_labels):
        tp, fp, fn, gt, preds, cm = evaluate_dataset(model, args.val_images, args.val_labels, class_names)
        print_metrics(tp, fp, fn, gt, preds, class_names, "Validation")
        plot_cm(cm, class_names, "Validation", "cm_validation_high_acc.png")

    if os.path.exists(args.test_images) and os.path.exists(args.test_labels):
        tp, fp, fn, gt, preds, cm = evaluate_dataset(model, args.test_images, args.test_labels, class_names)
        print_metrics(tp, fp, fn, gt, preds, class_names, "Test")
        plot_cm(cm, class_names, "Test", "cm_test_high_acc.png")

    print("\n" + "="*80)
    print("EVALUATION COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
