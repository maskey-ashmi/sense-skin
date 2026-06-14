
#!/usr/bin/env python3
"""
Complete Evaluation Script
Evaluates YOLO model on both test and validation sets
Generates:
- Per-class precision/recall/F1
- mAP
- Confusion matrix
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
            model = torch.hub.load(hub_dir, "custom", path=abs_path,
                                   source="local", verbose=False)
        else:
            model = torch.hub.load("ultralytics/yolov5", "custom",
                                   path=abs_path, verbose=False)

        torch.load = orig_load
        pathlib.PosixPath = temp_posix

        model.conf = 0.25
        model.iou = 0.45
        print(f"[OK] Loaded model: {abs_path}")
        return model
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return None


def parse_label_file(label_path, img_width, img_height):
    """Parse YOLO label file"""
    boxes = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    x_center = float(parts[1]) * img_width
                    y_center = float(parts[2]) * img_height
                    width = float(parts[3]) * img_width
                    height = float(parts[4]) * img_height
                    x1 = x_center - width / 2
                    y1 = y_center - height / 2
                    x2 = x_center + width / 2
                    y2 = y_center + height / 2
                    boxes.append({
                        'class_id': cls_id,
                        'bbox': [x1, y1, x2, y2]
                    })
    return boxes


def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def evaluate_dataset(model, images_dir, labels_dir, class_names, iou_threshold=0.5, conf_threshold=0.25):
    """Evaluate model on a dataset"""
    num_classes = len(class_names)
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    all_gt = defaultdict(int)
    all_preds = defaultdict(int)
    confusion_matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=int)

    image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
    print(f"\nEvaluating {len(image_files)} images...")

    for img_file in image_files:
        img_path = os.path.join(images_dir, img_file)
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(labels_dir, label_file)

        img = cv2.imread(img_path)
        if img is None:
            continue
        img_height, img_width = img.shape[:2]

        gt_boxes = parse_label_file(label_path, img_width, img_height)
        for gt in gt_boxes:
            all_gt[gt['class_id']] += 1

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = model(img_rgb)
        pred_boxes = []
        for det in results.xyxy[0].cpu().numpy():
            x1, y1, x2, y2, conf, cls = det
            if conf >= conf_threshold:
                cls = int(cls)
                pred_boxes.append({
                    'class_id': cls,
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf
                })
                all_preds[cls] += 1

        matched_gt = set()
        matched_pred = set()

        for pred_idx, pred in enumerate(pred_boxes):
            best_iou = 0
            best_gt_idx = -1
            for gt_idx, gt in enumerate(gt_boxes):
                if gt_idx in matched_gt:
                    continue
                if gt['class_id'] != pred['class_id']:
                    continue
                iou = compute_iou(pred['bbox'], gt['bbox'])
                if iou > best_iou and iou >= iou_threshold:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_gt_idx != -1:
                tp[pred['class_id']] += 1
                matched_gt.add(best_gt_idx)
                matched_pred.add(pred_idx)
                confusion_matrix[gt_boxes[best_gt_idx]['class_id']][pred['class_id']] += 1
            else:
                fp[pred['class_id']] += 1
                confusion_matrix[num_classes][pred['class_id']] += 1

        for gt_idx, gt in enumerate(gt_boxes):
            if gt_idx not in matched_gt:
                fn[gt['class_id']] += 1
                confusion_matrix[gt['class_id']][num_classes] += 1

    return tp, fp, fn, all_gt, all_preds, confusion_matrix


def print_metrics(tp, fp, fn, all_gt, all_preds, class_names, dataset_name):
    """Print evaluation metrics"""
    print("\n" + "="*80)
    print(f"{dataset_name.upper()} DATASET RESULTS")
    print("="*80)

    num_classes = len(class_names)
    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())

    if total_tp + total_fp == 0:
        overall_precision = 0
    else:
        overall_precision = total_tp / (total_tp + total_fp)

    if total_tp + total_fn == 0:
        overall_recall = 0
    else:
        overall_recall = total_tp / (total_tp + total_fn)

    if overall_precision + overall_recall == 0:
        overall_f1 = 0
    else:
        overall_f1 = 2 * (overall_precision * overall_recall) / (overall_precision + overall_recall)

    print(f"\nOVERALL METRICS:")
    print(f"  Precision: {overall_precision:.4f} ({overall_precision*100:.2f}%)")
    print(f"  Recall:    {overall_recall:.4f} ({overall_recall*100:.2f}%)")
    print(f"  F1 Score:  {overall_f1:.4f} ({overall_f1*100:.2f}%)")

    print(f"\nPER-CLASS METRICS:")
    print(f"{'Class':<15} {'Precision':<10} {'Recall':<10} {'F1':<10} {'GT':<8} {'Pred':<8}")
    print("-"*70)

    for cls_id in range(num_classes):
        class_name = class_names[cls_id]
        tp_cls = tp.get(cls_id, 0)
        fp_cls = fp.get(cls_id, 0)
        fn_cls = fn.get(cls_id, 0)
        gt_cls = all_gt.get(cls_id, 0)
        pred_cls = all_preds.get(cls_id, 0)

        if tp_cls + fp_cls == 0:
            precision = 0
        else:
            precision = tp_cls / (tp_cls + fp_cls)

        if tp_cls + fn_cls == 0:
            recall = 0
        else:
            recall = tp_cls / (tp_cls + fn_cls)

        if precision + recall == 0:
            f1 = 0
        else:
            f1 = 2 * (precision * recall) / (precision + recall)

        print(f"{class_name:<15} {precision*100:<10.2f} {recall*100:<10.2f} {f1*100:<10.2f} {gt_cls:<8} {pred_cls:<8}")

    return overall_precision, overall_recall, overall_f1


def plot_confusion_matrix(confusion_matrix, class_names, dataset_name, save_path):
    """Plot and save confusion matrix"""
    num_classes = len(class_names)
    labels = class_names + ['FP']

    plt.figure(figsize=(12, 10))
    sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title(f'Confusion Matrix - {dataset_name} Dataset')
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n[OK] Confusion matrix saved to: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Complete YOLO Model Evaluation")
    parser.add_argument("--weights", type=str, default=".gitignore/models/best3.pt",
                       help="Path to model weights")
    parser.add_argument("--test-images", type=str, default=".gitignore/test/images",
                       help="Test images directory")
    parser.add_argument("--test-labels", type=str, default=".gitignore/test/labels",
                       help="Test labels directory")
    parser.add_argument("--val-images", type=str, default=".gitignore/valid/images",
                       help="Validation images directory")
    parser.add_argument("--val-labels", type=str, default=".gitignore/valid/labels",
                       help="Validation labels directory")

    args = parser.parse_args()

    class_names = ['blackheads', 'dark spot', 'nodules', 'papules', 'pustules', 'whiteheads']

    print("="*80)
    print("COMPLETE YOLO MODEL EVALUATION")
    print("="*80)
    print(f"Model: {args.weights}")

    model = load_yolo_model(args.weights)
    if model is None:
        return

    if os.path.exists(args.val_images) and os.path.exists(args.val_labels):
        print("\n" + "-"*80)
        print("EVALUATING VALIDATION DATASET")
        print("-"*80)
        tp_val, fp_val, fn_val, all_gt_val, all_preds_val, cm_val = evaluate_dataset(
            model, args.val_images, args.val_labels, class_names
        )
        print_metrics(tp_val, fp_val, fn_val, all_gt_val, all_preds_val, class_names, "Validation")
        plot_confusion_matrix(cm_val, class_names, "Validation", "confusion_matrix_validation.png")

    if os.path.exists(args.test_images) and os.path.exists(args.test_labels):
        print("\n" + "-"*80)
        print("EVALUATING TEST DATASET")
        print("-"*80)
        tp_test, fp_test, fn_test, all_gt_test, all_preds_test, cm_test = evaluate_dataset(
            model, args.test_images, args.test_labels, class_names
        )
        print_metrics(tp_test, fp_test, fn_test, all_gt_test, all_preds_test, class_names, "Test")
        plot_confusion_matrix(cm_test, class_names, "Test", "confusion_matrix_test.png")

    print("\n" + "="*80)
    print("EVALUATION COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
