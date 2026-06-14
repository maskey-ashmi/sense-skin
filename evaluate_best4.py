
#!/usr/bin/env python3
"""
Evaluate best4.pt with confusion matrix
"""

import os
import sys
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

os.environ['YOLOv5_VERBOSE'] = 'False'


def load_yolo_model(weights_path):
    abs_path = os.path.abspath(weights_path)
    if not os.path.exists(abs_path):
        return None

    try:
        temp_posix = Path.__name__
        Path.__name__ = 'WindowsPath'
        orig_load = torch.load
        
        import functools
        torch.load = functools.partial(orig_load, weights_only=False)

        hub_dir = os.path.join(os.path.dirname(__file__), "yolov5")
        if os.path.isdir(hub_dir):
            model = torch.hub.load(hub_dir, "custom", path=abs_path, source="local", verbose=False, force_reload=True)
        else:
            model = torch.hub.load("ultralytics/yolov5", "custom", path=abs_path, verbose=False, force_reload=True)

        torch.load = orig_load
        Path.__name__ = temp_posix

        model.conf = 0.25
        model.iou = 0.45
        return model
    except Exception as e:
        print(f"Failed to load model {weights_path}: {e}")
        import traceback
        traceback.print_exc()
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
    cm = np.zeros((num_classes, num_classes), dtype=int)
    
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
                matched_gt.add(best_gt_idx)
                gt_cls = gt_boxes[best_gt_idx]['class_id']
                pred_cls = pred['class_id']
                if 0 <= gt_cls < num_classes and 0 <= pred_cls < num_classes:
                    cm[gt_cls][pred_cls] += 1
                    tp +=1
            else:
                fp +=1
                
        fn += len(gt_boxes) - len(matched_gt)
        
    return tp, fp, fn, cm


def plot_confusion_matrix(cm, class_names, save_path='confusion_matrix_best4.png'):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Confusion Matrix - best4.pt')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Confusion matrix saved to {save_path}")
    plt.close()


def plot_training_curves(exp_dir='runs/train/exp4'):
    """Plot training accuracy and loss curves from results.csv"""
    import pandas as pd
    results_csv = os.path.join(exp_dir, 'results.csv')
    if not os.path.exists(results_csv):
        print(f"results.csv not found in {exp_dir}")
        return
    
    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss curves
    axes[0, 0].plot(df['epoch'], df['train/box_loss'], label='Train Box Loss')
    axes[0, 0].plot(df['epoch'], df['val/box_loss'], label='Val Box Loss')
    axes[0, 0].set_title('Box Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    axes[0, 1].plot(df['epoch'], df['train/cls_loss'], label='Train Class Loss')
    axes[0, 1].plot(df['epoch'], df['val/cls_loss'], label='Val Class Loss')
    axes[0, 1].set_title('Class Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Metrics curves
    axes[1, 0].plot(df['epoch'], df['metrics/precision'], label='Precision')
    axes[1, 0].plot(df['epoch'], df['metrics/recall'], label='Recall')
    axes[1, 0].plot(df['epoch'], df['metrics/mAP_0.5'], label='mAP@0.5')
    axes[1, 0].set_title('Precision, Recall, mAP@0.5')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    axes[1, 1].plot(df['epoch'], df['metrics/mAP_0.5:0.95'], label='mAP@0.5:0.95')
    axes[1, 1].set_title('mAP@0.5:0.95')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    save_path = 'training_curves_best4.png'
    plt.savefig(save_path, dpi=150)
    print(f"Training curves saved to {save_path}")
    plt.close()


def main():
    class_names = ['blackheads', 'dark spot', 'nodules', 'papules', 'pustules', 'whiteheads']
    model_path = ".gitignore/models/best4.pt"
    test_images = "dataset/test/images"
    test_labels = "dataset/test/labels"
    
    print("="*80)
    print("EVALUATING best4.pt")
    print("="*80)
    
    # Evaluate model and get confusion matrix
    model = load_yolo_model(model_path)
    if model is not None:
        tp, fp, fn, cm = evaluate_dataset(model, test_images, test_labels, class_names)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = np.trace(cm) / np.sum(cm) if np.sum(cm) > 0 else 0
        
        print(f"\nbest4.pt Test Set Results:")
        print(f"  Precision: {precision*100:.2f}%")
        print(f"  Recall:    {recall*100:.2f}%")
        print(f"  F1 Score:  {f1*100:.2f}%")
        print(f"  Accuracy:  {accuracy*100:.2f}%")
        
        plot_confusion_matrix(cm, class_names)
    
    # Plot training curves
    print("\nPlotting training curves...")
    plot_training_curves('runs/train/exp4')
    
    print("\n" + "="*80)
    print("DONE!")
    print("="*80)

if __name__ == "__main__":
    main()
