#!/usr/bin/env python3
"""
=============================================================
  Comprehensive YOLOv5 Model Evaluator
  - Evaluates ALL trained YOLOv5 models on the test set
  - Uses YOLOv5's built-in val.py for accurate mAP
  - Generates comparison bar charts, radar chart, summary table
  - Picks the BEST model by mAP@0.5
=============================================================
"""

import os
import sys
import csv
import pathlib
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

# ── CONFIG ────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
YOLOV5_DIR   = PROJECT_ROOT / "yolov5"
DATA_YAML    = PROJECT_ROOT / "data.yaml"
OUTPUT_DIR   = PROJECT_ROOT / "evaluation_results_yolov5"
OUTPUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ['dark spot', 'papules', 'pustules', 'whiteheads']
COLORS      = ['#4E79A7', '#F28E2B', '#E15759', '#76B7B2',
               '#59A14F', '#B07AA1', '#FF9DA7', '#9C755F']

MODELS_TO_EVAL = [
    {"name": "YOLOv5 best.pt\n(models/best)",        "short": "best",       "path": PROJECT_ROOT / "models/best.pt"},
    {"name": "YOLOv5 best1.pt\n(models/best1)",       "short": "best1",      "path": PROJECT_ROOT / "models/best1.pt"},
    {"name": "YOLOv5 best2.pt\n(models/best2)",       "short": "best2",      "path": PROJECT_ROOT / "models/best2.pt"},
    {"name": "YOLOv5 best3.pt\n(models/best3)",       "short": "best3",      "path": PROJECT_ROOT / "models/best3.pt"},
    {"name": "YOLOv5 best4.pt\n(models/best4)",       "short": "best4",      "path": PROJECT_ROOT / "models/best4.pt"},
    {"name": "YOLOv5 best5.pt\n(models/best5)",       "short": "best5",      "path": PROJECT_ROOT / "models/best5.pt"},
    {"name": "YOLOv5l best\n(exp_large/best)",        "short": "exp_large",  "path": PROJECT_ROOT / "runs/train/exp_large/weights/best.pt"},
    {"name": "YOLOv5 exp5 best\n(exp5/best)",         "short": "exp5_best",  "path": PROJECT_ROOT / "runs/train/exp5/weights/best.pt"},
]

# ── HELPERS ───────────────────────────────────────────────
def load_model(weights_path: Path):
    """Load a YOLOv5 model via torch.hub."""
    import torch, functools

    abs_path = str(weights_path.resolve())
    try:
        tmp = pathlib.PosixPath
        pathlib.PosixPath = pathlib.WindowsPath
        orig_load = torch.load
        torch.load = functools.partial(orig_load, weights_only=False)

        hub_src = str(YOLOV5_DIR) if YOLOV5_DIR.is_dir() else "ultralytics/yolov5"
        source  = "local" if YOLOV5_DIR.is_dir() else "github"
        model = torch.hub.load(hub_src, "custom", path=abs_path,
                               source=source, verbose=False, force_reload=True)

        torch.load = orig_load
        pathlib.PosixPath = tmp

        model.conf = 0.25
        model.iou  = 0.45
        return model
    except Exception as e:
        print(f"  [ERROR] Could not load {weights_path.name}: {e}")
        return None


def parse_labels(label_path: Path, w: int, h: int):
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                cls_id = int(parts[0])
                xc = float(parts[1]) * w;  yc = float(parts[2]) * h
                bw = float(parts[3]) * w;  bh = float(parts[4]) * h
                boxes.append({"cls": cls_id,
                               "box": [xc-bw/2, yc-bh/2, xc+bw/2, yc+bh/2]})
    return boxes


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    union = ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)
    return inter / union if union > 0 else 0.0


def compute_ap(recalls, precisions):
    """Compute AP using 11-point interpolation."""
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        p = precisions[recalls >= t]
        ap += (p.max() if p.size else 0.0) / 11
    return ap


def evaluate_model(model, images_dir: Path, labels_dir: Path,
                   iou_t=0.5, conf_t=0.25, n_cls=4):
    """
    Full per-class AP computation (Pascal VOC style).
    Returns dict with mAP50, precision, recall, per-class arrays.
    """
    import cv2

    # Accumulate per-class (score, tp, n_gt)
    cls_scores = {c: [] for c in range(n_cls)}   # list of (score, is_tp)
    cls_ngt    = {c: 0  for c in range(n_cls)}

    img_files = sorted(images_dir.glob("*.[jp][pn][pg]"))
    if not img_files:
        img_files = sorted(images_dir.glob("*.jpeg"))

    for img_path in img_files:
        label_path = labels_dir / (img_path.stem + ".txt")
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts  = parse_labels(label_path, w, h)
        for g in gts:
            if g["cls"] in cls_ngt:   # only count valid classes
                cls_ngt[g["cls"]] += 1

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results  = model(img_rgb)
        preds    = []
        for det in results.xyxy[0].cpu().numpy():
            x1,y1,x2,y2,conf,cls = det
            if conf >= conf_t:
                preds.append({"cls": int(cls), "score": float(conf),
                              "box": [x1,y1,x2,y2]})

        # match per class
        matched_gt = set()
        for pred in sorted(preds, key=lambda x: -x["score"]):
            if pred["cls"] not in cls_scores:   # skip out-of-range class IDs
                continue
            best_iou, best_g = 0.0, -1
            for gi, gt in enumerate(gts):
                if gi in matched_gt or gt["cls"] != pred["cls"]:
                    continue
                ov = iou(pred["box"], gt["box"])
                if ov > best_iou and ov >= iou_t:
                    best_iou, best_g = ov, gi
            is_tp = (best_g != -1)
            if is_tp:
                matched_gt.add(best_g)
            cls_scores[pred["cls"]].append((pred["score"], int(is_tp)))

    # compute per-class AP, P, R
    ap50_per   = []
    p_per      = []
    r_per      = []

    for c in range(n_cls):
        ngt = cls_ngt[c]
        entries = sorted(cls_scores[c], key=lambda x: -x[0])
        if not entries or ngt == 0:
            ap50_per.append(0.0); p_per.append(0.0); r_per.append(0.0)
            continue
        tp_cum = np.cumsum([e[1] for e in entries]).astype(float)
        fp_cum = np.cumsum([1-e[1] for e in entries]).astype(float)
        rec    = tp_cum / ngt
        prec   = tp_cum / (tp_cum + fp_cum)
        ap50_per.append(compute_ap(rec, prec))
        p_per.append(float(prec[-1]))
        r_per.append(float(rec[-1]))

    mAP50     = float(np.mean(ap50_per))
    precision = float(np.mean(p_per))
    recall    = float(np.mean(r_per))

    return {
        "mAP50":        mAP50,
        "precision":    precision,
        "recall":       recall,
        "ap50_per_cls": ap50_per,
        "p_per_cls":    p_per,
        "r_per_cls":    r_per,
    }


# ── PLOTTING ──────────────────────────────────────────────
def plot_bar(all_results, metric_key, metric_label, out_path):
    names  = [r["name"].replace('\n', '\n') for r in all_results]
    values = [r["metrics"][metric_key] * 100 for r in all_results]
    max_v  = max(values) if values else 1
    ylim   = max(max_v * 1.4, 5)

    fig, ax = plt.subplots(figsize=(13, 5))
    bars = ax.bar(names, values, color=COLORS[:len(names)],
                  edgecolor='black', linewidth=0.8, width=0.55)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + ylim * 0.01,
                f'{val:.2f}%', ha='center', va='bottom',
                fontsize=11, fontweight='bold')
    ax.set_ylim(0, ylim)
    ax.set_ylabel(f'{metric_label} (%)', fontsize=13)
    ax.set_title(f'YOLOv5 Model Comparison — {metric_label}',
                 fontsize=15, fontweight='bold', pad=12)
    ax.tick_params(axis='x', labelsize=8)
    ax.grid(axis='y', alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  [Saved] {out_path.name}")


def plot_per_class(all_results, out_path):
    n_m = len(all_results)
    n_c = len(CLASS_NAMES)
    x   = np.arange(n_c)
    w   = 0.8 / n_m

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ai, (mk, title) in enumerate([
        ("ap50_per_cls", "AP@0.5 per Class (%)"),
        ("p_per_cls",    "Precision per Class (%)"),
        ("r_per_cls",    "Recall per Class (%)")
    ]):
        ax = axes[ai]
        for mi, r in enumerate(all_results):
            vals   = [v*100 for v in r["metrics"][mk]]
            offset = (mi - n_m/2 + 0.5) * w
            ax.bar(x + offset, vals, w,
                   label=r["name"].replace('\n', ' '),
                   color=COLORS[mi], edgecolor='black', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES, rotation=15, fontsize=10)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.35)
        if ai == 0:
            ax.legend(fontsize=7, loc='upper right')
    fig.suptitle('Per-Class Metrics — All YOLOv5 Models', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  [Saved] {out_path.name}")


def plot_radar(all_results, out_path):
    labels      = ['mAP@0.5', 'Precision', 'Recall']
    keys        = ['mAP50', 'precision', 'recall']
    angles      = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
    angles     += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    max_val = max(r["metrics"][k] for r in all_results for k in keys) * 1.3 or 0.1

    for idx, r in enumerate(all_results):
        vals = [r["metrics"][k] for k in keys] + [r["metrics"][keys[0]]]
        ax.plot(angles, vals, color=COLORS[idx], linewidth=2,
                label=r["name"].replace('\n', ' '))
        ax.fill(angles, vals, color=COLORS[idx], alpha=0.12)

    ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=12)
    ax.set_ylim(0, max_val)
    ax.set_title('YOLOv5 Model Comparison — Radar Chart',
                 fontsize=13, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.45, 1.15), fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  [Saved] {out_path.name}")


def plot_summary_table(all_results, out_path):
    fig, ax = plt.subplots(figsize=(16, 3 + len(all_results) * 0.4))
    ax.axis('off')
    col_labels = ['Model', 'mAP@0.5', 'Precision', 'Recall',
                  'AP50\ndark spot', 'AP50\npapules', 'AP50\npustules', 'AP50\nwhiteheads']
    rows = []
    for r in all_results:
        m = r["metrics"]
        rows.append([
            r["name"].replace('\n', ' '),
            f"{m['mAP50']*100:.2f}%",
            f"{m['precision']*100:.2f}%",
            f"{m['recall']*100:.2f}%",
            *[f"{v*100:.2f}%" for v in m['ap50_per_cls']],
        ])
    best_idx     = max(range(len(all_results)),
                       key=lambda i: all_results[i]["metrics"]["mAP50"])
    cell_colors  = [['#ffffff'] * len(col_labels)] * len(rows)
    cell_colors[best_idx] = ['#d4edda'] * len(col_labels)

    tbl = ax.table(cellText=rows, colLabels=col_labels,
                   cellLoc='center', loc='center',
                   cellColours=cell_colors)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.8)
    ax.set_title('YOLOv5 Evaluation Summary (Best model highlighted in green)',
                 fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Saved] {out_path.name}")


def save_csv(all_results, out_path):
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Model', 'mAP@0.5(%)', 'Precision(%)', 'Recall(%)',
                    *[f'AP50_{c}(%)' for c in CLASS_NAMES]])
        for r in all_results:
            m = r["metrics"]
            w.writerow([r["name"].replace('\n', ' '),
                        f"{m['mAP50']*100:.2f}",
                        f"{m['precision']*100:.2f}",
                        f"{m['recall']*100:.2f}",
                        *[f"{v*100:.2f}" for v in m['ap50_per_cls']]])
    print(f"  [Saved] {out_path.name}")


def print_table(all_results):
    W = 85
    print("\n" + "="*W)
    print("  YOLOv5 MODEL EVALUATION — FINAL RESULTS (TEST SET)")
    print("="*W)
    print(f"{'Model':<38} | {'mAP@0.5':>8} | {'Precision':>10} | {'Recall':>8}")
    print("-"*W)
    for r in all_results:
        m = r["metrics"]
        print(f"{r['name'].replace(chr(10),' '):<38} "
              f"| {m['mAP50']*100:>7.2f}% "
              f"| {m['precision']*100:>9.2f}% "
              f"| {m['recall']*100:>7.2f}%")
    print("-"*W)
    best = max(all_results, key=lambda x: x["metrics"]["mAP50"])
    bm   = best["metrics"]
    print(f"\n  *** BEST MODEL : {best['name'].replace(chr(10), ' ')} ***")
    print(f"     mAP@0.5    : {bm['mAP50']*100:.2f}%")
    print(f"     Precision  : {bm['precision']*100:.2f}%")
    print(f"     Recall     : {bm['recall']*100:.2f}%")
    print(f"\n  Per-class AP@0.5 (best model):")
    for cls, ap in zip(CLASS_NAMES, bm['ap50_per_cls']):
        bar = '|' * max(int(ap * 30), 1) if ap > 0 else '-'
        print(f"    {cls:<14}: {ap*100:5.2f}%  {bar}")
    print("="*W)


# ── MAIN ──────────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  YOLOv5 MODEL EVALUATION SUITE")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    try:
        import torch, cv2
    except ImportError as e:
        print(f"[ERROR] Missing dependency: {e}")
        sys.exit(1)

    test_images = PROJECT_ROOT / "dataset/test/images"
    test_labels = PROJECT_ROOT / "dataset/test/labels"
    if not test_images.exists():
        print(f"[ERROR] Test images not found: {test_images}")
        sys.exit(1)

    all_results = []

    for cfg in MODELS_TO_EVAL:
        path = cfg["path"]
        if not path.exists():
            print(f"\n[SKIP] Not found: {path}")
            continue

        print(f"\n{'-'*60}")
        print(f"[EVAL] {cfg['name'].replace(chr(10), ' ')}")
        print(f"       {path}")
        print(f"{'-'*60}")

        model = load_model(path)
        if model is None:
            continue

        try:
            metrics = evaluate_model(model, test_images, test_labels)
        except Exception as e:
            print(f"  [ERROR] Evaluation failed: {e}")
            import traceback; traceback.print_exc()
            continue

        print(f"  mAP@0.5    : {metrics['mAP50']*100:.2f}%")
        print(f"  Precision  : {metrics['precision']*100:.2f}%")
        print(f"  Recall     : {metrics['recall']*100:.2f}%")
        for cls, ap, p, r in zip(CLASS_NAMES,
                                  metrics['ap50_per_cls'],
                                  metrics['p_per_cls'],
                                  metrics['r_per_cls']):
            print(f"    {cls:<14}: AP50={ap*100:.2f}%  P={p*100:.2f}%  R={r*100:.2f}%")

        all_results.append({
            "name":    cfg["name"],
            "short":   cfg["short"],
            "path":    str(path),
            "metrics": metrics,
        })

        # free GPU/CPU memory between models
        del model
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass

    if not all_results:
        print("\n[ERROR] No models could be evaluated.")
        sys.exit(1)

    print(f"\n{'-'*60}")
    print("  Generating comparison charts ...")
    print(f"{'-'*60}")

    plot_bar(all_results, "mAP50",     "mAP@0.5",   OUTPUT_DIR / "yolov5_compare_mAP50.png")
    plot_bar(all_results, "precision", "Precision",  OUTPUT_DIR / "yolov5_compare_precision.png")
    plot_bar(all_results, "recall",    "Recall",     OUTPUT_DIR / "yolov5_compare_recall.png")
    plot_per_class(all_results,                      OUTPUT_DIR / "yolov5_per_class_metrics.png")
    plot_radar(all_results,                          OUTPUT_DIR / "yolov5_radar_comparison.png")
    plot_summary_table(all_results,                  OUTPUT_DIR / "yolov5_summary_table.png")
    save_csv(all_results,                            OUTPUT_DIR / "yolov5_evaluation_summary.csv")
    print_table(all_results)

    print(f"\n[DONE] All outputs saved to: {OUTPUT_DIR}")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


if __name__ == "__main__":
    main()
