#!/usr/bin/env python3
"""
=============================================================
  Comprehensive YOLOv8 Model Evaluator
  - Evaluates ALL trained YOLOv8 models on the test set
  - Generates mAP@0.5, mAP@0.5:0.95, Precision, Recall
  - Per-class breakdown
  - Confusion matrix for each model
  - Picks the BEST model by mAP@0.5
=============================================================
"""

import os
import sys
import shutil
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────────
#  CHECK DEPENDENCIES
# ──────────────────────────────────────────────
try:
    from ultralytics import YOLO
    import torch
except ImportError:
    print("[ERROR] ultralytics or torch not installed.")
    print("  Run: pip install ultralytics torch")
    sys.exit(1)

# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
DATA_YAML    = PROJECT_ROOT / "data.yaml"
OUTPUT_DIR   = PROJECT_ROOT / "evaluation_results"
OUTPUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES  = ['dark spot', 'papules', 'pustules', 'whiteheads']
COLORS       = ['#4E79A7', '#F28E2B', '#E15759', '#76B7B2', '#59A14F']

# All YOLOv8 models to evaluate
MODELS_TO_EVAL = [
    {
        "name": "YOLOv8s Initial\n(acne_yolov8s_4class)",
        "short": "v8s_initial",
        "path": PROJECT_ROOT / "runs/train/acne_yolov8s_4class/weights/best.pt",
    },
    {
        "name": "YOLOv8s Refined\n(acne_yolov8s_refinement)",
        "short": "v8s_refined",
        "path": PROJECT_ROOT / "runs/train/acne_yolov8s_refinement/weights/best.pt",
    },
    {
        "name": "YOLOv8s High-Res\n(acne_high_res_test)",
        "short": "v8s_highres",
        "path": PROJECT_ROOT / "runs/train/acne_high_res_test/weights/best.pt",
    },
    {
        "name": "YOLOv8s Saved\n(models/best_acne_yolov8s_4class)",
        "short": "v8s_saved",
        "path": PROJECT_ROOT / "models/best_acne_yolov8s_4class.pt",
    },
    {
        "name": "YOLOv8m\n(acne_yolov8m_4class)",
        "short": "v8m_4class",
        "path": PROJECT_ROOT / "runs/train/acne_yolov8m_4class/weights/best.pt",
    },
]

# ──────────────────────────────────────────────
#  HELPERS
# ──────────────────────────────────────────────
def get_device():
    if torch.cuda.is_available():
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
        return 0
    print("[CPU] No GPU detected — evaluation will be slower.")
    return 'cpu'


def run_validation(model_path: Path, device, output_subdir: Path):
    """Run YOLO validation and return metrics dict."""
    model = YOLO(str(model_path))
    output_subdir.mkdir(parents=True, exist_ok=True)

    results = model.val(
        data      = str(DATA_YAML),
        split     = 'test',        # evaluate on test split
        imgsz     = 640,
        device    = device,
        save_json = False,
        plots     = True,          # saves confusion matrix, P/R curves, etc.
        project   = str(output_subdir.parent),
        name      = output_subdir.name,
        exist_ok  = True,
        verbose   = False,
    )
    return results


def extract_metrics(results):
    """Pull the key numbers out of ultralytics ValidatorResults.
    Per-class arrays are padded with 0.0 to always have len == len(CLASS_NAMES)."""
    box = results.box
    n   = len(CLASS_NAMES)

    def pad(arr):
        lst = [float(v) for v in arr]
        # pad or trim to exactly n_classes
        return (lst + [0.0] * n)[:n]

    return {
        "mAP50":        float(box.map50),
        "mAP50_95":     float(box.map),
        "precision":    float(box.mp),
        "recall":       float(box.mr),
        "ap50_per_cls": pad(box.ap50),
        "p_per_cls":    pad(box.p),
        "r_per_cls":    pad(box.r),
    }


# ──────────────────────────────────────────────
#  PLOTTING HELPERS
# ──────────────────────────────────────────────
def plot_comparison_bar(all_results, metric_key, metric_label, out_path):
    names  = [r["name"].replace('\n', ' ') for r in all_results]
    values = [r["metrics"][metric_key] * 100 for r in all_results]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, values, color=COLORS[:len(names)], edgecolor='black', linewidth=0.7)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_ylim(0, 100)
    ax.set_ylabel(f'{metric_label} (%)', fontsize=13)
    ax.set_title(f'YOLOv8 Model Comparison — {metric_label}', fontsize=15, fontweight='bold')
    ax.tick_params(axis='x', labelsize=10)
    ax.axhline(y=50, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.grid(axis='y', alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  [Saved] {out_path.name}")


def plot_per_class_metrics(all_results, out_path):
    n_models  = len(all_results)
    n_classes = len(CLASS_NAMES)
    x         = np.arange(n_classes)
    width     = 0.8 / n_models

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax_idx, (metric_key, title) in enumerate([
        ("ap50_per_cls", "AP@0.5 per Class (%)"),
        ("p_per_cls",    "Precision per Class (%)"),
        ("r_per_cls",    "Recall per Class (%)")
    ]):
        ax = axes[ax_idx]
        for m_idx, result in enumerate(all_results):
            vals = [v * 100 for v in result["metrics"][metric_key]]
            offset = (m_idx - n_models/2 + 0.5) * width
            bars = ax.bar(x + offset, vals, width, label=result["name"].replace('\n',' '),
                          color=COLORS[m_idx], edgecolor='black', linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES, rotation=15, fontsize=10)
        ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.35)
        if ax_idx == 0:
            ax.legend(fontsize=8, loc='upper right')

    fig.suptitle('Per-Class Metrics — All YOLOv8 Models', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  [Saved] {out_path.name}")


def plot_radar(all_results, out_path):
    """Spider / radar chart for quick multi-metric comparison."""
    metrics_labels = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']
    metric_keys    = ['mAP50', 'mAP50_95', 'precision', 'recall']

    angles = np.linspace(0, 2 * np.pi, len(metrics_labels), endpoint=False).tolist()
    angles += angles[:1]  # close polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for idx, result in enumerate(all_results):
        m = result["metrics"]
        vals = [m[k] for k in metric_keys]
        vals += vals[:1]
        ax.plot(angles, vals, color=COLORS[idx], linewidth=2, linestyle='solid',
                label=result["name"].replace('\n', ' '))
        ax.fill(angles, vals, color=COLORS[idx], alpha=0.15)

    ax.set_thetagrids(np.degrees(angles[:-1]), metrics_labels, fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['20%','40%','60%','80%','100%'], fontsize=8)
    ax.set_title('Model Comparison — Radar Chart', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  [Saved] {out_path.name}")


def copy_confusion_matrix(val_output_dir: Path, dest_path: Path, model_short: str):
    """Copy the confusion matrix YOLO generated during validation."""
    for candidate in [
        val_output_dir / "confusion_matrix_normalized.png",
        val_output_dir / "confusion_matrix.png",
    ]:
        if candidate.exists():
            shutil.copy(candidate, dest_path)
            print(f"  [CM] confusion matrix saved → {dest_path.name}")
            return
    print(f"  [WARNING] No confusion matrix found in {val_output_dir}")


def save_summary_csv(all_results, out_path):
    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "mAP@0.5(%)", "mAP@0.5:0.95(%)",
                         "Precision(%)", "Recall(%)",
                         *[f"AP50_{c}(%)" for c in CLASS_NAMES]])
        for r in all_results:
            m = r["metrics"]
            writer.writerow([
                r["name"].replace('\n',' '),
                f"{m['mAP50']*100:.2f}",
                f"{m['mAP50_95']*100:.2f}",
                f"{m['precision']*100:.2f}",
                f"{m['recall']*100:.2f}",
                *[f"{v*100:.2f}" for v in m["ap50_per_cls"]],
            ])
    print(f"  [CSV] Summary saved → {out_path.name}")


def print_summary_table(all_results):
    print("\n" + "="*85)
    print("  FULL EVALUATION SUMMARY — YOLOv8 Models on TEST SET")
    print("="*85)
    header = f"{'Model':<35} | {'mAP@0.5':>8} | {'mAP@0.5:95':>10} | {'Precision':>9} | {'Recall':>7}"
    print(header)
    print("-"*85)
    for r in all_results:
        m = r["metrics"]
        name = r["name"].replace('\n', ' ')
        print(f"{name:<35} | {m['mAP50']*100:>7.2f}% | {m['mAP50_95']*100:>9.2f}% "
              f"| {m['precision']*100:>8.2f}% | {m['recall']*100:>6.2f}%")
    print("-"*85)

    best = max(all_results, key=lambda x: x["metrics"]["mAP50"])
    bm   = best["metrics"]
    print(f"\n🏆 BEST MODEL: {best['name'].replace(chr(10),' ')}")
    print(f"   Path       : {best['path']}")
    print(f"   mAP@0.5    : {bm['mAP50']*100:.2f}%")
    print(f"   mAP@0.5:95 : {bm['mAP50_95']*100:.2f}%")
    print(f"   Precision   : {bm['precision']*100:.2f}%")
    print(f"   Recall      : {bm['recall']*100:.2f}%")
    print("\n  Per-class AP@0.5 for best model:")
    for cls, ap in zip(CLASS_NAMES, bm["ap50_per_cls"]):
        bar = '█' * int(ap * 30)
        print(f"   {cls:<12}: {ap*100:5.2f}%  {bar}")
    print("="*85)


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  YOLOv8 MODEL EVALUATION SUITE")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    if not DATA_YAML.exists():
        print(f"[ERROR] data.yaml not found at {DATA_YAML}")
        sys.exit(1)

    device = get_device()
    all_results = []

    for cfg in MODELS_TO_EVAL:
        model_path = cfg["path"]
        if not model_path.exists():
            print(f"\n[SKIP] Model not found: {model_path}")
            continue

        print(f"\n{'─'*60}")
        print(f"[EVAL] {cfg['name'].replace(chr(10), ' ')}")
        print(f"       {model_path}")
        print(f"{'─'*60}")

        val_output = OUTPUT_DIR / f"val_{cfg['short']}"

        try:
            results = run_validation(model_path, device, val_output)
            metrics = extract_metrics(results)
        except Exception as e:
            print(f"[ERROR] Failed to evaluate {cfg['short']}: {e}")
            import traceback; traceback.print_exc()
            continue

        print(f"  mAP@0.5      : {metrics['mAP50']*100:.2f}%")
        print(f"  mAP@0.5:0.95 : {metrics['mAP50_95']*100:.2f}%")
        print(f"  Precision    : {metrics['precision']*100:.2f}%")
        print(f"  Recall       : {metrics['recall']*100:.2f}%")
        for i, cls in enumerate(CLASS_NAMES):
            ap = metrics['ap50_per_cls'][i]
            p  = metrics['p_per_cls'][i]
            r  = metrics['r_per_cls'][i]
            print(f"    {cls:<12}: AP50={ap*100:.2f}%  P={p*100:.2f}%  R={r*100:.2f}%")

        # Copy confusion matrix
        copy_confusion_matrix(
            val_output,
            OUTPUT_DIR / f"confusion_matrix_{cfg['short']}.png",
            cfg['short']
        )

        all_results.append({
            "name":    cfg["name"],
            "short":   cfg["short"],
            "path":    str(model_path),
            "metrics": metrics,
        })

    if not all_results:
        print("\n[ERROR] No models could be evaluated. Check model paths.")
        sys.exit(1)

    # ── Generate comparison plots ──
    print(f"\n{'─'*60}")
    print("  Generating comparison charts …")
    print(f"{'─'*60}")

    plot_comparison_bar(all_results, "mAP50",     "mAP@0.5",       OUTPUT_DIR / "compare_mAP50.png")
    plot_comparison_bar(all_results, "mAP50_95",  "mAP@0.5:0.95",  OUTPUT_DIR / "compare_mAP50_95.png")
    plot_comparison_bar(all_results, "precision",  "Precision",     OUTPUT_DIR / "compare_precision.png")
    plot_comparison_bar(all_results, "recall",     "Recall",        OUTPUT_DIR / "compare_recall.png")
    plot_per_class_metrics(all_results, OUTPUT_DIR / "per_class_metrics.png")
    plot_radar(all_results, OUTPUT_DIR / "radar_comparison.png")
    save_summary_csv(all_results, OUTPUT_DIR / "evaluation_summary.csv")

    # ── Print final table ──
    print_summary_table(all_results)

    print(f"\n[DONE] All outputs saved to: {OUTPUT_DIR}")
    print(f"  Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


if __name__ == "__main__":
    main()
