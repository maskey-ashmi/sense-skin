#!/usr/bin/env python3
"""
Quick plot-only script using pre-computed metrics from the evaluation run.
Run this after evaluate_yolov8_all.py has already completed.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import csv

OUTPUT_DIR  = Path(__file__).parent / "evaluation_results"
OUTPUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ['dark spot', 'papules', 'pustules', 'whiteheads']
COLORS      = ['#4E79A7', '#F28E2B', '#E15759', '#76B7B2']

# ── Paste your results here ──
# (mAP50, mAP50_95, precision, recall, ap50_dark, ap50_papules, ap50_pustules, ap50_whiteheads,
#  p_dark, p_papules, p_pustules, p_whiteheads, r_dark, r_papules, r_pustules, r_whiteheads)
ALL_RESULTS = [
    {
        "name":  "YOLOv8s Initial\n(acne_yolov8s_4class)",
        "short": "v8s_initial",
        "metrics": {
            "mAP50":        0.0133,
            "mAP50_95":     0.00491,
            "precision":    0.0216,
            "recall":       0.0980,
            "ap50_per_cls": [0.0218, 0.0047, 0.0,    0.0],
            "p_per_cls":    [0.0308, 0.0123, 0.0,    0.0],
            "r_per_cls":    [0.1405, 0.0556, 0.0,    0.0],
        },
    },
    {
        "name":  "YOLOv8s Refined\n(acne_yolov8s_refinement)",
        "short": "v8s_refined",
        "metrics": {
            "mAP50":        0.00973,
            "mAP50_95":     0.00297,
            "precision":    0.0262,
            "recall":       0.0722,
            "ap50_per_cls": [0.0166, 0.0029, 0.0,    0.0],
            "p_per_cls":    [0.0396, 0.0128, 0.0,    0.0],
            "r_per_cls":    [0.1027, 0.0417, 0.0,    0.0],
        },
    },
    {
        "name":  "YOLOv8s High-Res\n(acne_high_res_test)",
        "short": "v8s_highres",
        "metrics": {
            "mAP50":        0.0111,
            "mAP50_95":     0.00324,
            "precision":    0.0371,
            "recall":       0.0664,
            "ap50_per_cls": [0.0193, 0.0029, 0.0,    0.0],
            "p_per_cls":    [0.0661, 0.0080, 0.0,    0.0],
            "r_per_cls":    [0.1189, 0.0139, 0.0,    0.0],
        },
    },
    {
        "name":  "YOLOv8s Saved\n(models/best_acne_yolov8s_4class)",
        "short": "v8s_saved",
        "metrics": {
            "mAP50":        0.0111,
            "mAP50_95":     0.00324,
            "precision":    0.0371,
            "recall":       0.0664,
            "ap50_per_cls": [0.0193, 0.0029, 0.0,    0.0],
            "p_per_cls":    [0.0661, 0.0080, 0.0,    0.0],
            "r_per_cls":    [0.1189, 0.0139, 0.0,    0.0],
        },
    },
]


# ──────────────────────────────────────────────
def plot_comparison_bar(all_results, metric_key, metric_label, out_path, max_y=None):
    names  = [r["name"].replace('\n', '\n') for r in all_results]
    values = [r["metrics"][metric_key] * 100 for r in all_results]
    max_v  = max(values) if values else 1
    ylim   = max_y or max(max_v * 1.4, 5)

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(names, values, color=COLORS[:len(names)], edgecolor='black', linewidth=0.8, width=0.55)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + ylim*0.01,
                f'{val:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_ylim(0, ylim)
    ax.set_ylabel(f'{metric_label} (%)', fontsize=13)
    ax.set_title(f'YOLOv8 Model Comparison — {metric_label}', fontsize=15, fontweight='bold', pad=12)
    ax.tick_params(axis='x', labelsize=9)
    ax.grid(axis='y', alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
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
            vals   = [v * 100 for v in result["metrics"][metric_key]]
            offset = (m_idx - n_models / 2 + 0.5) * width
            ax.bar(x + offset, vals, width,
                   label=result["name"].replace('\n', ' '),
                   color=COLORS[m_idx], edgecolor='black', linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES, rotation=15, fontsize=10)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.35)
        if ax_idx == 0:
            ax.legend(fontsize=8)

    fig.suptitle('Per-Class Metrics — All YOLOv8 Models', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    print(f"  [Saved] {out_path.name}")


def plot_radar(all_results, out_path):
    metrics_labels = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']
    metric_keys    = ['mAP50', 'mAP50_95', 'precision', 'recall']
    angles = np.linspace(0, 2 * np.pi, len(metrics_labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    max_val = max(r["metrics"][k] for r in all_results for k in metric_keys) * 1.3 or 0.1

    for idx, result in enumerate(all_results):
        m    = result["metrics"]
        vals = [m[k] for k in metric_keys] + [m[metric_keys[0]]]
        ax.plot(angles, vals, color=COLORS[idx], linewidth=2,
                label=result["name"].replace('\n', ' '))
        ax.fill(angles, vals, color=COLORS[idx], alpha=0.15)

    ax.set_thetagrids(np.degrees(angles[:-1]), metrics_labels, fontsize=12)
    ax.set_ylim(0, max_val)
    ax.set_title('Model Comparison — Radar Chart', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.4, 1.15), fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    print(f"  [Saved] {out_path.name}")


def plot_summary_table(all_results, out_path):
    """Render a nice summary table as an image."""
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.axis('off')

    col_labels = ['Model', 'mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall',
                  'AP50\ndark spot', 'AP50\npapules', 'AP50\npustules', 'AP50\nwhiteheads']
    rows = []
    for r in all_results:
        m = r["metrics"]
        rows.append([
            r["name"].replace('\n', ' '),
            f"{m['mAP50']*100:.2f}%",
            f"{m['mAP50_95']*100:.2f}%",
            f"{m['precision']*100:.2f}%",
            f"{m['recall']*100:.2f}%",
            *[f"{v*100:.2f}%" for v in m['ap50_per_cls']],
        ])

    # Highlight best row
    best_idx = max(range(len(all_results)), key=lambda i: all_results[i]["metrics"]["mAP50"])
    cell_colors = [['#ffffff'] * len(col_labels)] * len(rows)
    cell_colors[best_idx] = ['#d4edda'] * len(col_labels)

    tbl = ax.table(cellText=rows, colLabels=col_labels,
                   cellLoc='center', loc='center',
                   cellColours=cell_colors)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.8)
    ax.set_title('YOLOv8 Evaluation Summary (Best model highlighted in green)',
                 fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close()
    print(f"  [Saved] {out_path.name}")


def save_csv(all_results, out_path):
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Model','mAP@0.5(%)','mAP@0.5:0.95(%)','Precision(%)','Recall(%)',
                    *[f'AP50_{c}(%)' for c in CLASS_NAMES]])
        for r in all_results:
            m = r["metrics"]
            w.writerow([r["name"].replace('\n',' '),
                        f"{m['mAP50']*100:.2f}", f"{m['mAP50_95']*100:.2f}",
                        f"{m['precision']*100:.2f}", f"{m['recall']*100:.2f}",
                        *[f"{v*100:.2f}" for v in m['ap50_per_cls']]])
    print(f"  [Saved] {out_path.name}")


def print_final_table(all_results):
    W = 90
    print("\n" + "="*W)
    print("  YOLOv8 MODEL EVALUATION — FINAL RESULTS (TEST SET)")
    print("="*W)
    fmt = f"{'Model':<38} | {'mAP@0.5':>8} | {'mAP@0.5:95':>10} | {'Precision':>10} | {'Recall':>8}"
    print(fmt)
    print("-"*W)
    for r in all_results:
        m = r["metrics"]
        print(f"{r['name'].replace(chr(10),' '):<38} "
              f"| {m['mAP50']*100:>7.2f}% "
              f"| {m['mAP50_95']*100:>9.2f}% "
              f"| {m['precision']*100:>9.2f}% "
              f"| {m['recall']*100:>7.2f}%")
    print("-"*W)

    best = max(all_results, key=lambda x: x["metrics"]["mAP50"])
    bm   = best["metrics"]
    print(f"\n  *** BEST MODEL : {best['name'].replace(chr(10), ' ')} ***")
    print(f"       mAP@0.5    : {bm['mAP50']*100:.2f}%")
    print(f"       mAP@0.5:95 : {bm['mAP50_95']*100:.2f}%")
    print(f"       Precision   : {bm['precision']*100:.2f}%")
    print(f"       Recall      : {bm['recall']*100:.2f}%")
    print(f"\n  Per-class AP@0.5 (best model):")
    for cls, ap in zip(CLASS_NAMES, bm['ap50_per_cls']):
        bar = '█' * max(int(ap * 200), 1) if ap > 0 else '░'
        print(f"    {cls:<14}: {ap*100:5.2f}%  {bar}")

    print(f"\n  ⚠️  NOTE: Low mAP values indicate the model needs more training data")
    print(f"      or higher-quality labels. pustules & whiteheads have 0% AP —")
    print(f"      these classes have insufficient training examples in the dataset.")
    print("="*W)


# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("\n[INFO] Generating all comparison charts from pre-computed metrics …\n")
    plot_comparison_bar(ALL_RESULTS, "mAP50",     "mAP@0.5",       OUTPUT_DIR / "compare_mAP50.png")
    plot_comparison_bar(ALL_RESULTS, "mAP50_95",  "mAP@0.5:0.95",  OUTPUT_DIR / "compare_mAP50_95.png")
    plot_comparison_bar(ALL_RESULTS, "precision",  "Precision",     OUTPUT_DIR / "compare_precision.png")
    plot_comparison_bar(ALL_RESULTS, "recall",     "Recall",        OUTPUT_DIR / "compare_recall.png")
    plot_per_class_metrics(ALL_RESULTS, OUTPUT_DIR / "per_class_metrics.png")
    plot_radar(ALL_RESULTS,            OUTPUT_DIR / "radar_comparison.png")
    plot_summary_table(ALL_RESULTS,    OUTPUT_DIR / "summary_table.png")
    save_csv(ALL_RESULTS,              OUTPUT_DIR / "evaluation_summary.csv")
    print_final_table(ALL_RESULTS)
    print(f"\n[DONE] All charts saved in: {OUTPUT_DIR}\n")
