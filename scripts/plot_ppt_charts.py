"""Generate 300 DPI white-background PPT charts from reports/ablation_summary.csv.

Outputs:
1. ablation_metrics_comparison.png — Side-by-side subplots:
   - Left: Positive accuracy metrics (mAP@50 (%), Small Recall (%), Higher is better)
   - Right: Negative business metric (MOI Counting Error (%), Lower is better)
2. fps_tradeoff_scatter.png — FPS vs Accuracy / MOI Counting Error scatter plot
   (prefers fps_onnx, gracefully falls back to fps_pt; skips missing/NaN points).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.ablation_io import DEFAULT_ABLATION_CSV, read_ablation_rows
from utils.fonts import configure_matplotlib
from utils.paths import portable_data, project_path


def _parse_float(raw) -> float | None:
    """Parse cell text to finite float; return None for empty, NaN, Inf, or non-numeric strings."""
    if raw is None:
        return None
    text = str(raw).strip().rstrip("%")
    if not text or text.lower() in ("nan", "none", "null", "n/a", "-"):
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _normalize_percentage_column(values: list[float | None]) -> list[float | None]:
    """Unify [0, 1] ratio columns to [0, 100] percentages while preserving [0, 100] columns."""
    valid = [v for v in values if v is not None]
    if not valid:
        return list(values)
    scale = 100.0 if max(valid) <= 1.0 and min(valid) >= 0.0 else 1.0
    return [round(v * scale, 2) if v is not None else None for v in values]


def _style_axes(ax):
    ax.set_facecolor("white")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, color="#d9e1ec", alpha=0.85)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#8a99ad")


def plot_ablation_comparison(rows: list[dict[str, str]], out_path: Path) -> Path:
    """Render 300 DPI dual-subplot ablation bar chart (Left: accuracy ↑, Right: MOI error ↓)."""
    configure_matplotlib()
    exp_ids = [r["exp_id"] for r in rows]
    map50_pct = _normalize_percentage_column([_parse_float(r.get("map50")) for r in rows])
    small_rec_pct = _normalize_percentage_column(
        [_parse_float(r.get("small_recall")) for r in rows]
    )
    # moi_error_pct is already defined as a percentage column in ablation_summary.csv
    moi_err_pct = [_parse_float(r.get("moi_error_pct")) for r in rows]

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(13.6, 5.6), facecolor="white", gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    # Left subplot: mAP@50 (%) & Small Recall (%)
    _style_axes(ax_left)
    left_indices = [
        i
        for i in range(len(exp_ids))
        if map50_pct[i] is not None or small_rec_pct[i] is not None
    ]
    if left_indices:
        labels_l = [exp_ids[i] for i in left_indices]
        x = np.arange(len(labels_l), dtype=float)
        width = 0.36
        m_vals = [map50_pct[i] for i in left_indices]
        s_vals = [small_rec_pct[i] for i in left_indices]

        has_m = any(v is not None for v in m_vals)
        has_s = any(v is not None for v in s_vals)
        max_bar = 0.0

        if has_m:
            offset = -width / 2 if has_s else 0.0
            mx = [x[j] + offset for j, v in enumerate(m_vals) if v is not None]
            my = [v for v in m_vals if v is not None]
            bars_m = ax_left.bar(
                mx,
                my,
                width=width if has_s else 0.48,
                color="#2563eb",
                edgecolor="white",
                label="mAP@50 (%)",
            )
            max_bar = max(max_bar, max(my, default=0.0))
            for bar, val in zip(bars_m, my):
                ax_left.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.2,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#1e3a8a",
                    fontweight="bold",
                )
        if has_s:
            offset = width / 2 if has_m else 0.0
            sx = [x[j] + offset for j, v in enumerate(s_vals) if v is not None]
            sy = [v for v in s_vals if v is not None]
            bars_s = ax_left.bar(
                sx,
                sy,
                width=width if has_m else 0.48,
                color="#0d9488",
                edgecolor="white",
                label="Small Recall (%)",
            )
            max_bar = max(max_bar, max(sy, default=0.0))
            for bar, val in zip(bars_s, sy):
                ax_left.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.2,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#115e59",
                    fontweight="bold",
                )

        ax_left.set_xticks(x)
        ax_left.set_xticklabels(labels_l, rotation=20, ha="right", fontsize=9.5)
        ax_left.set_ylim(0, max(105.0, max_bar * 1.18))
        ax_left.legend(frameon=True, facecolor="white", edgecolor="#d9e1ec", fontsize=9)
    else:
        ax_left.text(
            0.5,
            0.5,
            "No mAP@50 or Small Recall Data Yet",
            ha="center",
            va="center",
            transform=ax_left.transAxes,
            fontsize=11,
            color="#64748b",
        )
        ax_left.set_ylim(0, 100)

    ax_left.set_ylabel("Percentage (%)", fontsize=10.5, color="#1e293b")
    ax_left.set_title(
        "Detection & Small-Object Accuracy (Higher is better ↑)",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
        pad=12,
    )

    # Right subplot: MOI Counting Error (%)
    _style_axes(ax_right)
    right_indices = [i for i in range(len(exp_ids)) if moi_err_pct[i] is not None]
    if right_indices:
        labels_r = [exp_ids[i] for i in right_indices]
        rx = np.arange(len(labels_r), dtype=float)
        ry = [moi_err_pct[i] for i in right_indices]
        bars_r = ax_right.bar(
            rx,
            ry,
            width=0.46,
            color="#ea580c",
            edgecolor="white",
            label="MOI Counting Error (%)",
        )
        top_r = max(ry, default=10.0)
        headroom = max(1.0, top_r * 0.22)
        for bar, val in zip(bars_r, ry):
            ax_right.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + headroom * 0.12,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#9a3412",
                fontweight="bold",
            )
        ax_right.set_xticks(rx)
        ax_right.set_xticklabels(labels_r, rotation=20, ha="right", fontsize=9.5)
        ax_right.set_ylim(0, max(5.0, top_r + headroom))
        ax_right.legend(frameon=True, facecolor="white", edgecolor="#d9e1ec", fontsize=9)
    else:
        ax_right.text(
            0.5,
            0.5,
            "No MOI Counting Error Data Yet",
            ha="center",
            va="center",
            transform=ax_right.transAxes,
            fontsize=11,
            color="#64748b",
        )
        ax_right.set_ylim(0, 10)

    ax_right.set_ylabel("Error Rate (%)", fontsize=10.5, color="#1e293b")
    ax_right.set_title(
        "MOI Counting Error (Lower is better ↓)",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
        pad=12,
    )

    fig.suptitle(
        "Ablation Study: Accuracy vs. Counting Error",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def _annotate_scatter_points(ax, points: list[tuple[float, float, str]]):
    """Annotate scatter points with staggered offsets to avoid label overlap."""
    offsets = [(7, 7), (7, -12), (-10, 9), (-10, -13), (0, 11), (0, -14)]
    ordered = sorted(points, key=lambda item: (item[0], item[1]))
    for idx, (px, py, label) in enumerate(ordered):
        dx, dy = offsets[idx % len(offsets)]
        ha = "left" if dx >= 0 else "right"
        ax.annotate(
            label,
            xy=(px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1e293b",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "white",
                "edgecolor": "#cbd5e1",
                "alpha": 0.92,
            },
        )


def plot_fps_tradeoff_scatter(rows: list[dict[str, str]], out_path: Path) -> Path:
    """Render 300 DPI FPS vs Accuracy / MOI Error scatter plot (prefers fps_onnx, falls back to fps_pt)."""
    configure_matplotlib()
    map50_pct = _normalize_percentage_column([_parse_float(r.get("map50")) for r in rows])
    moi_err_pct = [_parse_float(r.get("moi_error_pct")) for r in rows]

    resolved_fps: list[tuple[float | None, str]] = []
    for r in rows:
        f_onnx = _parse_float(r.get("fps_onnx"))
        f_pt = _parse_float(r.get("fps_pt"))
        if f_onnx is not None and f_onnx > 0:
            resolved_fps.append((f_onnx, "ONNX"))
        elif f_pt is not None and f_pt > 0:
            resolved_fps.append((f_pt, "PyTorch"))
        else:
            resolved_fps.append((None, ""))

    fig, (ax_acc, ax_err) = plt.subplots(1, 2, figsize=(13.6, 5.4), facecolor="white")

    for ax in (ax_acc, ax_err):
        _style_axes(ax)
        ax.grid(True, axis="x", linestyle="--", linewidth=0.7, color="#d9e1ec", alpha=0.85)

    # Panel 1: FPS vs mAP@50 (%)
    acc_points = []
    for i, r in enumerate(rows):
        fps_val, backend = resolved_fps[i]
        m_val = map50_pct[i]
        if fps_val is not None and m_val is not None:
            color = "#2563eb" if backend == "ONNX" else "#7c3aed"
            marker = "o" if backend == "ONNX" else "s"
            ax_acc.scatter(
                [fps_val],
                [m_val],
                s=78,
                c=color,
                marker=marker,
                edgecolors="white",
                linewidths=1.2,
                zorder=4,
                label=f"{backend} FPS",
            )
            acc_points.append((fps_val, m_val, f"{r['exp_id']} ({backend})"))

    if acc_points:
        _annotate_scatter_points(ax_acc, acc_points)
        handles, labels = ax_acc.get_legend_handles_labels()
        dedup = dict(zip(labels, handles))
        ax_acc.legend(
            dedup.values(),
            dedup.keys(),
            frameon=True,
            facecolor="white",
            edgecolor="#d9e1ec",
            fontsize=9,
        )
        xs = [p[0] for p in acc_points]
        ys = [p[1] for p in acc_points]
        x_pad = max(5.0, (max(xs) - min(xs)) * 0.22 or max(xs) * 0.15)
        y_pad = max(3.0, (max(ys) - min(ys)) * 0.25 or 5.0)
        ax_acc.set_xlim(max(0.0, min(xs) - x_pad), max(xs) + x_pad * 1.35)
        ax_acc.set_ylim(max(0.0, min(ys) - y_pad), min(105.0, max(ys) + y_pad * 1.25))
    else:
        ax_acc.text(
            0.5,
            0.5,
            "No Complete (FPS, mAP@50) Pairs Yet",
            ha="center",
            va="center",
            transform=ax_acc.transAxes,
            fontsize=11,
            color="#64748b",
        )

    ax_acc.set_xlabel("Throughput (FPS, ONNX preferred) →", fontsize=10.5, color="#1e293b")
    ax_acc.set_ylabel("mAP@50 (%) ↑", fontsize=10.5, color="#1e293b")
    ax_acc.set_title(
        "Speed vs. Detection Accuracy (Top-Right is better)",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
        pad=12,
    )

    # Panel 2: FPS vs MOI Counting Error (%)
    err_points = []
    for i, r in enumerate(rows):
        fps_val, backend = resolved_fps[i]
        e_val = moi_err_pct[i]
        if fps_val is not None and e_val is not None:
            color = "#ea580c" if backend == "ONNX" else "#d97706"
            marker = "o" if backend == "ONNX" else "s"
            ax_err.scatter(
                [fps_val],
                [e_val],
                s=78,
                c=color,
                marker=marker,
                edgecolors="white",
                linewidths=1.2,
                zorder=4,
                label=f"{backend} FPS",
            )
            err_points.append((fps_val, e_val, f"{r['exp_id']} ({backend})"))

    if err_points:
        _annotate_scatter_points(ax_err, err_points)
        handles, labels = ax_err.get_legend_handles_labels()
        dedup = dict(zip(labels, handles))
        ax_err.legend(
            dedup.values(),
            dedup.keys(),
            frameon=True,
            facecolor="white",
            edgecolor="#d9e1ec",
            fontsize=9,
        )
        xs = [p[0] for p in err_points]
        ys = [p[1] for p in err_points]
        x_pad = max(5.0, (max(xs) - min(xs)) * 0.22 or max(xs) * 0.15)
        y_pad = max(1.0, (max(ys) - min(ys)) * 0.25 or 2.0)
        ax_err.set_xlim(max(0.0, min(xs) - x_pad), max(xs) + x_pad * 1.35)
        ax_err.set_ylim(max(0.0, min(ys) - y_pad), max(ys) + y_pad * 1.3)
    else:
        ax_err.text(
            0.5,
            0.5,
            "No Complete (FPS, MOI Error) Pairs Yet",
            ha="center",
            va="center",
            transform=ax_err.transAxes,
            fontsize=11,
            color="#64748b",
        )

    ax_err.set_xlabel("Throughput (FPS, ONNX preferred) →", fontsize=10.5, color="#1e293b")
    ax_err.set_ylabel("MOI Counting Error (%) ↓", fontsize=10.5, color="#1e293b")
    ax_err.set_title(
        "Speed vs. Counting Error (Bottom-Right is better)",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
        pad=12,
    )

    fig.suptitle(
        "Throughput-Accuracy Tradeoff Across Ablation Stages",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_ppt_charts(
    csv_path: str | Path | None = None,
    output_dir: str | Path = ROOT / "reports" / "ppt_charts",
) -> dict:
    """Read ablation CSV and render 300 DPI comparison and tradeoff PNG charts."""
    source_csv = project_path(csv_path) if csv_path is not None else DEFAULT_ABLATION_CSV
    rows = read_ablation_rows(source_csv)
    out_dir = project_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison_png = plot_ablation_comparison(
        rows, out_dir / "ablation_metrics_comparison.png"
    )
    scatter_png = plot_fps_tradeoff_scatter(
        rows, out_dir / "fps_tradeoff_scatter.png"
    )
    return portable_data(
        {
            "source_csv": str(source_csv),
            "rows_loaded": len(rows),
            "dpi": 300,
            "charts": {
                "ablation_comparison": str(comparison_png),
                "fps_tradeoff_scatter": str(scatter_png),
            },
        }
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        default=str(DEFAULT_ABLATION_CSV),
        help="Input ablation summary CSV path (default: reports/ablation_summary.csv)",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/ppt_charts",
        help="Output directory for 300 DPI PNG charts (default: reports/ppt_charts)",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    summary = generate_ppt_charts(csv_path=args.csv, output_dir=args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
