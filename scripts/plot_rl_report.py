from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EXPECTED_PLOTS = [
    "validation_jct_vs_baselines.png",
    "validation_makespan_vs_baselines.png",
    "relative_improvement.png",
    "final_policy_bar_chart.png",
    "training_diagnostics.png",
    "professor_summary.png",
]


def _to_float(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_rows(metrics_path: Path) -> List[Dict[str, str]]:
    with metrics_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {metrics_path}")
    return rows


def eval_rows(rows: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    selected = [row for row in rows if _to_float(row.get("eval_avg_jct_mean")) is not None]
    if not selected:
        raise ValueError("No validation rows found. Train with --eval-interval or include eval columns.")
    return selected


def _series(rows: Iterable[Dict[str, str]], key: str) -> List[float]:
    values = []
    for row in rows:
        value = _to_float(row.get(key))
        if value is not None:
            values.append(value)
    return values


def _episodes(rows: Iterable[Dict[str, str]]) -> List[float]:
    return [float(row["episode"]) for row in rows]


def _latest_value(rows: List[Dict[str, str]], key: str):
    for row in reversed(rows):
        value = _to_float(row.get(key))
        if value is not None:
            return value
    return None


def _best_eval_row(rows: List[Dict[str, str]]) -> Dict[str, str]:
    return min(rows, key=lambda row: float(row["eval_avg_jct_mean"]))


def _baseline(rows: List[Dict[str, str]], key: str):
    value = _latest_value(rows, key)
    if value is None:
        raise ValueError(f"Missing baseline column: {key}")
    return value


def _apply_style():
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def _ema(values: List[float], alpha: float = 0.3) -> List[float]:
    """Exponential moving average for smoothing noisy training curves."""
    if not values:
        return []
    smoothed = [values[0]]
    for v in values[1:]:
        smoothed.append(alpha * v + (1 - alpha) * smoothed[-1])
    return smoothed


def plot_validation_jct(rows: List[Dict[str, str]], out_path: Path, ax=None):
    created = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    xs = _episodes(rows)
    means = _series(rows, "eval_avg_jct_mean")
    ci = _series(rows, "eval_avg_jct_ci95")
    lower = [mean - band for mean, band in zip(means, ci)]
    upper = [mean + band for mean, band in zip(means, ci)]
    ax.plot(xs, means, color="#93c5fd", linewidth=1.2, marker="o", markersize=2.5, alpha=0.5, label="RL val JCT (raw)")
    ax.fill_between(xs, lower, upper, color="#93c5fd", alpha=0.25, label="95% CI")
    smoothed = _ema(means, alpha=0.35)
    ax.plot(xs, smoothed, color="#2563eb", linewidth=2.5, label="RL val JCT (smoothed)")
    ax.axhline(_baseline(rows, "baseline_sjf_bsbf_avg_jct_mean"), color="#dc2626", linestyle="--", label="SJF-BSBF")
    ax.axhline(_baseline(rows, "baseline_pollux_avg_jct_mean"), color="#16a34a", linestyle=":", label="Pollux")
    ax.set_title("Validation Average JCT vs Baselines")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Average JCT")
    ax.legend()
    if created:
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()


def plot_validation_makespan(rows: List[Dict[str, str]], out_path: Path, ax=None):
    created = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    xs = _episodes(rows)
    means = _series(rows, "eval_makespan_mean")
    ci = _series(rows, "eval_makespan_ci95")
    lower = [mean - band for mean, band in zip(means, ci)]
    upper = [mean + band for mean, band in zip(means, ci)]
    ax.plot(xs, means, color="#7c3aed", linewidth=2.2, marker="o", markersize=3, label="RL makespan")
    ax.fill_between(xs, lower, upper, color="#ddd6fe", alpha=0.45, label="95% CI")
    ax.axhline(_baseline(rows, "baseline_sjf_bsbf_makespan_mean"), color="#dc2626", linestyle="--", label="SJF-BSBF")
    ax.axhline(_baseline(rows, "baseline_pollux_makespan_mean"), color="#16a34a", linestyle=":", label="Pollux")
    ax.set_title("Validation Makespan vs Baselines")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Makespan")
    ax.legend()
    if created:
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()


def plot_relative_improvement(rows: List[Dict[str, str]], out_path: Path, ax=None):
    created = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    xs = _episodes(rows)
    improvements = _series(rows, "improvement_vs_sjf_bsbf_pct")
    ax.axhline(0.0, color="#111827", linewidth=1.0)
    ax.plot(xs, improvements, color="#67e8f9", linewidth=1.2, marker="o", markersize=2.5, alpha=0.5, label="Raw")
    smoothed = _ema(improvements, alpha=0.35)
    ax.plot(xs, smoothed, color="#0891b2", linewidth=2.5, label="Smoothed (EMA)")
    ax.fill_between(xs, [0.0] * len(xs), smoothed, color="#67e8f9", alpha=0.25)
    ax.set_title("RL Improvement vs SJF-BSBF")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Average JCT improvement (%)")
    ax.legend(loc="lower right")
    if created:
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()


def plot_final_bar(rows: List[Dict[str, str]], out_path: Path, ax=None):
    created = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    best = _best_eval_row(rows)
    labels = ["FCFS", "SJF-BSBF", "Pollux", "RL best"]
    values = [
        _baseline(rows, "baseline_fcfs_avg_jct_mean"),
        _baseline(rows, "baseline_sjf_bsbf_avg_jct_mean"),
        _baseline(rows, "baseline_pollux_avg_jct_mean"),
        float(best["eval_avg_jct_mean"]),
    ]
    colors = ["#94a3b8", "#dc2626", "#16a34a", "#2563eb"]
    ax.bar(labels, values, color=colors, alpha=0.9)
    ax.set_title(f"Best Validation Avg JCT Comparison (episode {best['episode']})")
    ax.set_ylabel("Average JCT")
    for idx, value in enumerate(values):
        ax.text(idx, value, f"{value:.1f}", ha="center", va="bottom", fontsize=9)
    if created:
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()


def plot_training_diagnostics(all_rows: List[Dict[str, str]], out_path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    xs = _episodes(all_rows)
    panels = [
        (axes[0, 0], "avg_jct",      "Training Avg JCT",  "#2563eb"),
        (axes[0, 1], "entropy",      "Policy Entropy",    "#16a34a"),
        (axes[0, 2], "learning_rate","Learning Rate",     "#f59e0b"),
        (axes[1, 0], "policy_loss",  "Policy Loss",       "#ea580c"),
        (axes[1, 1], "value_loss",   "Value Loss",        "#7c3aed"),
        (axes[1, 2], "loss",         "Total Loss",        "#0891b2"),
    ]
    for ax, key, title, color in panels:
        ys = _series(all_rows, key)
        if not ys:
            ax.set_title(title)
            ax.set_xlabel("Training episode")
            continue
        ax.plot(xs[: len(ys)], ys, color=color, linewidth=1.4, alpha=0.55)
        smoothed = _ema(ys, alpha=0.2)
        ax.plot(xs[: len(smoothed)], smoothed, color=color, linewidth=2.2)
        ax.set_title(title)
        ax.set_xlabel("Training episode")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_professor_summary(all_rows: List[Dict[str, str]], rows: List[Dict[str, str]], out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    plot_validation_jct(rows, out_path, ax=axes[0, 0])
    plot_validation_makespan(rows, out_path, ax=axes[0, 1])
    plot_relative_improvement(rows, out_path, ax=axes[1, 0])
    plot_final_bar(rows, out_path, ax=axes[1, 1])
    fig.suptitle("RL Scheduler Validation Summary", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path)
    plt.close()


def create_report(metrics_path: Path, out_dir: Path) -> List[Path]:
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = load_rows(metrics_path)
    rows = eval_rows(all_rows)
    outputs = [
        out_dir / "validation_jct_vs_baselines.png",
        out_dir / "validation_makespan_vs_baselines.png",
        out_dir / "relative_improvement.png",
        out_dir / "final_policy_bar_chart.png",
        out_dir / "training_diagnostics.png",
        out_dir / "professor_summary.png",
    ]
    plot_validation_jct(rows, outputs[0])
    plot_validation_makespan(rows, outputs[1])
    plot_relative_improvement(rows, outputs[2])
    plot_final_bar(rows, outputs[3])
    plot_training_diagnostics(all_rows, outputs[4])
    plot_professor_summary(all_rows, rows, outputs[5])
    return outputs


def main():
    parser = argparse.ArgumentParser(description="Create presentation-ready RL scheduler training report plots.")
    parser.add_argument("--metrics", type=str, required=True, help="Path to training_metrics.csv")
    parser.add_argument("--out", type=str, required=True, help="Output directory for report plots")
    args = parser.parse_args()

    outputs = create_report(Path(args.metrics), Path(args.out))
    for path in outputs:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
