"""
Plot training performance graphs from a training metrics CSV.

Usage:
    python scripts/plot_training_metrics.py --csv results/gpu_rl_full/training_metrics.csv --out results/plots --window 10 --top 5

Generates:
 - episode_reward.png (Episode reward vs episodes)
 - moving_average.png (Moving average reward curve)
 - cumulative_reward.png (Cumulative reward progression)
 - reward_histogram.png (Reward distribution histogram)
 - best_vs_worst.png (Best vs worst episode rewards)
 - smoothed_trend.png (Smoothed reward trends)
 - combined_summary.png (All plots in a grid)

If a plot can't be produced because of missing columns, it will be skipped.
"""
import argparse
from pathlib import Path
import sys
import math

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.signal import savgol_filter
import seaborn as sns


def safe_mkdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def load_metrics(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    # Ensure episode exists and is numeric
    if "episode" in df.columns:
        df = df.sort_values("episode").reset_index(drop=True)
    else:
        df = df.reset_index().rename(columns={"index": "episode"})
        df["episode"] = df["episode"] + 1
    return df


def plot_episode_rewards(df: pd.DataFrame, out_path: Path):
    if "return" not in df.columns:
        print("Skipping episode rewards plot; 'return' column missing.")
        return
    plt.figure(figsize=(10, 4))
    plt.plot(df["episode"], df["return"], marker=".", linestyle="-", alpha=0.8)
    plt.title("Episode reward vs Episodes")
    plt.xlabel("Episode")
    plt.ylabel("Episode return")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_moving_average(df: pd.DataFrame, out_path: Path, window: int = 10):
    if "return" not in df.columns:
        print("Skipping moving average plot; 'return' column missing.")
        return
    series = df["return"].astype(float)
    if window <= 1:
        ma = series
    else:
        ma = series.rolling(window=window, min_periods=1, center=False).mean()
    plt.figure(figsize=(10, 4))
    plt.plot(df["episode"], series, color="#cccccc", label="raw", alpha=0.6)
    plt.plot(df["episode"], ma, color="#1f77b4", label=f"MA (window={window})")
    plt.title("Moving average reward curve")
    plt.xlabel("Episode")
    plt.ylabel("Episode return")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_cumulative_reward(df: pd.DataFrame, out_path: Path):
    if "return" not in df.columns:
        print("Skipping cumulative reward plot; 'return' column missing.")
        return
    cum = df["return"].astype(float).cumsum()
    plt.figure(figsize=(10, 4))
    plt.plot(df["episode"], cum, marker=".")
    plt.title("Cumulative reward progression")
    plt.xlabel("Episode")
    plt.ylabel("Cumulative return")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_reward_histogram(df: pd.DataFrame, out_path: Path, bins: int = 40):
    if "return" not in df.columns:
        print("Skipping reward histogram; 'return' column missing.")
        return
    values = df["return"].astype(float).dropna()
    plt.figure(figsize=(8, 4))
    plt.hist(values, bins=bins, color="#1f77b4", alpha=0.8)
    plt.title("Reward distribution histogram")
    plt.xlabel("Episode return")
    plt.ylabel("Count")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_best_worst(df: pd.DataFrame, out_path: Path, top_n: int = 5):
    if "return" not in df.columns:
        print("Skipping best vs worst plot; 'return' column missing.")
        return
    values = df["return"].astype(float).dropna()
    ranked = df.loc[values.sort_values(ascending=False).index]
    top = ranked.head(top_n)
    bottom = ranked.tail(top_n)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(top["episode"].astype(str), top["return"].astype(float), color="#2ca02c")
    axes[0].set_title(f"Top {top_n} episodes (best rewards)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Return")
    axes[0].tick_params(axis='x', rotation=45)

    axes[1].bar(bottom["episode"].astype(str), bottom["return"].astype(float), color="#d62728")
    axes[1].set_title(f"Bottom {top_n} episodes (worst rewards)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Return")
    axes[1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_smoothed_trend(df: pd.DataFrame, out_path: Path, window: int = 21, polyorder: int = 3):
    if "return" not in df.columns:
        print("Skipping smoothed trend; 'return' column missing.")
        return
    vals = df["return"].astype(float).to_numpy()
    n = len(vals)
    # adapt window to odd and <= n
    if n < 5:
        print("Not enough points for smoothing; need at least 5 episodes.")
        return
    win = min(window, n if n % 2 == 1 else n - 1)
    if win < 5:
        win = 5 if n >= 5 else n
        if win % 2 == 0:
            win = win - 1
    try:
        smooth = savgol_filter(vals, window_length=win, polyorder=min(polyorder, 3))
    except Exception:
        # fallback to simple rolling mean
        smooth = pd.Series(vals).rolling(window=3, min_periods=1).mean().to_numpy()
    plt.figure(figsize=(10, 4))
    plt.plot(df["episode"], vals, color="#cccccc", alpha=0.6, label="raw")
    plt.plot(df["episode"], smooth, color="#9467bd", linewidth=2, label="smoothed")
    plt.title("Smoothed reward trends")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_combined(df: pd.DataFrame, out_path: Path, window: int = 10):
    # produce a 2x3 grid with key plots
    plt.figure(figsize=(14, 8))
    n = 6
    ax1 = plt.subplot(2, 3, 1)
    if "return" in df.columns:
        ax1.plot(df["episode"], df["return"], marker=".", linestyle="-", alpha=0.8)
    ax1.set_title("Episode reward")
    ax1.set_xlabel("Episode")

    ax2 = plt.subplot(2, 3, 2)
    if "return" in df.columns:
        series = df["return"].astype(float)
        ma = series.rolling(window=window, min_periods=1).mean()
        ax2.plot(df["episode"], ma, color="#1f77b4")
    ax2.set_title(f"Moving average (window={window})")

    ax3 = plt.subplot(2, 3, 3)
    if "return" in df.columns:
        cum = df["return"].astype(float).cumsum()
        ax3.plot(df["episode"], cum)
    ax3.set_title("Cumulative reward")

    ax4 = plt.subplot(2, 3, 4)
    if "return" in df.columns:
        ax4.hist(df["return"].astype(float).dropna(), bins=30, color="#1f77b4")
    ax4.set_title("Reward histogram")

    ax5 = plt.subplot(2, 3, 5)
    if "return" in df.columns:
        vals = df["return"].astype(float).dropna()
        top = vals.nlargest(5)
        bottom = vals.nsmallest(5)
        ax5.bar(range(len(top)), top, color="#2ca02c", label="top")
        ax5.bar(range(len(bottom)), bottom, color="#d62728", alpha=0.6, label="bottom")
    ax5.set_title("Best vs worst (sample)")
    ax5.legend()

    ax6 = plt.subplot(2, 3, 6)
    if "return" in df.columns:
        vals = df["return"].astype(float).to_numpy()
        n = len(vals)
        if n >= 5:
            win = min(21, n if n % 2 == 1 else n - 1)
            try:
                smooth = savgol_filter(vals, window_length=win, polyorder=3)
                ax6.plot(df["episode"], vals, color="#cccccc", alpha=0.5)
                ax6.plot(df["episode"], smooth, color="#9467bd")
            except Exception:
                ax6.plot(df["episode"], vals)
        else:
            ax6.plot(df["episode"], vals)
    ax6.set_title("Smoothed trend")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="path to training_metrics.csv")
    parser.add_argument("--out", type=str, default="results/plots", help="output directory for plots")
    parser.add_argument("--window", type=int, default=10, help="window size for moving average")
    parser.add_argument("--top", type=int, default=5, help="top/bottom N episodes to show")
    parser.add_argument("--show", action="store_true", help="show plots interactively")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out)
    safe_mkdir(out_dir)

    try:
        df = load_metrics(csv_path)
    except Exception as e:
        print(f"Failed to load CSV: {e}")
        sys.exit(1)

    # Apply Seaborn styling for nicer default aesthetics
    try:
        sns.set_style("whitegrid")
        sns.set_palette("deep")
    except Exception:
        # If seaborn is unavailable, matplotlib defaults will be used
        pass

    # Produce individual plots
    plot_episode_rewards(df, out_dir / "episode_reward.png")
    plot_moving_average(df, out_dir / "moving_average.png", window=args.window)
    plot_cumulative_reward(df, out_dir / "cumulative_reward.png")
    plot_reward_histogram(df, out_dir / "reward_histogram.png")
    plot_best_worst(df, out_dir / "best_vs_worst.png", top_n=args.top)
    plot_smoothed_trend(df, out_dir / "smoothed_trend.png")
    plot_combined(df, out_dir / "combined_summary.png", window=args.window)

    print(f"Wrote plots to {out_dir}")
    if args.show:
        # open the combined figure
        img = out_dir / "combined_summary.png"
        if img.exists():
            from PIL import Image
            Image.open(img).show()


if __name__ == "__main__":
    main()
