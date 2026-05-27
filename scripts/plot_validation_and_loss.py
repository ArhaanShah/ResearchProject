"""
Plot validation average JCT and loss vs epochs from training metrics CSV.

Usage:
    python scripts/plot_validation_and_loss.py --csv results/gpu_rl_improved/training_metrics.csv --out results/gpu_rl_improved/plots --window 10

Produces:
 - validation_avg_jct.png
 - loss_vs_epochs.png

If validation columns are missing, the script will report and skip the relevant plot.
"""
import argparse
from pathlib import Path
import sys

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def safe_mkdir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def load_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path)
    if "episode" in df.columns:
        df = df.sort_values("episode").reset_index(drop=True)
    else:
        df = df.reset_index().rename(columns={"index": "episode"})
        df["episode"] = df["episode"] + 1
    return df


def plot_validation_jct(df: pd.DataFrame, out: Path, window: int = 9):
    # prefer mean+ci columns produced by training/eval
    mean_col = None
    ci_col = None
    for cand in ["eval_avg_jct_mean", "eval_avg_jct", "eval_avg_jct_raw"]:
        if cand in df.columns:
            mean_col = cand
            break
    if mean_col is None:
        print("Skipping validation JCT plot: no eval_avg_jct_mean/eval_avg_jct column found.")
        return
    if "eval_avg_jct_ci95" in df.columns:
        ci_col = "eval_avg_jct_ci95"

    x = df["episode"].astype(float)
    y = df[mean_col].astype(float)

    sns.set_style("whitegrid")
    plt.figure(figsize=(9, 4.5))
    plt.plot(x, y, marker='o', linestyle='-', color='#2563eb', alpha=0.6, label='Validation Avg JCT')

    # smoothed curve (ema)
    def ema(vals, alpha=0.25):
        outv = []
        for v in vals:
            if not outv:
                outv.append(v)
            else:
                outv.append(alpha * v + (1 - alpha) * outv[-1])
        return np.array(outv)

    try:
        smooth = ema(y.values)
        plt.plot(x, smooth, color='#1e40af', linewidth=2.2, label='Smoothed')
    except Exception:
        pass

    if ci_col is not None:
        ci = df[ci_col].astype(float)
        lower = y - ci
        upper = y + ci
        plt.fill_between(x, lower, upper, color='#93c5fd', alpha=0.25, label='95% CI')

    plt.title('Validation Average JCT')
    plt.xlabel('Episode')
    plt.ylabel('Average JCT')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / 'validation_avg_jct.png')
    plt.close()


def plot_loss_vs_epochs(df: pd.DataFrame, out: Path, window: int = 9):
    # look for common loss columns
    candidates = ["loss", "policy_loss", "value_loss", "entropy"]
    present = [c for c in candidates if c in df.columns]
    if not present:
        print("Skipping loss plot: no loss columns found (loss, policy_loss, value_loss).")
        return

    x = df["episode"].astype(float)
    sns.set_style("whitegrid")
    plt.figure(figsize=(9, 4.5))

    colors = {'loss':'#0891b2','policy_loss':'#ea580c','value_loss':'#7c3aed','entropy':'#16a34a'}
    for col in present:
        y = df[col].astype(float)
        plt.plot(x, y, marker='o', linewidth=1.0, alpha=0.5, label=col, color=colors.get(col, None))
        # add smoothed line
        try:
            from scipy.signal import savgol_filter
            n = len(y)
            if n >= 5:
                win = min(window if window % 2 == 1 else window+1, n if n % 2 == 1 else n-1)
                smooth = savgol_filter(y, window_length=max(3, win), polyorder=2)
                plt.plot(x, smooth, linewidth=2.0, alpha=0.9, color=colors.get(col, None))
        except Exception:
            pass

    plt.title('Losses vs Training Episode')
    plt.xlabel('Episode')
    plt.ylabel('Loss / Entropy')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / 'loss_vs_epochs.png')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, required=True)
    parser.add_argument('--out', type=str, required=True)
    parser.add_argument('--window', type=int, default=9)
    args = parser.parse_args()

    csvp = Path(args.csv)
    outp = Path(args.out)
    safe_mkdir(outp)

    try:
        df = load_df(csvp)
    except Exception as e:
        print(f'Failed to load CSV: {e}')
        sys.exit(1)

    plot_validation_jct(df, outp, window=args.window)
    plot_loss_vs_epochs(df, outp, window=args.window)

    print(f'Wrote validation_avg_jct.png and loss_vs_epochs.png to {outp}')


if __name__ == '__main__':
    main()
