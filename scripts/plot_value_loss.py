"""
Plot only the `value_loss` series from training metrics CSV.

Usage:
    python scripts/plot_value_loss.py --csv results/gpu_rl_improved/training_metrics.csv --out results/gpu_rl_improved/plots

Produces: value_loss_only.png
"""
import argparse
from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--smooth', action='store_true')
    args = parser.parse_args()

    csvp = Path(args.csv)
    outp = Path(args.out)
    outp.mkdir(parents=True, exist_ok=True)

    if not csvp.exists():
        print(f'CSV not found: {csvp}')
        sys.exit(1)

    df = pd.read_csv(csvp)
    if 'episode' not in df.columns:
        df = df.reset_index().rename(columns={'index':'episode'})
        df['episode'] = df['episode'] + 1

    if 'value_loss' not in df.columns:
        print("Column 'value_loss' not found in CSV.")
        sys.exit(1)

    x = df['episode'].astype(float)
    y = df['value_loss'].astype(float)

    sns.set_style('whitegrid')
    plt.figure(figsize=(9,4.5))
    plt.plot(x, y, marker='o', linestyle='-', color='#7c3aed', alpha=0.6, label='value_loss')

    if args.smooth:
        try:
            from scipy.signal import savgol_filter
            n = len(y)
            if n >= 5:
                win = 9 if n >= 9 else (n if n%2==1 else n-1)
                smooth = savgol_filter(y, window_length=max(3, win), polyorder=2)
                plt.plot(x, smooth, linewidth=2.2, color='#4c1d95', label='smoothed')
        except Exception:
            pass

    plt.title('Value Loss vs Episode')
    plt.xlabel('Episode')
    plt.ylabel('Value Loss')
    plt.legend()
    plt.tight_layout()
    out_file = outp / 'value_loss_only.png'
    plt.savefig(out_file)
    plt.close()
    print(f'Wrote {out_file}')


if __name__ == '__main__':
    main()
