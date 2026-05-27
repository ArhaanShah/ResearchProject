import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_avg_jct_vs_jobs(df, out_dir):
    sns.set(style="whitegrid")
    agg = df.groupby(["scheduler", "num_jobs"]).agg(avg=("avg_jct", "mean"), sd=("avg_jct", "std")).reset_index()
    sched_order = ["fcfs", "sjf_bsbf", "pollux", "rl"]
    plt.figure(figsize=(8, 5))
    for s in sched_order:
        sub = agg[agg.scheduler == s]
        if sub.empty:
            continue
        plt.errorbar(sub.num_jobs, sub.avg, yerr=sub.sd, label=s, marker='o', capsize=4)
    plt.xscale('log')
    plt.xlabel('Number of jobs')
    plt.ylabel('Average JCT')
    plt.title('Avg JCT vs Number of Jobs')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'avg_jct_vs_jobs.png'))
    plt.close()


def plot_makespan_vs_jobs(df, out_dir):
    sns.set(style="whitegrid")
    agg = df.groupby(["scheduler", "num_jobs"]).agg(avg=("makespan", "mean"), sd=("makespan", "std")).reset_index()
    sched_order = ["fcfs", "sjf_bsbf", "pollux", "rl"]
    plt.figure(figsize=(8, 5))
    for s in sched_order:
        sub = agg[agg.scheduler == s]
        if sub.empty:
            continue
        plt.errorbar(sub.num_jobs, sub.avg, yerr=sub.sd, label=s, marker='o', capsize=4)
    plt.xscale('log')
    plt.xlabel('Number of jobs')
    plt.ylabel('Makespan')
    plt.title('Makespan vs Number of Jobs')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'makespan_vs_jobs.png'))
    plt.close()


def plot_avg_jct_boxplots(df, out_dir):
    sns.set(style="whitegrid")
    job_counts = sorted(df.num_jobs.unique())
    n = len(job_counts)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 4), sharey=False)
    axes = axes.flatten()
    # consistent scheduler order and palette
    sched_order = ["fcfs", "sjf_bsbf", "pollux", "rl"]
    palette = {
        "fcfs": "#1f77b4",
        "sjf_bsbf": "#ff7f0e",
        "pollux": "#2ca02c",
        "rl": "#9467bd",
    }
    for i, nj in enumerate(job_counts):
        ax = axes[i]
        sub = df[df.num_jobs == nj].copy()
        # enforce category order so boxplot keeps consistent colors/order
        sub['scheduler'] = pd.Categorical(sub['scheduler'], categories=sched_order, ordered=True)
        sns.boxplot(x='scheduler', y='avg_jct', data=sub, ax=ax, order=sched_order, palette=palette)
        ax.set_title(f'Avg JCT (jobs={nj})')
        ax.set_xlabel('')
        ax.set_ylabel('Avg JCT')
    # hide unused axes
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'avg_jct_boxplots.png'))
    plt.close()


def plot_avg_jct_final_comparison(df, out_dir):
    sns.set(style="whitegrid")
    max_jobs = df.num_jobs.max()
    sub = df[df.num_jobs == max_jobs]
    agg = sub.groupby('scheduler').agg(avg=('avg_jct', 'mean'), sd=('avg_jct', 'std')).reset_index()
    plt.figure(figsize=(7, 5))
    # matplotlib bar with errorbars for explicit control
    x = np.arange(len(agg))
    widths = 0.6
    plt.bar(x, agg['avg'], yerr=agg['sd'].fillna(0).values, capsize=6, width=widths)
    plt.xticks(x, agg['scheduler'])
    plt.xlabel('Scheduler')
    plt.ylabel('Average JCT')
    plt.title(f'Avg JCT Comparison at {max_jobs} jobs')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'avg_jct_final_comparison.png'))
    plt.close()


def main(csv_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    # Ensure numeric columns
    for c in ['avg_jct', 'makespan', 'min_jct', 'max_jct']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df['num_jobs'] = pd.to_numeric(df['num_jobs'], errors='coerce')

    plot_avg_jct_vs_jobs(df, out_dir)
    plot_makespan_vs_jobs(df, out_dir)
    plot_avg_jct_boxplots(df, out_dir)
    plot_avg_jct_final_comparison(df, out_dir)

    print('Wrote plots to', out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='results/scheduler_comparison/scheduler_comparison.csv')
    parser.add_argument('--out', default='results/scheduler_comparison/plots')
    args = parser.parse_args()
    main(args.csv, args.out)
