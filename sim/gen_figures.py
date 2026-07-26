"""
Publication-quality figures for the Temporal Oracle paper.

fig_bar_chart()  — Figure 1: FIFO vs SJF on mean/p95/p99 JCT (grouped bars)
fig_load_curve() — Figure 2: FIFO-vs-SJF gap (%) vs GPU count (load curve)

Designed for IEEE/ACM conference two-column format (3.5" wide, ~300 dpi).
"""

import matplotlib
matplotlib.use("Agg")   # no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import numpy as np

# ── Style ──────────────────────────────────────────────────────────────────────
_COLORS = {
    "FIFO":    "#E07B4B",   # orange-red
    "SJF":     "#4B8AE0",   # blue
    "Oracle":  "#5ABF7A",   # green
}
_RC = {
    "font.family":   "serif",
    "font.size":     9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi":     150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":     True,
    "grid.linewidth": 0.4,
    "grid.alpha":    0.5,
}


def fig_bar_chart(exp2_results: dict, out_path: str) -> None:
    """
    Figure 1 — Grouped bar chart: JCT comparison across schedulers.

    Shows FIFO, SJF-BSBF, and Oracle-V3 on three JCT metrics from the
    high-load synthetic trace. FIFO is the baseline (100%); bars show
    relative improvement.

    Parameters
    ----------
    exp2_results : dict
        Output of experiment_synthetic_highload() — keys are scheduler names,
        values are metrics dicts.
    out_path : str
        Path to write the PNG.
    multiseed_gap_means : list, optional
        Per-seed mean JCT gap values (for FIFO-vs-SJF error bar).
    multiseed_gap_p95s : list, optional
        Per-seed p95 JCT gap values (for FIFO-vs-SJF error bar).
    """
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)

        metrics_to_plot = [
            ("mean_JCT", "Mean JCT (s)", axes[0]),
            ("p95_JCT",  "P95 JCT (s)",  axes[1]),
        ]

        scheduler_order = ["FIFO", "SJF-BSBF", "Oracle-V3-BruteForce"]
        display_names   = ["FIFO", "SJF-BSBF", "Oracle-V3"]
        bar_colors      = [_COLORS["FIFO"], _COLORS["SJF"], _COLORS["Oracle"]]

        for metric_key, ylabel, ax in metrics_to_plot:
            values = [exp2_results[s][metric_key] for s in scheduler_order
                      if s in exp2_results]
            labels = [display_names[i] for i, s in enumerate(scheduler_order)
                      if s in exp2_results]
            colors = [bar_colors[i] for i, s in enumerate(scheduler_order)
                      if s in exp2_results]

            x = np.arange(len(values))
            bars = ax.bar(x, values, color=colors, width=0.55,
                          edgecolor="white", linewidth=0.8, zorder=3)

            # Add value labels on top of bars
            for bar, val in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.02,
                    f"{val/3600:.2f}h",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                )

            # Add improvement annotation on SJF bar vs FIFO
            if len(values) >= 2 and values[0] > 0:
                pct = (values[0] - values[1]) / values[0] * 100
                arrow_x = x[1]
                ax.annotate(
                    f"−{pct:.0f}%",
                    xy=(arrow_x, values[1]),
                    xytext=(arrow_x + 0.5, values[1] * 0.7),
                    fontsize=7.5, color=_COLORS["SJF"], fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=_COLORS["SJF"],
                                   lw=1.2),
                )

            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=0)
            ax.set_ylabel(ylabel)
            ax.yaxis.set_major_formatter(
                mticker.FuncFormatter(lambda v, _: f"{v/3600:.1f}h")
            )
            ax.set_ylim(0, max(values) * 1.25)

        axes[0].set_title("Mean Job Completion Time")
        axes[1].set_title("P95 Job Completion Time")
        fig.suptitle(
            "Scheduling Gap on High-Load Trace  (32 GPUs, 300 jobs)",
            fontsize=10, fontweight="bold",
        )

        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved → {out_path}")


def fig_load_curve(oracle_gap_csv: str, out_path: str) -> None:
    """
    Figure 2 — Load curve: FIFO-vs-SJF scheduling gap vs cluster size.

    Shows how the mean JCT and p95 JCT gaps (% improvement of SJF over FIFO)
    vary as cluster GPU count changes (fewer GPUs = higher load).

    Parameters
    ----------
    oracle_gap_csv : str
        Path to oracle_gap.csv produced by experiment_load_curve().
    out_path : str
        Path to write the PNG.
    """
    df = pd.read_csv(oracle_gap_csv)

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)

        ax.plot(
            df["gpus"], df["gap_mean_pct"],
            "o-", color=_COLORS["SJF"], lw=1.8, ms=5, label="Mean JCT gap",
        )
        ax.plot(
            df["gpus"], df["gap_p95_pct"],
            "s--", color=_COLORS["Oracle"], lw=1.8, ms=5, label="P95 JCT gap",
        )
        ax.axhline(15, color="gray", linestyle=":", lw=1.2, label="15% threshold")
        ax.axhline(0, color="black", lw=0.5)

        # Shade gap region between mean and 15% line
        ax.fill_between(
            df["gpus"], 15, df["gap_mean_pct"],
            where=(df["gap_mean_pct"] > 15),
            alpha=0.12, color=_COLORS["SJF"], label="RL headroom",
        )

        ax.set_xlabel("Cluster GPUs  (fewer = higher load)")
        ax.set_ylabel("Gap over FIFO (%)")
        ax.set_title("Scheduling Gap vs Load Level", fontsize=9)
        ax.legend(loc="upper right", frameon=False)
        ax.set_xticks(df["gpus"])
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:+.0f}%"))

        # Annotate the 32-GPU mean gap
        row32 = df[df["gpus"] == 32]
        if not row32.empty:
            g = float(row32["gap_mean_pct"].iloc[0])
            ax.annotate(
                f"{g:+.0f}%",
                xy=(32, g), xytext=(29, g + 3),
                fontsize=7.5, color=_COLORS["SJF"],
                arrowprops=dict(arrowstyle="->", color=_COLORS["SJF"], lw=1.0),
            )

        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved → {out_path}")


def fig_multiseed_bars(
    gap_means: list,
    gap_p95s: list,
    out_path: str,
) -> None:
    """
    Figure 3 — Multi-seed mean ± std error bars for FIFO-vs-SJF gap.

    Shows statistical significance of the scheduling gap across 10 random seeds.

    Parameters
    ----------
    gap_means : list of float
        Per-seed mean JCT gap percentages.
    gap_p95s : list of float
        Per-seed p95 JCT gap percentages.
    out_path : str
        Path to write the PNG.
    """
    labels = ["Mean JCT gap", "P95 JCT gap"]
    means  = [np.mean(gap_means), np.mean(gap_p95s)]
    stds   = [np.std(gap_means),  np.std(gap_p95s)]
    colors = [_COLORS["SJF"], _COLORS["Oracle"]]

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(3.0, 2.4), constrained_layout=True)

        x = np.arange(len(labels))
        bars = ax.bar(
            x, means, yerr=stds,
            color=colors, width=0.5,
            edgecolor="white", linewidth=0.8,
            capsize=5, error_kw={"linewidth": 1.5, "capthick": 1.5},
            zorder=3,
        )
        ax.axhline(15, color="gray", linestyle=":", lw=1.2, label="15% threshold")
        ax.axhline(0, color="black", lw=0.5)

        for bar, m, s in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                m + s + 0.5,
                f"{m:+.1f}%",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("SJF improvement over FIFO (%)")
        ax.set_title(f"FIFO-vs-SJF Gap  (n=10 seeds)", fontsize=9)
        ax.legend(frameon=False)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:+.0f}%"))

        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved → {out_path}")


# ── Ablation figures ──────────────────────────────────────────────────────────

_LEVER_COLORS = {
    "SJF-BSBF":       "#E07B4B",
    "Deferral":        "#5ABF7A",
    "SRPT":            "#9B59B6",
    "SRPT+Deferral":   "#2196F3",
    "proxy":           "#888888",
}

_LEVER_SHORT = {
    "SJF-BSBF":      "SJF-BSBF\n(baseline)",
    "Deferral":      "+Deferral\n(S4)",
    "SRPT":          "+SRPT\n(S1)",
    "SRPT+Deferral": "+S1+S4",
}


def fig_ablation_bars(ablation_df, out_path: str) -> None:
    """
    Grouped bar chart: Δ mean JCT vs SJF-BSBF per lever, by workload.
    ablation_df comes from ablation_table.csv.
    """
    def short_sched(s):
        if "SRPT+D" in s or "S1+S4" in s:
            return "SRPT+Deferral"
        if "SRPT" in s:
            return "SRPT"
        if "Deferral" in s:
            return "Deferral"
        return s

    df = ablation_df.copy()
    df["sched_short"] = df["scheduler"].apply(short_sched)

    workloads = df["workload"].unique()
    levers = ["SJF-BSBF", "Deferral", "SRPT", "SRPT+Deferral"]

    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, len(workloads),
                                 figsize=(3.5 * len(workloads), 3.0),
                                 constrained_layout=True)
        if len(workloads) == 1:
            axes = [axes]

        for ax, wl in zip(axes, workloads):
            sub = df[df["workload"] == wl]
            vals = []
            for lev in levers:
                row = sub[sub["sched_short"] == lev]
                vals.append(float(row["delta_mean_pct"].iloc[0]) if not row.empty else 0.0)

            colors = [_LEVER_COLORS.get(l, "#aaa") for l in levers]
            x = np.arange(len(levers))
            bars = ax.bar(x, vals, color=colors, width=0.55,
                          edgecolor="white", linewidth=0.8, zorder=3)
            ax.axhline(0, color="black", lw=0.6)
            ax.axhline(15, color="gray", linestyle=":", lw=1.0, label="15% target")

            for bar, v in zip(bars, vals):
                if abs(v) > 0.5:
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            v + (0.4 if v >= 0 else -1.2),
                            f"{v:+.1f}%", ha="center", va="bottom",
                            fontsize=7, fontweight="bold")

            ax.set_xticks(x)
            ax.set_xticklabels([_LEVER_SHORT.get(l, l) for l in levers],
                               fontsize=7)
            ax.set_ylabel("Δ mean JCT vs SJF-BSBF (%)")
            ax.set_title(wl.replace("-", " ").title(), fontsize=9)
            ax.legend(frameon=False, fontsize=7)
            ax.yaxis.set_major_formatter(
                mticker.FuncFormatter(lambda v, _: f"{v:+.0f}%"))

        fig.suptitle("Capability Ablation: headroom over SJF-BSBF",
                     fontsize=10, fontweight="bold")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved → {out_path}")


def fig_gap_vs_load(gap_df, out_path: str) -> None:
    """
    Line plot: Δ mean JCT per lever vs arrival-rate multiplier k.
    gap_df comes from ablation_gap_vs_load.csv.
    """
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(3.5, 2.8), constrained_layout=True)

        lever_col_map = {
            "S4":    ("Deferral (S4)",  _LEVER_COLORS["Deferral"],      "o-"),
            "S1":    ("SRPT (S1)",       _LEVER_COLORS["SRPT"],           "s--"),
            "S1+S4": ("S1+S4",           _LEVER_COLORS["SRPT+Deferral"],  "D-."),
            "proxy": ("Near-oracle",     _LEVER_COLORS["proxy"],          "x:"),
        }

        k = gap_df["k"]
        for col_key, (leg, color, fmt) in lever_col_map.items():
            col = f"delta_{col_key}_pct"
            if col not in gap_df.columns:
                continue
            ax.plot(k, gap_df[col], fmt, color=color, lw=1.8, ms=5, label=leg)

        ax.axhline(15, color="gray", linestyle=":", lw=1.2, label="15% RL target (§2.3)")
        ax.axhline(0, color="black", lw=0.5)

        upper = gap_df.get("delta_proxy_pct",
                           gap_df.get("delta_S1+S4_pct", gap_df.get("delta_S1_pct")))
        lower = gap_df.get("delta_S1+S4_pct", gap_df.get("delta_S1_pct"))
        if upper is not None and lower is not None:
            ax.fill_between(k, lower, upper, alpha=0.08,
                            color=_LEVER_COLORS["proxy"], label="oracle headroom")

        ax.set_xlabel("Arrival-rate multiplier k")
        ax.set_ylabel("Δ mean JCT vs SJF-BSBF (%)")
        ax.set_title("Scheduling headroom grows with load", fontsize=9)
        ax.legend(loc="upper left", frameon=False, fontsize=7)
        ax.set_xscale("log")
        ax.set_xticks(gap_df["k"].tolist())
        ax.set_xticklabels([f"×{kv:.0f}" for kv in gap_df["k"]])
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda v, _: f"{v:+.0f}%"))

        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved → {out_path}")
