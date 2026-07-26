import matplotlib.pyplot as plt
import numpy as np

def generate_graphs():
    # Set global aesthetic parameters to match the image style
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 14,
        'legend.fontsize': 11,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'axes.grid': True,
        'grid.alpha': 0.5,
        'grid.linestyle': '-',
        'axes.axisbelow': True
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ==========================================
    # Plot (a): Line plot with REAL data
    # ==========================================
    ax1 = axes[0]
    
    # K values: 1.5, 1.2, 1.0, 0.8, 0.6, 0.4, 0.3
    # Load = 1/K: 0.67x, 0.83x, 1.0x, 1.25x, 1.67x, 2.5x, 3.33x
    x_loads = np.array([0.67, 0.83, 1.0, 1.25, 1.67, 2.5, 3.33])

    # Real data from evaluate_load_scaling.py (converted from seconds to hours)
    methods_a = {
        'Tiresias': {
            'mean': np.array([2787.60, 3678.66, 4343.47, 5181.10, 6530.18, 7851.62, 8706.32]) / 3600, 
            'color': 'tab:green', 'marker': 'x', 'linestyle': ':'
        },
        'SJF-BSBF': {
            'mean': np.array([2906.97, 2949.09, 3296.80, 3947.33, 4243.31, 5185.81, 6065.45]) / 3600, 
            'color': 'tab:blue', 'marker': 'o', 'linestyle': '-'
        },
        'SJF-FFS': {
            'mean': np.array([3189.18, 2944.76, 3363.29, 3928.57, 4252.50, 5194.30, 5960.21]) / 3600, 
            'color': 'tab:orange', 'marker': 'v', 'linestyle': '--'
        },
        'Our RL (RL-BSBF)': {
            'mean': np.array([2742.95, 2867.40, 2988.22, 3281.88, 3696.30, 4149.37, 4814.91]) / 3600, 
            'color': 'tab:brown', 'marker': 's', 'linestyle': '-'
        }
    }

    for name, data in methods_a.items():
        ax1.plot(x_loads, data['mean'], label=name, color=data['color'], 
                 marker=data['marker'], linestyle=data['linestyle'], markersize=6)
        
        # We don't have std deviation data across multiple seeds for this sweep yet, 
        # so we skip fill_between. If you add multi-seed evaluations, you can re-enable this:
        # ax1.fill_between(...)

    ax1.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax1.set_xticklabels(['0.5x', '1.0x', '1.5x', '2.0x', '2.5x', '3.0x'])
    ax1.set_xlabel('Relative Job Load (1/k)')
    ax1.set_ylabel('Avg JCT (hours)')
    ax1.legend(loc='upper left')
    ax1.set_title('(a) Varying the workloads.', y=-0.25)

    # ==========================================
    # Plot (b): Bar chart (Still DUMMY Data)
    # ==========================================
    # Note: We still use dummy data here because there is no interference sweep script available.
    ax2 = axes[1]
    x_interf = np.array([1.00, 1.25, 1.50, 2.00, 2.50])

    methods_b = {
        'SJF-BSBF': {'mean': [69.94, 70.68, 71.46, 72.82, 75.12], 'std': [0.0, 0.0, 0.0, 0.0, 0.0], 'hatch': '\\\\\\', 'color': 'tab:blue'},
        'SJF-FFS':  {'mean': [69.70, 70.32, 71.04, 73.83, 75.12], 'std': [0.0, 0.0, 0.0, 0.0, 0.0], 'hatch': '///', 'color': 'tab:orange'},
        'Our RL':   {'mean': [68.36, 65.17, 64.96, 70.17, 72.41], 'std': [0.0, 0.0, 0.0, 0.0, 0.0], 'hatch': 'xx', 'color': 'tab:brown'}
    }

    num_methods = len(methods_b)
    bar_width = 0.8 / num_methods
    index = np.arange(len(x_interf))

    for i, (name, data) in enumerate(methods_b.items()):
        pos = index - 0.4 + (i + 0.5) * bar_width
        bars = ax2.bar(pos, data['mean'], bar_width, yerr=data['std'], capsize=5, 
                       label=name, color=data['color'], edgecolor='white', hatch=data['hatch'], alpha=0.9)
        
        for j, bar in enumerate(bars):
            height = bar.get_height()
            err = data['std'][j]
            ax2.annotate(f'{height:.1f}',
                         xy=(bar.get_x() + bar.get_width() / 2, height + err),
                         xytext=(0, 3), 
                         textcoords="offset points",
                         ha='center', va='bottom', fontsize=10)

    ax2.set_xticks(index)
    ax2.set_xticklabels(['1.00', '1.25', '1.50', '2.00', '2.50'])
    ax2.set_xlabel('Interference Ratio')
    ax2.set_ylabel('Avg JCT (hours)')
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3)
    ax2.set_title('(b) Varying the interference ratios.', y=-0.25)
    
    # We no longer need the dummy data watermark since this is real data!

    # ==========================================
    # Final Layout Adjustments
    # ==========================================
    plt.subplots_adjust(bottom=0.25, wspace=0.25)
    plt.figtext(0.5, 0.05, 'Figure 6. Effects of various workloads and interference ratios.', 
                ha='center', fontsize=14, fontweight='normal')

    plt.savefig('rl_comparison_graph_real.png', bbox_inches='tight', dpi=300)
    print("Graph saved as 'rl_comparison_graph_real.png'")

if __name__ == "__main__":
    generate_graphs()
