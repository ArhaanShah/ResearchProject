import json
import matplotlib.pyplot as plt
import numpy as np

def generate_plot():
    # Load data
    with open('real_trace_results.json', 'r') as f:
        results = json.load(f)

    # Order schedulers
    schedulers = ['FCFS', 'Pollux', 'SJF-FFS', 'SJF-BSBF', 'RL']
    avg_jct = [results[s]['avg_jct'] / 3600 for s in schedulers]  # Convert to hours
    makespan = [results[s]['makespan'] / 3600 for s in schedulers]

    # Set global aesthetic parameters
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'legend.fontsize': 12,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.axisbelow': True
    })

    fig, ax1 = plt.subplots(figsize=(10, 6))

    x = np.arange(len(schedulers))
    width = 0.35

    # Color palette
    jct_color = '#1f77b4'
    makespan_color = '#ff7f0e'

    # Create bars
    rects1 = ax1.bar(x - width/2, avg_jct, width, label='Avg JCT (hours)', color=jct_color, edgecolor='white')
    rects2 = ax1.bar(x + width/2, makespan, width, label='Makespan (hours)', color=makespan_color, edgecolor='white')

    ax1.set_ylabel('Time (hours)')
    ax1.set_title('Scheduler Performance on Real Philly Trace (500 jobs)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(schedulers)
    ax1.legend()

    # Label bars with values
    def autolabel(rects):
        """Attach a text label above each bar in *rects*, displaying its height."""
        for rect in rects:
            height = rect.get_height()
            ax1.annotate(f'{height:.1f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10)

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    plt.savefig('real_trace_plot.png', dpi=300, bbox_inches='tight')
    print("Saved plot to real_trace_plot.png")

if __name__ == "__main__":
    generate_plot()
