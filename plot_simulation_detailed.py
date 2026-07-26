import json
import numpy as np
import matplotlib.pyplot as plt

def plot_cdf(ax, data, label, color):
    sorted_data = np.sort(data)
    yvals = 100. * np.arange(1, len(sorted_data) + 1) / len(sorted_data)
    ax.plot(sorted_data, yvals, label=label, color=color, linewidth=1.5)

def main():
    with open('simulation_detailed.json', 'r') as f:
        results = json.load(f)

    # Order of schedulers for legend
    schedulers = ['SJF-FFS', 'SJF-BSBF', 'Pollux', 'Tiresias', 'SJF', 'FIFO', 'Our RL']
    # Colors matching the image roughly
    colors = {
        'SJF-FFS': '#6996c3',    # light blue
        'SJF-BSBF': '#ded751',   # yellow
        'Pollux': '#79b343',     # green
        'Tiresias': '#c66657',   # red/orange
        'SJF': '#d9a2c9',        # pink
        'FIFO': '#bda177',       # tan/brown
        'Our RL': '#5e4fa2'      # purple
    }

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 14,
        'legend.fontsize': 10,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'axes.grid': True,
        'grid.alpha': 0.5,
        'axes.axisbelow': True
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # --- Subplot (a): CDF of JCT ---
    ax1 = axes[0]
    for sched in schedulers:
        if sched in results:
            jcts = [job['jct'] for job in results[sched]]
            plot_cdf(ax1, jcts, sched, colors[sched])

    ax1.set_xscale('log')
    ax1.set_xlabel('JCT(s)')
    ax1.set_ylabel('Fraction of Jobs(%)')
    
    # Let matplotlib handle limits based on data, but set bottom to 0
    ax1.set_ylim(bottom=0, top=105)
    ax1.legend(loc='lower right')
    ax1.set_title('(a) JCT distributions of different\nscheduling policies in the simulation\nexperiments.', y=-0.35)

    # --- Subplot (b): Average queueing time by model ---
    ax2 = axes[1]
    
    models = ['bert', 'cifar10', 'deepspeech2', 'imagenet', 'ncf', 'yolov3']
    display_models = ['BERT', 'CIFAR10', 'DeepSpeech2', 'ImageNet', 'NCF', 'YoloV3']

    # Compute average queueing time for each scheduler and each model
    avg_queue_time = {sched: [] for sched in schedulers}
    
    for sched in schedulers:
        if sched in results:
            # Group by model
            q_times_by_model = {m: [] for m in models}
            for job in results[sched]:
                m = job['model_name'].lower()
                if m in q_times_by_model:
                    q_times_by_model[m].append(job['queue_time'])
            
            for m in models:
                if q_times_by_model[m]:
                    avg_queue_time[sched].append(np.mean(q_times_by_model[m]))
                else:
                    avg_queue_time[sched].append(0.0)
        else:
            avg_queue_time[sched] = [0.0]*len(models)

    x = np.arange(len(models))
    bar_schedulers = [s for s in schedulers if s != 'FIFO']
    width = 0.8 / len(bar_schedulers)
    
    for i, sched in enumerate(bar_schedulers):
        if sched in results:
            pos = x - 0.4 + (i + 0.5) * width
            ax2.bar(pos, avg_queue_time[sched], width, label=sched, color=colors[sched], edgecolor='black', linewidth=0.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(display_models, rotation=30, ha='right')
    ax2.set_ylabel('Average Queuing Time(s)')
    ax2.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=3)
    ax2.set_title('(b) Average queuing time of different\nscheduling policies in the simulation\nexperiments.', y=-0.35)

    plt.subplots_adjust(bottom=0.35, wspace=0.25)
    plt.figtext(0.5, 0.05, 'Figure 5. Performance of different policies in simulation experiments.', 
                ha='center', fontsize=16)

    plt.savefig('performance_simulation.png', bbox_inches='tight', dpi=300)
    print("Graph saved as 'performance_simulation.png'")

if __name__ == "__main__":
    main()
