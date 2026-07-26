import matplotlib.pyplot as plt
import numpy as np

def create_rl_vs_rr_graph():
    # Style settings
    bg_color = '#f4f6ec'  # Off-white background
    text_color = '#1a1a1a'
    bar_grey = '#a9a9a9'   # Grey for Round-Robin
    bar_green = '#94c79f'  # Soft green for RL
    
    # Data
    categories = ['2 Jobs', '4 Jobs', '8 Jobs']
    x = np.arange(len(categories))
    width = 0.35
    
    # Left Chart Data (Average Job Completion Time) — Qwen/Qwen2.5-0.5B, RTX 3050
    rr_avg_jct = [26, 48, 98]
    rl_avg_jct = [21, 33, 58]

    # Right Chart Data (First Job Completion Time)
    rr_first_job = [25, 46, 93]
    rl_first_job = [13, 13, 14]
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6.5), facecolor=bg_color)
    
    # --- Helper function for styling axes ---
    def style_axis(ax, title, y_max):
        ax.set_facecolor(bg_color)
        ax.set_title(title, fontdict={'family': 'serif', 'size': 16, 'weight': 'bold'}, pad=30)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#8c8c8c')
        
        ax.tick_params(axis='x', bottom=False, labelsize=12)
        ax.tick_params(axis='y', left=False, labelsize=12)
        
        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.set_ylim(0, y_max)
        
        # Horizontal grid lines
        ax.yaxis.grid(True, color='#e0e2d8', linestyle='-', linewidth=1, alpha=0.7)
        ax.set_axisbelow(True)

    # --- Helper function to add value labels ---
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax = bar.axes
            ax.text(bar.get_x() + bar.get_width()/2., height + (ax.get_ylim()[1] * 0.02),
                    f'{int(height)}s',
                    ha='center', va='bottom', 
                    fontdict={'family': 'serif', 'weight': 'bold', 'size': 10, 'color': '#2a3a40'})

    # --- Left Chart (Average JCT) ---
    rects1_left = ax1.bar(x - width/2 - 0.02, rr_avg_jct, width, color=bar_grey, edgecolor='none', label='Round-Robin Baseline')
    rects2_left = ax1.bar(x + width/2 + 0.02, rl_avg_jct, width, color=bar_green, edgecolor='none', label='RL Preemptive Scheduler')
    
    style_axis(ax1, 'Average Job Completion Time', 160)
    ax1.set_ylabel('Time (seconds)', fontsize=12, labelpad=10, fontname='serif')
    add_labels(rects1_left)
    add_labels(rects2_left)
    
    # --- Right Chart (First Job Completion) ---
    rects1_right = ax2.bar(x - width/2 - 0.02, rr_first_job, width, color=bar_grey, edgecolor='none')
    rects2_right = ax2.bar(x + width/2 + 0.02, rl_first_job, width, color=bar_green, edgecolor='none')
    
    style_axis(ax2, 'First Job Completion Time', 160)
    add_labels(rects1_right)
    add_labels(rects2_right)
    
    # --- Main Title and Subtitle ---
    fig.text(0.08, 0.92, 'Multi-LoRA: RL Preemptive vs Round-Robin Latency', 
             fontdict={'family': 'sans-serif', 'size': 20, 'weight': 'bold', 'color': '#111111'})
    fig.text(0.08, 0.88, 'Qwen/Qwen2.5-0.5B, GSM8K (Measured on RTX 3050), Lower time is better',
             fontdict={'family': 'sans-serif', 'size': 12, 'color': '#5a5a5a'})
    
    # --- Legend ---
    fig.legend([rects1_left, rects2_left], 
               ['Round-Robin Baseline', 'RL Preemptive Scheduler'], 
               loc='lower center', bbox_to_anchor=(0.5, 0.05),
               ncol=2, frameon=False, prop={'family': 'serif', 'size': 12})
    
    # Adjust layout
    plt.subplots_adjust(top=0.75, bottom=0.18, left=0.08, right=0.95, wspace=0.15)
    
    # Save the plot
    plt.savefig('rl_vs_rr_latency_graph.png', dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
    print("Graph saved as rl_vs_rr_latency_graph.png")

if __name__ == "__main__":
    create_rl_vs_rr_graph()
