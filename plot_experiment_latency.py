import matplotlib.pyplot as plt
import numpy as np

def create_trajectory_style_graph():
    # Style settings
    bg_color = '#f4f6ec'  # Off-white background matching the image
    text_color = '#1a1a1a'
    bar_grey = '#a9a9a9'
    bar_blue = '#aebbfa'
    
    # Data
    categories = ['2 Jobs', '4 Jobs', '8 Jobs']
    x = np.arange(len(categories))
    width = 0.35
    
    # Left Chart Data (First Experiment Time)
    single_tenant_first = [1905, 1905, 1905]
    multi_lora_first = [2103, 2992, 3758]
    
    # Right Chart Data (Step Time)
    single_tenant_step = [191, 191, 191]
    multi_lora_step = [215, 303, 500]
    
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

    # --- Left Chart ---
    rects1_left = ax1.bar(x - width/2 - 0.02, single_tenant_first, width, color=bar_grey, edgecolor='none', label='Single-Tenant Baseline')
    rects2_left = ax1.bar(x + width/2 + 0.02, multi_lora_first, width, color=bar_blue, edgecolor='none', label='Multi-LoRA Runs')
    
    style_axis(ax1, 'First Experiment Time', 4500)
    ax1.set_ylabel('Time (seconds)', fontsize=12, labelpad=10, fontname='serif')
    add_labels(rects1_left)
    add_labels(rects2_left)
    
    # --- Right Chart ---
    rects1_right = ax2.bar(x - width/2 - 0.02, single_tenant_step, width, color=bar_grey, edgecolor='none')
    rects2_right = ax2.bar(x + width/2 + 0.02, multi_lora_step, width, color=bar_blue, edgecolor='none')
    
    style_axis(ax2, 'Step Time', 600)
    add_labels(rects1_right)
    add_labels(rects2_right)
    
    # --- Main Title and Subtitle ---
    fig.text(0.08, 0.92, 'Multi-LoRA vs Single-Tenant Experiment Latency', 
             fontdict={'family': 'sans-serif', 'size': 20, 'weight': 'bold', 'color': '#111111'})
    fig.text(0.08, 0.88, '8x Qwen3-4B, GSM8K Runs, Lower time is better', 
             fontdict={'family': 'sans-serif', 'size': 12, 'color': '#5a5a5a'})
    
    # --- Legend ---
    fig.legend([rects1_left, rects2_left], 
               ['Single-Tenant Baseline', 'Multi-LoRA Runs'], 
               loc='lower center', bbox_to_anchor=(0.5, 0.05),
               ncol=2, frameon=False, prop={'family': 'serif', 'size': 12})
    
    # Adjust layout
    plt.subplots_adjust(top=0.75, bottom=0.18, left=0.08, right=0.95, wspace=0.15)
    
    # Save the plot
    plt.savefig('trajectory_latency_graph.png', dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
    print("Graph saved as trajectory_latency_graph.png")

if __name__ == "__main__":
    create_trajectory_style_graph()
