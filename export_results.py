"""Export evaluation results to CSV for visualization in external tools."""

import json
import csv
from typing import Dict


def export_results_to_csv(json_file: str = 'scheduler_comparison.json', 
                          csv_file: str = 'scheduler_comparison.csv'):
    """Export comparison results to CSV format."""
    
    with open(json_file, 'r') as f:
        results = json.load(f)
    
    pollux = results['greedy_pollux']['statistics']
    fifo = results['fifo_baseline']['statistics']
    
    # Flatten results for CSV
    rows = []
    
    metrics = [
        'num_completed',
        'avg_jct',
        'p50_jct', 
        'p99_jct',
        'cluster_goodput',
        'total_samples',
    ]
    
    headers = ['Metric', 'Unit', 'Pollux (Mean)', 'Pollux (StdDev)', 'FIFO (Mean)', 'FIFO (StdDev)']
    
    metric_units = {
        'num_completed': 'jobs',
        'avg_jct': 'seconds',
        'p50_jct': 'seconds',
        'p99_jct': 'seconds',
        'cluster_goodput': 'samples/sec',
        'total_samples': 'samples',
    }
    
    for metric in metrics:
        pollux_mean = pollux.get(f'{metric}_mean', 'N/A')
        pollux_std = pollux.get(f'{metric}_stddev', 'N/A')
        fifo_mean = fifo.get(f'{metric}_mean', 'N/A')
        fifo_std = fifo.get(f'{metric}_stddev', 'N/A')
        
        rows.append([
            metric.replace('_', ' ').title(),
            metric_units.get(metric, ''),
            f"{pollux_mean:.2f}" if isinstance(pollux_mean, (int, float)) else pollux_mean,
            f"{pollux_std:.2f}" if isinstance(pollux_std, (int, float)) else pollux_std,
            f"{fifo_mean:.2f}" if isinstance(fifo_mean, (int, float)) else fifo_mean,
            f"{fifo_std:.2f}" if isinstance(fifo_std, (int, float)) else fifo_std,
        ])
    
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    
    print(f"Exported results to {csv_file}")


def export_trial_results_to_csv(json_file: str = 'scheduler_comparison.json',
                               csv_file: str = 'trial_results.csv'):
    """Export individual trial results to CSV."""
    
    with open(json_file, 'r') as f:
        results = json.load(f)
    
    rows = []
    
    # Pollux trials
    for trial_id, trial in enumerate(results['greedy_pollux']['trials']):
        rows.append([
            'Pollux',
            trial_id + 1,
            trial['avg_jct'],
            trial['p50_jct'],
            trial['p99_jct'],
            trial['cluster_goodput'],
            trial['num_completed'],
        ])
    
    # FIFO trials
    for trial_id, trial in enumerate(results['fifo_baseline']['trials']):
        rows.append([
            'FIFO',
            trial_id + 1,
            trial['avg_jct'],
            trial['p50_jct'],
            trial['p99_jct'],
            trial['cluster_goodput'],
            trial['num_completed'],
        ])
    
    headers = ['Scheduler', 'Trial', 'Avg JCT (s)', 'P50 JCT (s)', 'P99 JCT (s)', 
               'Goodput (samples/s)', 'Completed Jobs']
    
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    
    print(f"Exported trial results to {csv_file}")


def create_html_visualization(json_file: str = 'scheduler_comparison.json',
                             html_file: str = 'scheduler_comparison.html'):
    """Create interactive HTML visualization."""
    
    with open(json_file, 'r') as f:
        results = json.load(f)
    
    pollux = results['greedy_pollux']['statistics']
    fifo = results['fifo_baseline']['statistics']
    
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Pollux Scheduler Evaluation</title>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/3.9.1/chart.min.js"></script>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            .container { max-width: 1200px; margin: 0 auto; }
            .chart-container { position: relative; height: 400px; margin: 30px 0; }
            h1 { color: #333; }
            h2 { color: #666; margin-top: 30px; }
            table { border-collapse: collapse; width: 100%; margin: 20px 0; }
            th, td { border: 1px solid #ddd; padding: 12px; text-align: left; }
            th { background-color: #2E86AB; color: white; }
            tr:nth-child(even) { background-color: #f9f9f9; }
            .stats { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; }
            .stat-box { background: #f5f5f5; padding: 15px; border-radius: 5px; }
            .stat-value { font-size: 24px; font-weight: bold; color: #2E86AB; }
            .stat-label { font-size: 14px; color: #666; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Pollux Scheduler Evaluation Report</h1>
            
            <h2>Summary Statistics</h2>
            <div class="stats">
                <div class="stat-box">
                    <div class="stat-label">Pollux Avg JCT</div>
                    <div class="stat-value">{pollux_avg_jct:.1f}±{pollux_avg_jct_std:.1f}s</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">FIFO Avg JCT</div>
                    <div class="stat-value">{fifo_avg_jct:.1f}±{fifo_avg_jct_std:.1f}s</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">Pollux Goodput</div>
                    <div class="stat-value">{pollux_goodput:.1f}±{pollux_goodput_std:.1f}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-label">FIFO Goodput</div>
                    <div class="stat-value">{fifo_goodput:.1f}±{fifo_goodput_std:.1f}</div>
                </div>
            </div>
            
            <h2>Detailed Metrics</h2>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>Pollux (Mean±StdDev)</th>
                    <th>FIFO (Mean±StdDev)</th>
                    <th>Improvement</th>
                </tr>
                <tr>
                    <td>Avg JCT (s)</td>
                    <td>{pollux_avg_jct:.2f}±{pollux_avg_jct_std:.2f}</td>
                    <td>{fifo_avg_jct:.2f}±{fifo_avg_jct_std:.2f}</td>
                    <td>{jct_improvement:.1f}%</td>
                </tr>
                <tr>
                    <td>P50 JCT (s)</td>
                    <td>{pollux_p50_jct:.2f}±{pollux_p50_jct_std:.2f}</td>
                    <td>{fifo_p50_jct:.2f}±{fifo_p50_jct_std:.2f}</td>
                    <td>{p50_improvement:.1f}%</td>
                </tr>
                <tr>
                    <td>P99 JCT (s)</td>
                    <td>{pollux_p99_jct:.2f}±{pollux_p99_jct_std:.2f}</td>
                    <td>{fifo_p99_jct:.2f}±{fifo_p99_jct_std:.2f}</td>
                    <td>{p99_improvement:.1f}%</td>
                </tr>
                <tr>
                    <td>Cluster Goodput</td>
                    <td>{pollux_goodput:.2f}±{pollux_goodput_std:.2f}</td>
                    <td>{fifo_goodput:.2f}±{fifo_goodput_std:.2f}</td>
                    <td>{goodput_improvement:.1f}%</td>
                </tr>
            </table>
            
            <div class="chart-container">
                <canvas id="jctChart"></canvas>
            </div>
            
            <div class="chart-container">
                <canvas id="goodputChart"></canvas>
            </div>
            
            <script>
                // JCT Comparison Chart
                var jctCtx = document.getElementById('jctChart').getContext('2d');
                new Chart(jctCtx, {{
                    type: 'bar',
                    data: {{
                        labels: ['Avg JCT', 'P50 JCT', 'P99 JCT'],
                        datasets: [
                            {{
                                label: 'Pollux',
                                data: [{pollux_avg_jct}, {pollux_p50_jct}, {pollux_p99_jct}],
                                backgroundColor: '#2E86AB',
                                borderColor: '#1a4d7a',
                                borderWidth: 2
                            }},
                            {{
                                label: 'FIFO',
                                data: [{fifo_avg_jct}, {fifo_p50_jct}, {fifo_p99_jct}],
                                backgroundColor: '#F18F01',
                                borderColor: '#c97000',
                                borderWidth: 2
                            }}
                        ]
                    }},
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {{
                            title: {{
                                display: true,
                                text: 'Job Completion Time Comparison'
                            }},
                            legend: {{
                                display: true,
                                position: 'top'
                            }}
                        }},
                        scales: {{
                            y: {{
                                beginAtZero: true,
                                title: {{
                                    display: true,
                                    text: 'Time (seconds)'
                                }}
                            }}
                        }}
                    }}
                }});
                
                // Goodput Comparison Chart
                var goodputCtx = document.getElementById('goodputChart').getContext('2d');
                new Chart(goodputCtx, {{
                    type: 'bar',
                    data: {{
                        labels: ['Cluster Goodput'],
                        datasets: [
                            {{
                                label: 'Pollux',
                                data: [{pollux_goodput}],
                                backgroundColor: '#2E86AB',
                                borderColor: '#1a4d7a',
                                borderWidth: 2
                            }},
                            {{
                                label: 'FIFO',
                                data: [{fifo_goodput}],
                                backgroundColor: '#F18F01',
                                borderColor: '#c97000',
                                borderWidth: 2
                            }}
                        ]
                    }},
                    options: {{
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {{
                            title: {{
                                display: true,
                                text: 'Cluster Goodput Comparison'
                            }},
                            legend: {{
                                display: true,
                                position: 'top'
                            }}
                        }},
                        scales: {{
                            y: {{
                                beginAtZero: true,
                                title: {{
                                    display: true,
                                    text: 'Samples/sec'
                                }}
                            }}
                        }}
                    }}
                }});
            </script>
        </div>
    </body>
    </html>
    """
    
    # Extract values
    pollux_avg_jct = pollux.get('avg_jct_mean', 0)
    pollux_avg_jct_std = pollux.get('avg_jct_stddev', 0)
    fifo_avg_jct = fifo.get('avg_jct_mean', 0)
    fifo_avg_jct_std = fifo.get('avg_jct_stddev', 0)
    
    pollux_p50_jct = pollux.get('p50_jct_mean', 0)
    pollux_p50_jct_std = pollux.get('p50_jct_stddev', 0)
    fifo_p50_jct = fifo.get('p50_jct_mean', 0)
    fifo_p50_jct_std = fifo.get('p50_jct_stddev', 0)
    
    pollux_p99_jct = pollux.get('p99_jct_mean', 0)
    pollux_p99_jct_std = pollux.get('p99_jct_stddev', 0)
    fifo_p99_jct = fifo.get('p99_jct_mean', 0)
    fifo_p99_jct_std = fifo.get('p99_jct_stddev', 0)
    
    pollux_goodput = pollux.get('cluster_goodput_mean', 0)
    pollux_goodput_std = pollux.get('cluster_goodput_stddev', 0)
    fifo_goodput = fifo.get('cluster_goodput_mean', 0)
    fifo_goodput_std = fifo.get('cluster_goodput_stddev', 0)
    
    # Calculate improvements (lower JCT is better, higher goodput is better)
    jct_improvement = (fifo_avg_jct - pollux_avg_jct) / fifo_avg_jct * 100 if fifo_avg_jct > 0 else 0
    p50_improvement = (fifo_p50_jct - pollux_p50_jct) / fifo_p50_jct * 100 if fifo_p50_jct > 0 else 0
    p99_improvement = (fifo_p99_jct - pollux_p99_jct) / fifo_p99_jct * 100 if fifo_p99_jct > 0 else 0
    goodput_improvement = (pollux_goodput - fifo_goodput) / fifo_goodput * 100 if fifo_goodput > 0 else 0
    
    html_content = html_content.format(
        pollux_avg_jct=pollux_avg_jct,
        pollux_avg_jct_std=pollux_avg_jct_std,
        fifo_avg_jct=fifo_avg_jct,
        fifo_avg_jct_std=fifo_avg_jct_std,
        pollux_p50_jct=pollux_p50_jct,
        pollux_p50_jct_std=pollux_p50_jct_std,
        fifo_p50_jct=fifo_p50_jct,
        fifo_p50_jct_std=fifo_p50_jct_std,
        pollux_p99_jct=pollux_p99_jct,
        pollux_p99_jct_std=pollux_p99_jct_std,
        fifo_p99_jct=fifo_p99_jct,
        fifo_p99_jct_std=fifo_p99_jct_std,
        pollux_goodput=pollux_goodput,
        pollux_goodput_std=pollux_goodput_std,
        fifo_goodput=fifo_goodput,
        fifo_goodput_std=fifo_goodput_std,
        jct_improvement=jct_improvement,
        p50_improvement=p50_improvement,
        p99_improvement=p99_improvement,
        goodput_improvement=goodput_improvement,
    )
    
    with open(html_file, 'w') as f:
        f.write(html_content)
    
    print(f"Created interactive visualization: {html_file}")


if __name__ == '__main__':
    import sys
    
    json_file = 'scheduler_comparison.json'
    
    if len(sys.argv) > 1:
        json_file = sys.argv[1]
    
    print("Exporting scheduler comparison results...\n")
    
    try:
        export_results_to_csv(json_file)
        export_trial_results_to_csv(json_file)
        create_html_visualization(json_file)
        print("\nExport complete!")
    except FileNotFoundError:
        print(f"Error: {json_file} not found")
        print("Please run 'python quick_eval.py' first to generate results")
