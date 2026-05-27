"""Generate HTML visualization report."""

import json

json_file = 'scheduler_comparison.json'

with open(json_file, 'r') as f:
    results = json.load(f)

pollux = results['greedy_pollux']['statistics']
fifo = results['fifo_baseline']['statistics']

# Extract values
p_avg_jct = pollux.get('avg_jct_mean', 0)
p_avg_jct_std = pollux.get('avg_jct_stddev', 0)
f_avg_jct = fifo.get('avg_jct_mean', 0)
f_avg_jct_std = fifo.get('avg_jct_stddev', 0)

p_p99_jct = pollux.get('p99_jct_mean', 0)
p_p99_jct_std = pollux.get('p99_jct_stddev', 0)
f_p99_jct = fifo.get('p99_jct_mean', 0)
f_p99_jct_std = fifo.get('p99_jct_stddev', 0)

p_goodput = pollux.get('cluster_goodput_mean', 0)
p_goodput_std = pollux.get('cluster_goodput_stddev', 0)
f_goodput = fifo.get('cluster_goodput_mean', 0)
f_goodput_std = fifo.get('cluster_goodput_stddev', 0)

jct_imp = (f_avg_jct - p_avg_jct) / f_avg_jct * 100 if f_avg_jct > 0 else 0
p99_imp = (f_p99_jct - p_p99_jct) / f_p99_jct * 100 if f_p99_jct > 0 else 0
goodput_imp = (p_goodput - f_goodput) / f_goodput * 100 if f_goodput > 0 else 0

html = f'''<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Pollux Scheduler Evaluation</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/3.9.1/chart.min.js"></script>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        h1 {{ color: #2E86AB; text-align: center; margin-bottom: 30px; }}
        .stats {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; margin-bottom: 40px; }}
        .stat-box {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 8px; color: white; text-align: center; }}
        .stat-value {{ font-size: 28px; font-weight: bold; }}
        .stat-label {{ font-size: 14px; opacity: 0.9; margin-top: 10px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 30px 0; }}
        th, td {{ padding: 15px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background-color: #2E86AB; color: white; }}
        tr:hover {{ background-color: #f9f9f9; }}
        .chart-container {{ position: relative; height: 400px; margin: 40px 0; }}
        .improvement {{ font-weight: bold; color: #27ae60; }}
        .comparison {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin: 20px 0; }}
        .comparison-item {{ background: #ecf0f1; padding: 15px; border-radius: 5px; }}
        .comparison-label {{ font-size: 12px; color: #666; }}
        .comparison-value {{ font-size: 20px; font-weight: bold; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Pollux Scheduler Evaluation Report</h1>
        
        <h2 style="color: #666; border-bottom: 2px solid #2E86AB; padding-bottom: 10px;">Key Results</h2>
        
        <div class="stats">
            <div class="stat-box" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
                <div class="stat-label">Pollux Avg JCT</div>
                <div class="stat-value">{p_avg_jct:.1f}±{p_avg_jct_std:.1f}s</div>
            </div>
            <div class="stat-box" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
                <div class="stat-label">FIFO Avg JCT</div>
                <div class="stat-value">{f_avg_jct:.1f}±{f_avg_jct_std:.1f}s</div>
            </div>
            <div class="stat-box" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
                <div class="stat-label">Pollux Goodput</div>
                <div class="stat-value">{p_goodput:.1f}±{p_goodput_std:.1f}</div>
            </div>
            <div class="stat-box" style="background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);">
                <div class="stat-label">FIFO Goodput</div>
                <div class="stat-value">{f_goodput:.1f}±{f_goodput_std:.1f}</div>
            </div>
        </div>
        
        <h2 style="color: #666; border-bottom: 2px solid #2E86AB; padding-bottom: 10px;">Improvements</h2>
        
        <div class="comparison">
            <div class="comparison-item">
                <div class="comparison-label">Average JCT Reduction</div>
                <div class="comparison-value improvement">{jct_imp:.1f}%</div>
            </div>
            <div class="comparison-item">
                <div class="comparison-label">P99 JCT Reduction</div>
                <div class="comparison-value improvement">{p99_imp:.1f}%</div>
            </div>
            <div class="comparison-item">
                <div class="comparison-label">Goodput Increase</div>
                <div class="comparison-value improvement">{goodput_imp:.1f}%</div>
            </div>
        </div>
        
        <h2 style="color: #666; border-bottom: 2px solid #2E86AB; padding-bottom: 10px;">Detailed Metrics</h2>
        
        <table>
            <tr>
                <th>Metric</th>
                <th>Pollux (Mean±StdDev)</th>
                <th>FIFO (Mean±StdDev)</th>
            </tr>
            <tr>
                <td>Avg JCT (s)</td>
                <td>{p_avg_jct:.2f}±{p_avg_jct_std:.2f}</td>
                <td>{f_avg_jct:.2f}±{f_avg_jct_std:.2f}</td>
            </tr>
            <tr>
                <td>P99 JCT (s)</td>
                <td>{p_p99_jct:.2f}±{p_p99_jct_std:.2f}</td>
                <td>{f_p99_jct:.2f}±{f_p99_jct_std:.2f}</td>
            </tr>
            <tr>
                <td>Cluster Goodput (samples/sec)</td>
                <td>{p_goodput:.2f}±{p_goodput_std:.2f}</td>
                <td>{f_goodput:.2f}±{f_goodput_std:.2f}</td>
            </tr>
        </table>
        
        <div class="chart-container">
            <canvas id="jctChart"></canvas>
        </div>
        
        <div class="chart-container">
            <canvas id="goodputChart"></canvas>
        </div>
        
        <script>
            // JCT Chart
            new Chart(document.getElementById('jctChart'), {{
                type: 'bar',
                data: {{
                    labels: ['Avg JCT', 'P99 JCT'],
                    datasets: [
                        {{
                            label: 'Pollux',
                            data: [{p_avg_jct}, {p_p99_jct}],
                            backgroundColor: '#2E86AB'
                        }},
                        {{
                            label: 'FIFO',
                            data: [{f_avg_jct}, {f_p99_jct}],
                            backgroundColor: '#F18F01'
                        }}
                    ]
                }},
                options: {{
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {{
                        title: {{display: true, text: 'Job Completion Time Comparison'}}
                    }},
                    scales: {{y: {{beginAtZero: true, title: {{display: true, text: 'Time (seconds)'}}}}}}
                }}
            }});
            
            // Goodput Chart
            new Chart(document.getElementById('goodputChart'), {{
                type: 'bar',
                data: {{
                    labels: ['Cluster Goodput'],
                    datasets: [
                        {{
                            label: 'Pollux',
                            data: [{p_goodput}],
                            backgroundColor: '#2E86AB'
                        }},
                        {{
                            label: 'FIFO',
                            data: [{f_goodput}],
                            backgroundColor: '#F18F01'
                        }}
                    ]
                }},
                options: {{
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {{
                        title: {{display: true, text: 'Cluster Goodput Comparison'}}
                    }},
                    scales: {{y: {{beginAtZero: true, title: {{display: true, text: 'Samples/sec'}}}}}}
                }}
            }});
        </script>
    </div>
</body>
</html>
'''

with open('scheduler_comparison.html', 'w') as f:
    f.write(html)

print("Created scheduler_comparison.html")
