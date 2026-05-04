# GPU Fragmentation Scheduling Simulator

This project is a Python simulator for studying GPU cluster scheduling under fragmentation and job interference. It includes a standalone GPU environment, synthetic or trace-backed deep learning workloads, and baseline schedulers such as FIFO, SJF, and SJF-BSBF.

The repository also contains legacy Spark DAG scheduling and reinforcement learning code. The GPU simulator path is self-contained in this checkout; some Spark and multi-resource scripts reference modules that are not currently present.

## What It Does

- Simulates a GPU cluster with configurable server and GPU counts.
- Models deep learning jobs with arrival times, GPU demands, batch sizes, iteration counts, and completion times.
- Supports synthetic workloads and optional Philly-style CSV traces.
- Compares scheduling policies using average job completion time, makespan, min JCT, and max JCT.
- Includes an SJF-BSBF scheduler that can decide whether to run a job alone or share GPUs with a compatible running job.

## Repository Layout

```text
.
|-- gpu_env/                  # Standalone GPU scheduling simulator
|   |-- env.py                # Event-driven GPU environment
|   |-- cluster.py            # GPU/server allocation state
|   |-- job.py                # Deep learning job model
|   |-- sjf_bsbf.py           # SJF-BSBF scheduling logic
|   |-- interference_model.py # Job interference models
|   `-- trace_loader.py       # Synthetic and CSV trace loading
|-- fifo.py                   # FIFO, SJF, and SJF-BSBF workload runners
|-- run_diagnostics.py        # Quick scheduler comparison script
|-- debug_schedulers.py       # Scheduler tracing/debug helper
|-- debug_schedulers_fixed.py # Fixed-seed scheduler tracing helper
|-- param.py                  # Shared command-line arguments
|-- train.py / test.py        # Legacy Spark DAG RL training and testing
`-- spark_env/                # Legacy Spark DAG environment components
```

## Requirements

For the GPU simulator and diagnostics:

- Python 3.9+
- No mandatory third-party dependency for the basic diagnostic path

For the theorem-safe RL policy:

- `numpy`
- `torch`

For the legacy RL/Spark scripts:

- `numpy`
- `matplotlib`
- TensorFlow 1.x compatible API
- Additional Spark/multi-resource modules that are not included in this checkout

## Quick Start

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Run the GPU scheduler diagnostics:

```powershell
python run_diagnostics.py
```

Expected output shape:

```text
Running diagnostics (num_servers=4, gpus_per_server=4)...
FIFO0: 30 avg_jct ... makespan ...
FIFO71: 30 avg_jct ... makespan ...
SJF0: 30 avg_jct ... makespan ...
SJF71: 30 avg_jct ... makespan ...
BSBF0: 30 avg_jct ... makespan ...
BSBF71: 30 avg_jct ... makespan ...
```

The included diagnostics use seed `34`, 4 servers, 4 GPUs per server, and 30 generated jobs. The current run completes all 30 jobs for each scheduler.

## Using the GPU Simulator

You can import the workload helpers directly:

```python
from fifo import run_fifo, run_sjf, run_sjf_bsbf

fifo_result = run_fifo(seed=42)
sjf_result = run_sjf(seed=42, with_poisson_arrivals=True, mean_arrival=71.0)
bsbf_result = run_sjf_bsbf(seed=42)

print(fifo_result["avg_jct"], fifo_result["makespan"])
print(sjf_result["avg_jct"], sjf_result["makespan"])
print(bsbf_result["avg_jct"], bsbf_result["makespan"])
```

Each runner returns a dictionary with:

- `jobs_finished`: number of completed jobs
- `avg_jct`: average job completion time
- `makespan`: latest completion time
- `min_jct`: shortest job completion time
- `max_jct`: longest job completion time
- `env`: the completed environment object for deeper inspection

## Training the RL Scheduler

The `gpu_rl` package implements a PyTorch PPO policy that ranks candidate GPU scheduling actions. It only receives feasible actions from the candidate builder:

- solo placements with enough free GPUs
- sharing placements that pass theorem 1 through `algorithm2`
- a wait action only when no feasible scheduling candidate exists

Install the RL dependencies:

```powershell
pip install -r requirements.txt
```

Run a short smoke training job:

```powershell
python -m gpu_rl.train --episodes 5 --num-jobs 10
```

Training writes checkpoints to `models/gpu_rl/` and metrics to `results/gpu_rl/`. The best checkpoint is selected by held-out average JCT.

Evaluate a trained checkpoint against FIFO, SJF, SJF-BSBF, and RL:

```powershell
python -m gpu_rl.evaluate --checkpoint models/gpu_rl/best.pt --num-jobs 10
```

For a leakage-safe report, compare on held-out seeds that exclude recorded training seeds and the checkpoint-selection validation seeds:

```powershell
python -m gpu_rl.compare_holdout --checkpoint models/gpu_rl/best.pt --num-jobs 30 --holdout-start 50000 --num-seeds 20
```

This writes `results/gpu_rl/holdout_comparison.csv` and `results/gpu_rl/holdout_comparison.json`.

For a longer experiment, increase `--episodes` and use the default `--num-jobs 30`.

## Workloads

By default, the GPU simulator generates synthetic deep learning jobs from common model profiles such as BERT, CIFAR-10, DeepSpeech2, ImageNet, NCF, and YOLOv3.

To use a trace-backed workload, pass a CSV path through `gpu_env.Environment` or `param.py`'s `--gpu_trace_path`. The trace loader accepts columns such as:

- `model_name` or `model`
- `submission_time` or `arrival_time`
- `num_gpus` or `gpus`
- `duration` or `runtime`

If the path is empty, missing, or contains no rows, the simulator falls back to a synthetic workload.

## Schedulers

The GPU path includes:

- `fifo_schedule`: starts the earliest-arrived pending job when enough GPUs are free.
- `sjf_schedule_no_sharing`: greedily schedules shortest remaining solo-time jobs without GPU sharing.
- `gpu_env.sjf_bsbf.schedule`: schedules shortest jobs first and can share GPUs with running jobs when the interference model predicts a benefit.

## Configuration

Most shared options live in `param.py`. GPU-specific arguments include:

```text
--gpu_num_servers       Number of GPU servers
--gpu_gpus_per_server   GPUs per server
--gpu_num_jobs          Number of jobs to load
--gpu_trace_path        Optional CSV path for a Philly-style workload trace
```

The diagnostic helpers currently set their own seed and cluster size in code. Edit `run_diagnostics.py` or call the functions in `fifo.py` directly to run custom experiments.

## Notes

- `run_diagnostics.py` is the best smoke test for this checkout.
- `python -m unittest test_gpu_rl.py` runs the theorem-safe RL candidate and rollout tests.
- `train.py`, `test.py`, `multi_resource_train.py`, and `multi_resource_test.py` are legacy RL/Spark entry points. They may require missing modules or older dependencies before they can run.
- Generated files such as virtual environments and `__pycache__` folders are ignored by `.gitignore`.
