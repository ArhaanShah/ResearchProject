"""Configuration and constants for Pollux scheduler."""

# Cluster configuration
NUM_GPUS = 8
GPU_BASE_SPEED = 1.0  # Relative speed unit

# Job configuration
POISSON_LAMBDA = 1.0 / 600.0  # 1 job per 10 minutes (600 seconds)
MIN_GPU_PER_JOB = 1
MAX_GPU_PER_JOB = 4
DEFAULT_BATCH_SIZE = 32

# AdaScale parameters
ADASCALE_LR_SCALE_FACTOR = 1.0 / 128.0  # LR scales linearly with batch size
ADASCALE_EFFICIENCY_THRESHOLD = 0.8  # Min efficiency to trigger scaling

# Simulation parameters
SIMULATION_TIME = 3600 * 2  # 2 hours in seconds
CLUSTER_SIM_INTERVAL = 10  # Check every 10 seconds
PROFILING_INTERVAL = 100  # Profile every 100 seconds

# Workload convergence targets (epochs/iterations to reach target accuracy)
RESNET50_ITERATIONS = 50  # Reduced for faster simulation
BERT_ITERATIONS = 100
CIFAR10_ITERATIONS = 30

# Workload scaling models
# Format: (name, iters_to_converge, min_batch_size, max_batch_size, grad_noise_scale)
WORKLOAD_SPECS = {
    'resnet50': {
        'iters_to_converge': RESNET50_ITERATIONS,
        'min_batch_size': 32,
        'max_batch_size': 512,
        'grad_noise_scale': 0.05,
        'epoch_size': 1281167,  # ImageNet
        'base_lr': 0.1,
    },
    'bert': {
        'iters_to_converge': BERT_ITERATIONS,
        'min_batch_size': 16,
        'max_batch_size': 256,
        'grad_noise_scale': 0.10,
        'epoch_size': 370000,  # GLUE avg
        'base_lr': 0.00002,
    },
    'cifar10': {
        'iters_to_converge': CIFAR10_ITERATIONS,
        'min_batch_size': 32,
        'max_batch_size': 256,
        'grad_noise_scale': 0.05,
        'epoch_size': 50000,  # CIFAR-10
        'base_lr': 0.1,
    },
}

# Scaling characteristics (throughput scaling with GPU count)
# throughput(n_gpus) = base_throughput * (n_gpus ** scaling_exponent - overhead * n_gpus)
THROUGHPUT_SCALING = {
    'resnet50': {'base': 100, 'exponent': 0.95, 'overhead': 0.01},  # Near-linear with slight sublinearity
    'bert': {'base': 50, 'exponent': 0.90, 'overhead': 0.02},  # More overhead
    'cifar10': {'base': 200, 'exponent': 0.98, 'overhead': 0.005},  # Almost linear
}

# Scheduler decision intervals
SCHEDULER_INTERVAL = 30  # Scheduler makes decisions every 30 seconds
PROFILING_DURATION = 60  # Profile workload for 60 seconds before scaling

print("Pollux configuration loaded")
