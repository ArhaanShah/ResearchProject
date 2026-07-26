import json
import torch
import copy
from gpu_env import Environment, PaperMeasuredInterference
from gpu_env.env import TickEvent
from gpu_rl.policy import CandidateActorCritic
from gpu_rl import FEATURE_DIM
from gpu_rl.rollout import run_episode

def dict_to_job(d):
    from gpu_env.job import DDLJob
    return DDLJob(**d)

device = torch.device("cpu")
policy = CandidateActorCritic(feature_dim=FEATURE_DIM, hidden_dim=128, num_layers=4).to(device)

with open("trace-data/philly_eval_240.json", "r") as f:
    jobs = [dict_to_job(j) for j in json.load(f)]

env = Environment(
    num_servers=4, gpus_per_server=4, scheduler=None,
    interference_model=PaperMeasuredInterference(),
    num_jobs=len(jobs), auto_schedule_events=False,
)
env.jobs = copy.deepcopy(jobs)
env.pending_jobs = []
env.running_jobs = []
env.finished_jobs = []
env.wall_time = 0.0
env.max_time = float("inf")
env.timeline.reset()
env.cluster.reset()
for job in env.jobs:
    env.timeline.push(job.arrival_time, ("arrival", job.job_id))
env.timeline.push(180.0, TickEvent())

run_episode(policy, env, deterministic=True, collect=True, device=device)
