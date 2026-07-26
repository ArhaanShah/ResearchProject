"""
Load GSM8K and split into per-job datasets.
"""

from __future__ import annotations

import re
from typing import List, Tuple


def extract_answer(text: str) -> str:
    match = re.search(r"####\s*(-?\d+)", text)
    return match.group(1) if match else ""


def load_gsm8k_jobs(num_jobs: int, samples_per_job: int = 30, seed: int = 42) -> List[List[Tuple[str, str]]]:
    """
    Returns a list of num_jobs datasets, each being a list of (prompt, answer).
    Jobs with fewer total_steps will finish faster — this creates the length
    variance that makes SRPT better than round-robin.
    """
    from datasets import load_dataset
    dataset = load_dataset("openai/gsm8k", "main", split="train")

    # Use a fixed permutation so runs are reproducible
    import random
    rng = random.Random(seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)

    jobs = []
    offset = 0
    for _ in range(num_jobs):
        n = samples_per_job
        slice_indices = indices[offset: offset + n]
        offset += n
        samples = []
        for idx in slice_indices:
            ex = dataset[idx]
            prompt = f"Question: {ex['question']}\nThink step by step.\nAnswer: "
            answer = extract_answer(ex["answer"])
            if answer:
                samples.append((prompt, answer))
        jobs.append(samples if samples else [("Question: 1+1=?\nAnswer: ", "2")])
    return jobs


def make_heterogeneous_jobs(
    num_jobs: int,
    short_steps: int = 5,
    long_steps: int = 20,
    seed: int = 42,
) -> Tuple[List[List[Tuple[str, str]]], List[int]]:
    """
    Returns (datasets, steps_per_job) where half the jobs are short (5 steps)
    and half are long (20 steps).  This is the workload where SRPT wins the most.
    """
    import random
    rng = random.Random(seed)
    data = load_gsm8k_jobs(num_jobs, samples_per_job=max(short_steps, long_steps) + 5, seed=seed)
    steps = []
    for i in range(num_jobs):
        # Alternate short/long, then shuffle so arrival order != length order
        steps.append(short_steps if i % 2 == 0 else long_steps)
    combined = list(zip(data, steps))
    rng.shuffle(combined)
    data_shuffled, steps_shuffled = zip(*combined)
    return list(data_shuffled), list(steps_shuffled)
