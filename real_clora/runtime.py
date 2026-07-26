"""
Real multi-LoRA training runtime for Qwen2.5-0.5B on a single GPU.

Each "job" is one LoRA adapter fine-tuned on a GSM8K subset via REINFORCE.
The runtime tracks per-job state (steps_done, wall-clock times) and exposes
the same interface used by the c_lora_sim schedulers so the scheduling logic
transfers directly.

Hardware note: standard PEFT runs adapters sequentially (N x solo time, no
SGMV batching). The scheduler's value here is job ORDERING (SRPT reduces mean
JCT), not N-packing throughput (which requires the vLLM SGMV kernel).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen2.5-0.5B"
LORA_R   = 8
LORA_LR  = 3e-4
MAX_NEW_TOKENS = 64
MAX_INPUT_LEN  = 96   # keep short to save VRAM


@dataclass
class LoraJob:
    job_id: int
    adapter_name: str
    total_steps: int
    arrival_time: float
    data: list          # list of (prompt_str, answer_str) tuples

    steps_done: int   = 0
    start_time: float = -1.0
    completion_time: float = -1.0
    total_reward: float = 0.0

    def remaining_steps(self) -> int:
        return max(0, self.total_steps - self.steps_done)

    def is_done(self) -> bool:
        return self.steps_done >= self.total_steps

    def jct(self) -> float:
        if self.completion_time < 0:
            return -1.0
        return self.completion_time - self.arrival_time

    def mean_reward(self) -> float:
        return self.total_reward / max(1, self.steps_done)


class MultiLoraRuntime:
    """
    Qwen2.5-0.5B + N LoRA adapters (one per job).
    Provides step(job_id) to run one REINFORCE training step.
    """

    def __init__(
        self,
        jobs_data: List[List[tuple]],   # jobs_data[i] = list of (prompt, answer)
        total_steps_per_job: Optional[int] = 10,  # None = set per-job after init
        stagger_arrivals: bool = False,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        num_jobs = len(jobs_data)

        print(f"Loading {MODEL_ID} ...")
        dtype = torch.float16  # fp16 for 3GB GPU
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=dtype, device_map=self.device,
        )

        lora_cfg = LoraConfig(
            r=LORA_R, lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
            bias="none",
        )
        print(f"Attaching {num_jobs} LoRA adapters ...")
        self.model = get_peft_model(base, lora_cfg, adapter_name="job_0")
        for i in range(1, num_jobs):
            self.model.add_adapter(f"job_{i}", lora_cfg)

        # Per-adapter optimizers — only touch that adapter's parameters.
        self.optimizers: Dict[int, torch.optim.Adam] = {}
        for i in range(num_jobs):
            name = f"job_{i}"
            params = [p for n, p in self.model.named_parameters()
                      if name in n and p.requires_grad]
            if not params:
                # Fallback: collect all trainable params while active
                self.model.set_adapter(name)
                params = [p for p in self.model.parameters() if p.requires_grad]
            self.optimizers[i] = torch.optim.Adam(params, lr=LORA_LR)

        now = time.time()
        default_steps = total_steps_per_job if total_steps_per_job is not None else 10
        self.jobs: List[LoraJob] = []
        for i, data in enumerate(jobs_data):
            arrival = now + (i * 2.0 if stagger_arrivals else 0.0)
            self.jobs.append(LoraJob(
                job_id=i,
                adapter_name=f"job_{i}",
                total_steps=default_steps,
                arrival_time=arrival,
                data=data,
            ))

        self._data_cursors = [0] * num_jobs

    # ------------------------------------------------------------------ state
    def pending(self) -> List[LoraJob]:
        """Jobs that have arrived and are not yet finished."""
        now = time.time()
        return [j for j in self.jobs if j.arrival_time <= now and not j.is_done()]

    def finished(self) -> List[LoraJob]:
        return [j for j in self.jobs if j.is_done()]

    def done(self) -> bool:
        return all(j.is_done() for j in self.jobs)

    # --------------------------------------------------------------- training
    def step(self, job_id: int) -> Dict[str, float]:
        """
        Run one REINFORCE training step for job_id.
        Returns dict: loss, reward, step_time_s, steps_done.
        """
        job = self.jobs[job_id]
        if job.is_done():
            raise ValueError(f"job {job_id} already done")

        if job.start_time < 0:
            job.start_time = time.time()

        prompt, true_answer = self._next_sample(job_id)
        t0 = time.time()

        self.model.set_adapter(job.adapter_name)
        self.model.train()

        enc = self.tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=MAX_INPUT_LEN, padding=False,
        ).to(self.device)
        input_ids = enc["input_ids"]
        input_len = input_ids.shape[1]

        # Generate response (no grad — just sampling)
        with torch.no_grad():
            out = self.model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.8,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        response_ids = out[:, input_len:]
        response_text = self.tokenizer.decode(response_ids[0], skip_special_tokens=True)

        reward = _score_gsm8k(response_text, true_answer)

        # REINFORCE: forward pass over full sequence, loss on response tokens only
        self.optimizers[job_id].zero_grad()
        logits = self.model(out).logits          # [1, seq, vocab]
        log_probs = F.log_softmax(logits[:, :-1], dim=-1)
        token_lp = log_probs.gather(2, out[:, 1:].unsqueeze(-1)).squeeze(-1)
        resp_lp = token_lp[:, input_len - 1:].mean()  # average over response

        # Subtract a simple baseline (0.0) to reduce variance
        loss = -(resp_lp * (reward - 0.0))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizers[job_id].step()

        step_time = time.time() - t0
        job.steps_done += 1
        job.total_reward += reward
        if job.is_done():
            job.completion_time = time.time()

        if self.device == "cuda":
            torch.cuda.empty_cache()

        return {
            "loss": float(loss.item()),
            "reward": float(reward),
            "step_time_s": step_time,
            "steps_done": job.steps_done,
        }

    # ---------------------------------------------------------------- metrics
    def metrics(self) -> Dict[str, float]:
        done_jobs = self.finished()
        if not done_jobs:
            return {"mean_jct": 0.0, "makespan": 0.0, "jobs_finished": 0}
        jcts = [j.jct() for j in done_jobs]
        makespan = max(j.completion_time for j in done_jobs) - min(j.arrival_time for j in self.jobs)
        return {
            "jobs_finished": len(done_jobs),
            "mean_jct": sum(jcts) / len(jcts),
            "min_jct": min(jcts),
            "max_jct": max(jcts),
            "makespan": makespan,
            "mean_reward": sum(j.mean_reward() for j in done_jobs) / len(done_jobs),
        }

    # --------------------------------------------------------------- internal
    def _next_sample(self, job_id: int):
        data = self.jobs[job_id].data
        idx = self._data_cursors[job_id] % len(data)
        self._data_cursors[job_id] += 1
        return data[idx]


# ------------------------------------------------------------------ reward
def _score_gsm8k(response: str, true_answer: str) -> float:
    import re
    nums = re.findall(r"-?\d+", response)
    if not nums:
        return -0.5
    return 1.0 if nums[-1] == true_answer else -0.5
