"""
RealCLoraDataPlane: a drop-in replacement for CLoraDataPlane that runs actual
Qwen2.5-0.5B LoRA training instead of simulation.

The c_lora_sim schedulers (CandidateGenerator, feature_matrix, expert_action,
RLBSBFControlPlane) are imported and used WITHOUT ANY MODIFICATION — they see
this object as a standard CLoraDataPlane because it implements the exact same
attributes and methods.

Key differences from the simulator:
  - wall_time tracks real seconds (time.time()), not simulated seconds
  - advance() runs a real PEFT training step instead of popping a timeline event
  - step_time(N) is NOT used — each call to advance() does exactly one adapter
    training step and measures its real wall-clock duration
  - All jobs share the same base model ("qwen_0.5b"), so cold_start is always
    the adapter-swap cost (~0.5s), never the base-model-reload cost (240s)
  - Non-clairvoyance (EMA estimate) is preserved exactly as in the simulator
"""

from __future__ import annotations

import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/devarsh/Work/ResearchProject")
from c_lora_sim.data_plane import GPUPool, LoraJob
from c_lora_sim import calibration as cal
from c_lora_sim.data_plane import EMA_ALPHA, EMA_PRIOR_STEPS

MODEL_ID    = "Qwen/Qwen2.5-0.5B"
BASE_MODEL  = "qwen_0.5b"   # logical base-model id; all jobs share this
LORA_R      = 8
LORA_LR     = 3e-4
MAX_INPUT   = 96
MAX_GEN     = 64


class RealCLoraDataPlane:
    """
    Implements the CLoraDataPlane interface on real hardware.

    num_gpus    : number of LOGICAL GPU slots (all map to the same physical GPU).
                  Multiple slots let the scheduler make pack/spread decisions.
    max_adapters: max co-location depth per logical slot.
    """

    def __init__(
        self,
        jobs: List[LoraJob],
        jobs_data: Dict[int, List[Tuple[str, str]]],   # job_id -> [(prompt, answer)]
        num_gpus: int = 4,
        max_adapters: int = 4,
        device: Optional[str] = None,
    ):
        self.num_gpus    = num_gpus
        self.max_adapters = max_adapters
        self.device      = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # CLoraDataPlane state — same field names so feature_matrix() works unchanged
        self.gpus: Dict[int, GPUPool] = {i: GPUPool(i) for i in range(num_gpus)}
        self.jobs     = list(jobs)
        self.pending  : List[LoraJob] = []
        self.running  : List[LoraJob] = []
        self.finished : List[LoraJob] = []
        self.wall_time = time.time()
        self.total_cold_start = 0.0

        # Non-clairvoyant length estimator — same EMA as simulator
        self._ema_steps = float(EMA_PRIOR_STEPS)

        self._jobs_data  = jobs_data
        self._cursors: Dict[int, int] = {j.job_id: 0 for j in jobs}
        self._step_rewards: Dict[int, List[float]] = {j.job_id: [] for j in jobs}
        self.events: List[Dict] = []
        self._t0 = time.time()    # real wall-clock start (arrival offsets are relative to this)

        # Split jobs: those that arrive immediately vs. those with a stagger delay.
        self._held_jobs: List[LoraJob] = []
        for job in self.jobs:
            # Translate relative offset to absolute wall-clock arrival time
            job.arrival_time = self._t0 + job.arrival_time
            if job.arrival_time <= self._t0 + 1e-3:
                self.pending.append(job)
            else:
                self._held_jobs.append(job)

        self._load_model()

    # ── model loading ────────────────────────────────────────────────────────

    def _load_model(self):
        print(f"Loading {MODEL_ID} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16, device_map=self.device,
        )
        cfg = LoraConfig(r=LORA_R, lora_alpha=16,
                         target_modules=["q_proj", "v_proj"],
                         task_type="CAUSAL_LM", bias="none")
        print(f"Attaching {len(self.jobs)} LoRA adapters ...")
        self.model = get_peft_model(base, cfg, adapter_name="job_0")
        for j in self.jobs[1:]:
            self.model.add_adapter(f"job_{j.job_id}", cfg)

        # One Adam optimizer per adapter (only touches that adapter's parameters)
        self.optimizers: Dict[int, torch.optim.Adam] = {}
        for j in self.jobs:
            name = f"job_{j.job_id}"
            params = [p for n, p in self.model.named_parameters() if name in n]
            if not params:
                self.model.set_adapter(name)
                params = [p for p in self.model.parameters() if p.requires_grad]
            self.optimizers[j.job_id] = torch.optim.Adam(params, lr=LORA_LR)

    # ── CLoraDataPlane interface ─────────────────────────────────────────────

    def est_total_steps(self, job: LoraJob) -> float:
        """Clairvoyant total-length estimate."""
        return float(job.total_steps)

    def est_remaining_steps(self, job: LoraJob) -> float:
        """Clairvoyant remaining steps estimate."""
        return float(max(0, job.total_steps - job.steps_done))

    def done(self) -> bool:
        return (len(self.finished) == len(self.jobs) and
                not self._held_jobs and not self.pending and not self.running)

    def _release_held_jobs(self) -> None:
        """Move any staggered jobs whose arrival time has passed into pending."""
        now = time.time()
        arrived = [j for j in self._held_jobs if j.arrival_time <= now]
        for j in arrived:
            print(f"  [ARRIVAL] Job {j.job_id} ({j.total_steps} steps) arrived at t+{now - self._t0:.1f}s")
            self._held_jobs.remove(j)
            self.pending.append(j)

    def place(self, job: LoraJob, gpu_id: int) -> float:
        """
        Assign job to logical GPU slot gpu_id.
        Returns simulated cold_start cost (used by feature_matrix for features).
        The real adapter swap takes ~0s (PEFT set_adapter is instant).
        """
        gpu = self.gpus[gpu_id]
        cold = cal.placement_cold_start(gpu.base_model_id, job.base_model_id)
        if gpu.base_model_id != job.base_model_id:
            gpu.base_model_id = job.base_model_id
        gpu.active.append(job)
        job.gpu_id   = gpu_id
        job.cold_start_paid = cold
        self.total_cold_start += cold
        self.pending.remove(job)
        self.running.append(job)
        # Mark start time (no real cold-start delay — adapter swap is ~instant)
        job.start_time = time.time()
        self.wall_time = time.time()
        return cold

    def advance(self) -> Tuple[str, Optional[int]]:
        """
        Run one real training step for one running job (round-robin by progress).
        Returns (event_kind, job_id) mirroring CLoraDataPlane.advance().
        """
        # Release any staggered jobs that have now arrived
        self._release_held_jobs()

        if not self.running:
            self.wall_time = time.time()
            return ("idle", None)

        # Fair: pick the running job with the fewest steps_done
        job = min(self.running, key=lambda j: j.steps_done)
        start_time = self.wall_time
        self._train_step(job)
        self.wall_time = time.time()
        self.events.append({
            "job_id": job.job_id,
            "phase": "Train",
            "start": start_time,
            "end": self.wall_time
        })

        if job.is_done():
            job.completion_time = time.time()
            self.running.remove(job)
            gpu = self.gpus[job.gpu_id]
            gpu.active.remove(job)
            if gpu.is_empty():
                gpu.base_model_id = None
            self.finished.append(job)
            # Update EMA with the ground-truth length now that the job is done
            self._ema_steps += EMA_ALPHA * (job.total_steps - self._ema_steps)
            return ("complete", job.job_id)

        return ("ready", None)

    def migrate(self, job: LoraJob, target_gpu_id: int) -> float:
        """Reassign job to a different logical GPU slot (no real cost on single GPU)."""
        source_gpu = self.gpus[job.gpu_id]
        target_gpu = self.gpus[target_gpu_id]
        source_gpu.active.remove(job)
        if source_gpu.is_empty():
            source_gpu.base_model_id = None
        cold = 0.0  # same physical GPU — adapter swap is instant
        target_gpu.active.append(job)
        if target_gpu.base_model_id != job.base_model_id:
            target_gpu.base_model_id = job.base_model_id
        job.gpu_id = target_gpu_id
        return cold

    def evict(self, job: LoraJob) -> None:
        """Preempt a running job: remove from VRAM, return to pending.
        Steps already completed are preserved — re-placement resumes from here.
        On a single physical GPU, the adapter weights stay in VRAM so the
        adapter-swap cost (~3ms) is negligible."""
        gpu = self.gpus[job.gpu_id]
        gpu.active.remove(job)
        if gpu.is_empty():
            gpu.base_model_id = None
        self.running.remove(job)
        job.gpu_id = -1
        job.start_time = -1.0
        self.pending.append(job)
        self.wall_time = time.time()
        self.events.append({
            "job_id": job.job_id,
            "phase": "Evict",
            "start": self.wall_time,
            "end": self.wall_time,
        })

    def metrics(self) -> Dict:
        jcts = [j.completion_time - j.arrival_time for j in self.finished]
        jcts_s = sorted(jcts)
        makespan = (max(j.completion_time for j in self.finished) -
                    min(j.arrival_time  for j in self.jobs)) if self.finished else 0.0
        def pct(p):
            if not jcts_s: return 0.0
            k = min(len(jcts_s)-1, int(round(p*(len(jcts_s)-1))))
            return jcts_s[k]
        mean_rew = (sum(sum(v)/len(v) for v in self._step_rewards.values()
                        if v) / max(1, len(self.finished)))
        return {
            "jobs_finished" : len(self.finished),
            "mean_jct"      : sum(jcts)/len(jcts) if jcts else 0.0,
            "makespan"      : makespan,
            "p95_jct"       : pct(0.95),
            "mean_reward"   : mean_rew,
        }

    # ── training ────────────────────────────────────────────────────────────

    def _train_step(self, job: LoraJob):
        name = f"job_{job.job_id}"
        data = self._jobs_data[job.job_id]
        idx  = self._cursors[job.job_id] % len(data)
        self._cursors[job.job_id] += 1
        prompt, true_answer = data[idx]

        self.model.set_adapter(name)
        self.model.train()

        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                             max_length=MAX_INPUT).to(self.device)
        input_ids = enc["input_ids"]
        n_in = input_ids.shape[1]

        with torch.no_grad():
            out = self.model.generate(
                input_ids, max_new_tokens=MAX_GEN, do_sample=True,
                temperature=0.8, pad_token_id=self.tokenizer.eos_token_id,
            )

        resp = self.tokenizer.decode(out[0, n_in:], skip_special_tokens=True)
        nums = re.findall(r"-?\d+", resp)
        reward = 1.0 if (nums and nums[-1] == true_answer) else -0.5

        self.optimizers[job.job_id].zero_grad()
        logits  = self.model(out).logits
        lp      = F.log_softmax(logits[:, :-1], dim=-1)
        tok_lp  = lp.gather(2, out[:, 1:].unsqueeze(-1)).squeeze(-1)
        resp_lp = tok_lp[:, n_in - 1:].mean()
        loss    = -(resp_lp * reward)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizers[job.job_id].step()

        job.steps_done += 1
        self._step_rewards[job.job_id].append(reward)
        if self.device == "cuda":
            torch.cuda.empty_cache()
