# Implementing Multi-LoRA PPO for Continual Learning Locally

This guide details how to build a custom Multi-LoRA Reinforcement Learning from Human Feedback (RLHF) stack on your local PC using Hugging Face `TRL` and `PEFT`. This replicates the structural benefits of frameworks like MinT or SkyRL—allowing multiple concurrent RL experiments to share a single base model without custom CUDA kernels.

## 1. VRAM & Hardware Math (Why this works locally)

In standard Single-Tenant PPO, you need 4 models loaded in VRAM:
1. **Actor Model** (Policy being trained)
2. **Reference Model** (Frozen baseline to prevent the actor from deviating too far)
3. **Reward Model** (Scores the rollout)
4. **Value Model** (Predicts future rewards)

If you have 8 jobs running sequentially, you are constantly loading and unloading these heavy weights.

**The Multi-LoRA Hack:**
You load **ONE frozen Base Model** (`SmolLM2-135M` takes ~270MB in bf16). 
- The **Reference Model** is just the frozen Base Model.
- The **Actor Models** are just 8 different LoRA adapters attached to the Base Model. 
- The **Value Models** can either share a value head or be 8 separate LoRA adapters + a value head.
- The **Reward Model** for GSM8K isn't a neural network; it's a programmatic string-matching function (e.g., checking if the generated text contains the correct math answer).

Because LoRA adapters are tiny (a few Megabytes each), you can easily fit the base model + 8 Actor LoRAs + 8 Value LoRAs + optimizer states into a standard 16GB/24GB local GPU.

---

## 2. Setting Up the Multi-LoRA Base

Instead of using `PPOTrainer` out-of-the-box (which assumes 1 model = 1 job), you will manually construct the multi-adapter model. TRL provides `AutoModelForCausalLMWithValueHead` which adds the value head required for PPO.

```python
import torch
from peft import LoraConfig
from trl import AutoModelForCausalLMWithValueHead
from transformers import AutoTokenizer

model_id = "HuggingFaceTB/SmolLM2-135M"
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 1. Load the unified frozen base model with a Value Head
shared_model = AutoModelForCausalLMWithValueHead.from_pretrained(
    model_id, 
    device_map="cuda", 
    torch_dtype=torch.bfloat16,
    peft_config=None # Don't pass config yet, we manually add them
)

# 2. Define the LoRA configuration
lora_config = LoraConfig(
    r=8, 
    lora_alpha=16, 
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM"
)

# 3. Inject 8 separate adapters for the 8 concurrent jobs
for job_id in range(8):
    shared_model.add_adapter(lora_config, adapter_name=f"job_{job_id}")

# 4. Load a frozen reference model (no adapters)
ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(
    model_id, 
    device_map="cuda", 
    torch_dtype=torch.bfloat16
)
ref_model.eval()
```

---

## 3. Dataset Preparation: GSM8K

GSM8K is a dataset of math word problems. Since you are using PPO, your "Reward Model" is completely programmatic. You do not need to train a separate LLM to give rewards; you just check if the model's final output matches the GSM8K answer.

```python
from datasets import load_dataset
import re

# Load dataset
dataset = load_dataset("openai/gsm8k", "main", split="train")

def format_prompt(example):
    # Prompt the model to think and answer
    prompt = f"Question: {example['question']}\nLet's think step by step.\nAnswer: "
    return {"prompt": prompt, "answer": example["answer"]}

dataset = dataset.map(format_prompt)

def calculate_reward(generated_text, true_answer):
    # Extract the final number from the generated text and true answer
    # If they match, reward = +1.0. If wrong, reward = -1.0.
    # (Simplified example, usually requires regex extraction)
    if extract_number(true_answer) in generated_text:
        return torch.tensor([1.0], device="cuda")
    return torch.tensor([-1.0], device="cuda")
```

---

## 4. Unbundling the PPO Loop for Custom Scheduling

The core of the "Multi-LoRA Time-Slicing" architecture is breaking down the monolithic RLHF loop into discrete functions that can be swapped and paused. 

You must manually write the three phases. By doing this, you avoid needing custom CUDA kernels—you simply use PEFT's `set_adapter()` to redirect the forward/backward passes to the correct job's weights.

### Phase 1: Rollout (Sample)
```python
def run_rollout(job_id, prompt_tensors):
    # Context switch instantly!
    shared_model.set_adapter(f"job_{job_id}")
    
    with torch.no_grad():
        response_tensors = shared_model.generate(
            prompt_tensors,
            max_new_tokens=128,
            pad_token_id=tokenizer.eos_token_id
        )
    return response_tensors
```

### Phase 2: Compute Rewards
```python
def get_rewards(job_id, response_texts, ground_truths):
    # This phase doesn't even need the model, just CPU/Regex
    rewards = [calculate_reward(gen, truth) for gen, truth in zip(response_texts, ground_truths)]
    return rewards
```

### Phase 3: Train (Forward/Backward)
```python
from trl import PPOTrainer, PPOConfig

# Initialize 8 separate PPOTrainers (one for each job)
# They share the SAME underlying `shared_model` and `ref_model`!
ppo_trainers = {}
for i in range(8):
    config = PPOConfig(batch_size=8, mini_batch_size=4, ... )
    ppo_trainers[i] = PPOTrainer(config, shared_model, ref_model, tokenizer)

def run_train_step(job_id, prompt_tensors, response_tensors, rewards):
    # Context switch again!
    shared_model.set_adapter(f"job_{job_id}")
    
    trainer = ppo_trainers[job_id]
    
    # TRL handles the PPO loss computation, advantage estimation, and backprop
    stats = trainer.step(prompt_tensors, response_tensors, rewards)
    return stats
```

---

## 5. Integrating Your RL Preemptive Scheduler

If you were using Trajectory's "Normal" approach, you would just loop over `run_rollout` and `run_train_step` in a `for` loop (Round-Robin).

To test your **Enhanced Approach**, you inject your trained RL agent here as the Orchestrator:

```python
jobs_state = initialize_8_jobs() # Track batches remaining, wait times, etc.

while not all_jobs_finished(jobs_state):
    
    # 1. Ask your pre-trained RL Cluster Scheduler what to do
    # (Extract features like queue depth, remaining iterations, etc.)
    features = extract_features_for_agent(jobs_state)
    action = rl_cluster_agent.select_action(features)
    
    # 2. The action tells you WHICH job gets the GPU next
    active_job_id = action.target_job
    
    # 3. Give that job a slice of time (e.g., 1 PPO Step)
    prompts, truths = sample_gsm8k_batch()
    
    responses = run_rollout(active_job_id, prompts)
    rewards = get_rewards(active_job_id, responses, truths)
    stats = run_train_step(active_job_id, prompts, responses, rewards)
    
    # 4. Update your simulation state
    update_job_progress(jobs_state, active_job_id)
```

### Summary of the Mechanism
By architecting the script this way, you achieve full Multi-LoRA functionality locally:
1. **Zero Context-Switch Overhead:** Because `shared_model` and `ref_model` never leave the GPU. `set_adapter` just redirects pointers internally.
2. **True PPO Mathematics:** You are using TRL's actual PPO mathematical implementation, rather than dummy loops.
3. **Custom Orchestration:** You completely control the scheduling sequence, proving that your RL agent minimizes average wait times compared to default frameworks.
