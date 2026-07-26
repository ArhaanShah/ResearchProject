import time
import torch
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, inject_adapter_in_model

def get_dummy_batch(tokenizer, device="cuda"):
    texts = ["Testing RL rollout and training " * 10]
    return tokenizer(texts, return_tensors="pt").to(device)

def simulate_rl_step(model, inputs):
    # Simulate Rollout (Sample)
    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=10)
    
    # Simulate Train (Forward + Backward)
    outputs = model(**inputs, labels=inputs["input_ids"])
    loss = outputs.loss
    loss.backward()
    
    # Simulate Weight Sync
    # optimizer.step() would happen here, we just zero grad
    model.zero_grad()

def run_benchmark():
    model_id = "HuggingFaceTB/SmolLM2-135M"  # Small model for local testing
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    inputs = get_dummy_batch(tokenizer, device)
    
    num_jobs = 4
    num_steps = 3
    
    print("\n--- Starting Single-Tenant (Serial) Benchmark ---")
    start_time = time.time()
    for job_idx in range(num_jobs):
        # In Single-Tenant, you load a dedicated model for each job
        print(f"Loading dedicated model for Job {job_idx+1}...")
        model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
        config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
        model = get_peft_model(model, config)
        
        for step in range(num_steps):
            simulate_rl_step(model, inputs)
            
        # Clean up to simulate freeing resources for the next tenant
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
            
    serial_time = time.time() - start_time
    print(f"Single-Tenant Total Time: {serial_time:.2f} seconds")
    
    print("\n--- Starting Multi-LoRA (Preemptive) Benchmark ---")
    start_time = time.time()
    print("Loading one shared base model...")
    shared_model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
    
    # Load all adapters into the shared model
    shared_model = get_peft_model(shared_model, config, adapter_name="job_0")
    for job_idx in range(1, num_jobs):
        shared_model.add_adapter(f"job_{job_idx}", config)
        
    for step in range(num_steps):
        # Time-slicing (Preemptive scheduling across jobs)
        for job_idx in range(num_jobs):
            shared_model.set_adapter(f"job_{job_idx}")
            simulate_rl_step(shared_model, inputs)
            
    multi_lora_time = time.time() - start_time
    print(f"Multi-LoRA Total Time: {multi_lora_time:.2f} seconds")
    
    print("\n--- Results ---")
    print(f"Time saved: {serial_time - multi_lora_time:.2f} seconds ({(serial_time/multi_lora_time):.2f}x speedup)")

if __name__ == "__main__":
    run_benchmark()
