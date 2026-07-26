import torch
from datasets import load_dataset
import re

def extract_answer(text):
    """
    Extracts the numerical answer from the GSM8K format.
    GSM8K answers end with '#### <number>'
    """
    match = re.search(r'####\s*(-?\d+)', text)
    if match:
        return match.group(1)
    return None

def format_prompt(example):
    """
    Formats the GSM8K question into a prompt for the model.
    """
    prompt = f"Question: {example['question']}\nLet's think step by step.\nAnswer: "
    answer = extract_answer(example['answer'])
    return {"prompt": prompt, "true_answer": answer}

def get_gsm8k_subset(tokenizer, num_samples=100):
    """
    Loads a subset of GSM8K and formats it for RLHF.
    """
    print(f"Loading {num_samples} samples from GSM8K...")
    dataset = load_dataset("openai/gsm8k", "main", split="train")
    
    # We just take a deterministic subset for speed
    dataset = dataset.select(range(num_samples))
    dataset = dataset.map(format_prompt)
    
    # Tokenize prompts
    def tokenize(example):
        example["input_ids"] = tokenizer.encode(example["prompt"])
        return example
        
    dataset = dataset.map(tokenize)
    dataset.set_format(type="torch", columns=["input_ids", "true_answer", "prompt"])
    return dataset

def create_job_batches(dataset, batch_size=4):
    """
    Splits the dataset into batches for PPO steps.
    """
    batches = []
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i:i+batch_size]
        # Pad the input_ids to the max length in this batch
        max_len = max(len(ids) for ids in batch["input_ids"])
        padded_ids = []
        for ids in batch["input_ids"]:
            # Pad left for decoder-only generation
            pad_len = max_len - len(ids)
            padded = [0] * pad_len + ids.tolist() # Assuming tokenizer pad token is 0 or handled later
            padded_ids.append(padded)
            
        batches.append({
            "input_ids": torch.tensor(padded_ids),
            "true_answer": batch["true_answer"],
            "prompt": batch["prompt"]
        })
    return batches
