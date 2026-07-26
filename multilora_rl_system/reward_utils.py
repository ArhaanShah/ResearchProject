import torch
import re

def extract_generated_number(text):
    """
    Extracts the last number from the generated text.
    """
    numbers = re.findall(r'-?\d+', text)
    if numbers:
        return numbers[-1]
    return None

def compute_rewards(generated_texts, true_answers, device="cuda"):
    """
    Computes rewards for a batch.
    If the generated text contains the true answer (or the extracted number matches), +1.0.
    Else, -1.0.
    """
    rewards = []
    for gen, truth in zip(generated_texts, true_answers):
        if truth is None:
            rewards.append(0.0) # Invalid true answer in dataset
            continue
            
        gen_number = extract_generated_number(gen)
        # Check if exact match of the extracted number, or if the truth is somewhere in the text
        if gen_number == truth or (truth in gen):
            rewards.append(1.0)
        else:
            rewards.append(-1.0)
            
    return [torch.tensor(r, device=device) for r in rewards]
