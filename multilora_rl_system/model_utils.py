import torch
from transformers import AutoTokenizer
from trl import AutoModelForCausalLMWithValueHead
from peft import LoraConfig

def setup_multi_lora_model(model_id="Qwen/Qwen2.5-0.5B", num_jobs=8, device="cuda"):
    """
    Initializes a single base model and attaches multiple LoRA adapters.
    Returns the shared active model and a frozen reference model.
    """
    print(f"Loading {model_id} onto {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # TRL needs a pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    from transformers import AutoModelForCausalLM
    from peft import get_peft_model
    
    # 1. Load the core base model
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map=device,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32,
    )
    
    # 2. Define standard LoRA config for Causal LM
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM"
    )
    
    # 3. Add adapters via PEFT
    print(f"Injecting {num_jobs} separate LoRA adapters...")
    peft_model = get_peft_model(base_model, lora_config, adapter_name="job_0")
    for job_idx in range(1, num_jobs):
        peft_model.add_adapter(f"job_{job_idx}", lora_config)
        
    # 4. Wrap with TRL Value Head
    shared_model = AutoModelForCausalLMWithValueHead(peft_model)
    shared_model.is_peft_model = True
    
    # 5. Load the frozen reference model
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(
        model_id,
        device_map=device,
        torch_dtype=shared_model.pretrained_model.dtype
    )
    ref_model.eval()
    
    return tokenizer, shared_model, ref_model
