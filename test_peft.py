import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

model_id = "HuggingFaceTB/SmolLM2-135M"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cuda", torch_dtype=torch.float16)

config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
model = get_peft_model(model, config, adapter_name="job_1")
model.add_adapter("job_2", config)

model.set_adapter("job_1")
print("Active:", model.active_adapter)
inputs = tokenizer("Hello", return_tensors="pt").to("cuda")
out1 = model(**inputs)

model.set_adapter("job_2")
print("Active:", model.active_adapter)
out2 = model(**inputs)
print("Done")
