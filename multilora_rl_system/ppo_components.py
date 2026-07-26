import torch
from trl import PPOTrainer, PPOConfig

class MultiLoraPPOManager:
    """
    Manages multiple PPOTrainers pointing to the same base model.
    """
    def __init__(self, shared_model, ref_model, tokenizer, num_jobs=8, device="cuda"):
        self.shared_model = shared_model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.device = device
        self.num_jobs = num_jobs
        
        self.trainers = {}
        # Basic PPO config tailored for local speed
        self.ppo_config = PPOConfig(
            batch_size=2,
            mini_batch_size=1,
            gradient_accumulation_steps=1,
            optimize_cuda_cache=True,
            ppo_epochs=1,
            learning_rate=1.41e-5
        )
        
        for job_idx in range(num_jobs):
            # Each job has its own trainer, but they all wrap `shared_model` and `ref_model`
            # This is fine because PPO primarily uses the active weights and optimizer state.
            # WARNING: True separate optimizer states for different adapters in TRL 
            # requires passing only the adapter parameters to the optimizer. TRL does this
            # if we switch active adapter before initialization, or we can just share the optim.
            self.shared_model.pretrained_model.set_adapter(f"job_{job_idx}")
            trainer = PPOTrainer(
                config=self.ppo_config,
                model=self.shared_model,
                ref_model=self.ref_model,
                tokenizer=self.tokenizer
            )
            self.trainers[job_idx] = trainer
            
    def run_rollout(self, job_idx, prompt_tensors):
        """
        Switches to the adapter and generates text.
        """
        self.shared_model.pretrained_model.set_adapter(f"job_{job_idx}")
        # prompt_tensors is a list of tensors for TRL
        response_tensors = []
        with torch.no_grad():
            for pt in prompt_tensors:
                pt = pt.to(self.device)
                resp = self.shared_model.generate(
                    pt.unsqueeze(0),
                    max_new_tokens=64,
                    pad_token_id=self.tokenizer.pad_token_id
                )
                # TRL expects just the new tokens
                response_tensors.append(resp.squeeze(0)[len(pt):])
        return response_tensors
        
    def run_train_step(self, job_idx, prompt_tensors, response_tensors, rewards):
        """
        Switches to adapter and runs the PPO forward/backward step.
        """
        self.shared_model.pretrained_model.set_adapter(f"job_{job_idx}")
        trainer = self.trainers[job_idx]
        
        # PPO step
        # TRL handles the advantage estimation, loss comp, and optimizer step
        stats = trainer.step(prompt_tensors, response_tensors, rewards)
        return stats
