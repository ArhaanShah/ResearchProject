from typing import Dict, Any, List
from skyrl_integration.skyrl_agent_adapter import SkyRLGATPPOAgent

class RLBSBFSkyRLMiddleware:
    def __init__(self, backend_mock=None):
        self.backend = backend_mock
        self.agent = SkyRLGATPPOAgent(input_dim=128, action_dim=3, num_nodes=8)
        self.pending_queue: List[Dict[str, Any]] = []

    def on_client_request(self, client_id: str, job_type: str, lora_config: Any):
        """
        Intercepts incoming multi-tenant jobs from the Tinker API.
        Instead of immediate FIFO execution, places them into our holding queue.
        """
        self.pending_queue.append({
            "client_id": client_id,
            "type": job_type,
            "base_model": getattr(lora_config, "base_model", "Llama-3"),
            "rank": getattr(lora_config, "r", 16)
        })
        
    def _override_batch_config(self, sub_batch_scale: float) -> Dict[str, Any]:
        """
        Adjusts the micro_batch_size to free up compute for samplers.
        Gradient accumulation steps should be scaled inversely to keep effective batch size constant.
        """
        base_micro_batch = 16
        base_grad_accum = 4
        
        # Scale micro-batch
        new_micro_batch = max(1, int(base_micro_batch * sub_batch_scale))
        
        # Scale gradient accumulation inversely
        # If micro batch halves, we must double grad accumulation to keep global batch same
        new_grad_accum = max(1, int(base_grad_accum / sub_batch_scale))
        
        return {
            "micro_batch_size": new_micro_batch,
            "gradient_accumulation_steps": new_grad_accum
        }

    def schedule_next_cycle(self):
        """
        Runs every 500ms or triggered by engine tick.
        Dispatches natively through SkyRL routing primitives.
        """
        if not self.pending_queue:
            return
            
        placement_actions, sub_batch_actions = self.agent.select_action(self.pending_queue)
        
        for job, target_node, sub_batch_scale in zip(self.pending_queue, placement_actions, sub_batch_actions):
            if job["type"] == "sample":
                # Inject directly into vLLM SGMV execution pool on that node
                if self.backend:
                    self.backend.dispatch_sampler(job["client_id"], node=target_node)
            elif job["type"] == "train":
                # Override sub-batch config to handle sampler/trainer contention
                optimized_config = self._override_batch_config(sub_batch_scale)
                if self.backend:
                    self.backend.dispatch_trainer(job["client_id"], node=target_node, config=optimized_config)
                
        # Clear queue once dispatched
        self.pending_queue.clear()
