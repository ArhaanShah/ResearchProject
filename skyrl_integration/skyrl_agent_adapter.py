import torch
import torch.nn as nn
from typing import List, Dict, Any, Tuple

class SkyRLGATPPOAgent(nn.Module):
    """
    Adapter bridging our RL-BSBF brain with SkyRL's expected interface.
    """
    def __init__(self, input_dim: int = 128, action_dim: int = 3, num_nodes: int = 8):
        super().__init__()
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.num_nodes = num_nodes
        
        # Simple GAT placeholder for integration demo
        self.fc = nn.Linear(input_dim, 64)
        
        # Action heads
        self.placement_head = nn.Linear(64, num_nodes)
        self.subbatch_head = nn.Linear(64, 3) # 0.5x, 1.0x, 2.0x
        
    def _build_graph_from_queue(self, pending_queue: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Constructs the graph representation of the pending queue.
        Node Features: rank, estimated tokens, job_type
        Edges: base_model_id match
        """
        features = torch.zeros((len(pending_queue), self.input_dim))
        edges = []
        for i in range(len(pending_queue)):
            job_i = pending_queue[i]
            features[i, 0] = job_i.get("rank", 16)
            features[i, 1] = 1.0 if job_i.get("type") == "train" else 0.0
            
            for j in range(i + 1, len(pending_queue)):
                job_j = pending_queue[j]
                if job_i.get("base_model") == job_j.get("base_model"):
                    edges.append((i, j))
                    edges.append((j, i))
                    
        return {
            "features": features,
            "edges": edges
        }
        
    def select_action(self, pending_queue: List[Dict[str, Any]]) -> Tuple[List[int], List[float]]:
        """
        Forward pass predicting placement and sub-batch constraints.
        Returns:
            placement_actions: List of target node IDs
            sub_batch_actions: List of scalar multipliers (0.5, 1.0, 2.0)
        """
        if not pending_queue:
            return [], []
            
        graph_data = self._build_graph_from_queue(pending_queue)
        embeddings = torch.relu(self.fc(graph_data["features"]))
        
        # Placement
        placement_logits = self.placement_head(embeddings)
        placements = torch.argmax(placement_logits, dim=-1).tolist()
        
        # Sub-batch scale
        subbatch_logits = self.subbatch_head(embeddings)
        subbatch_idx = torch.argmax(subbatch_logits, dim=-1).tolist()
        scales = [0.5, 1.0, 2.0]
        sub_batches = [scales[idx] for idx in subbatch_idx]
        
        return placements, sub_batches
