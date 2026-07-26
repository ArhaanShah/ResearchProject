from typing import Dict, Any

class MockSkyRLTrainBackend:
    """
    Mocks the internal routing primitives of NovaSky-AI/SkyRL.
    """
    def __init__(self):
        self.dispatched_samplers = []
        self.dispatched_trainers = []

    def dispatch_sampler(self, client_id: str, node: int):
        print(f"[SkyRL Mock] Dispatching SAMPLER for client {client_id} to node {node}")
        self.dispatched_samplers.append({"client_id": client_id, "node": node})

    def dispatch_trainer(self, client_id: str, node: int, config: Dict[str, Any]):
        print(f"[SkyRL Mock] Dispatching TRAINER for client {client_id} to node {node}")
        print(f"             -> Config: {config}")
        self.dispatched_trainers.append({"client_id": client_id, "node": node, "config": config})
