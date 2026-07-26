from typing import Any
from skyrl_integration.skyrl_middleware import RLBSBFSkyRLMiddleware
from skyrl_integration.mock_backend import MockSkyRLTrainBackend

class DummyLoraConfig:
    def __init__(self, base_model, r):
        self.base_model = base_model
        self.r = r

def run_integration_test():
    print("Initializing SkyRL Middleware with Mock Backend...")
    mock_backend = MockSkyRLTrainBackend()
    middleware = RLBSBFSkyRLMiddleware(backend_mock=mock_backend)
    
    print("\nSimulating Tinker API Requests...")
    # Simulate a burst of requests
    middleware.on_client_request("client_1", "train", DummyLoraConfig("Llama-3", 16))
    middleware.on_client_request("client_2", "train", DummyLoraConfig("Qwen-2.5", 32))
    middleware.on_client_request("client_3", "sample", DummyLoraConfig("Llama-3", 16))
    middleware.on_client_request("client_4", "sample", DummyLoraConfig("Llama-3", 16))
    
    print(f"Pending Queue Size: {len(middleware.pending_queue)}")
    assert len(middleware.pending_queue) == 4
    
    print("\nTriggering Scheduler Cycle...")
    middleware.schedule_next_cycle()
    
    print(f"\nPending Queue Size After Cycle: {len(middleware.pending_queue)}")
    assert len(middleware.pending_queue) == 0
    
    print(f"Total Dispatched Samplers: {len(mock_backend.dispatched_samplers)}")
    print(f"Total Dispatched Trainers: {len(mock_backend.dispatched_trainers)}")
    assert len(mock_backend.dispatched_samplers) == 2
    assert len(mock_backend.dispatched_trainers) == 2
    
    print("\nIntegration Test Passed!")

if __name__ == "__main__":
    run_integration_test()
