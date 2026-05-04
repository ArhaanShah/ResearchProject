from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from gpu_env.job import DDLJob


@dataclass
class GPU:
    gpu_id: int
    node_id: int
    job1: Optional[DDLJob] = None
    job2: Optional[DDLJob] = None

    def is_free(self) -> bool:
        return self.job1 is None

    def has_one_job(self) -> bool:
        return self.job1 is not None and self.job2 is None

    def is_full(self) -> bool:
        return self.job1 is not None and self.job2 is not None


class GPUCluster:
    def __init__(self, num_servers: int, gpus_per_server: int):
        self.num_servers = num_servers
        self.gpus_per_server = gpus_per_server
        self.gpus = [
            GPU(gpu_id=i, node_id=i // gpus_per_server)
            for i in range(num_servers * gpus_per_server)
        ]
        self._job_to_gpu_ids: Dict[int, List[int]] = {}

    @property
    def free_gpus(self) -> List[GPU]:
        return [gpu for gpu in self.gpus if gpu.is_free()]

    @property
    def occupied_by_one_job(self) -> List[GPU]:
        return [gpu for gpu in self.gpus if gpu.has_one_job()]

    def reset(self) -> None:
        for gpu in self.gpus:
            gpu.job1 = None
            gpu.job2 = None
        self._job_to_gpu_ids.clear()

    def get_gpu(self, gpu_id: int) -> GPU:
        return self.gpus[gpu_id]

    def get_job_gpu_ids(self, job: DDLJob) -> List[int]:
        return list(self._job_to_gpu_ids.get(job.job_id, []))

    def assign_solo(self, job: DDLJob, gpu_ids: List[int], start_time: float = 0.0) -> None:
        for gpu_id in gpu_ids:
            gpu = self.get_gpu(gpu_id)
            assert gpu.is_free(), f"GPU {gpu_id} is not free"
            gpu.job1 = job
        job.assigned_gpus = list(gpu_ids)
        job.start_time = start_time if job.start_time < 0 else job.start_time
        self._job_to_gpu_ids[job.job_id] = list(gpu_ids)

    def assign_shared(
        self,
        new_job: DDLJob,
        partner_job: DDLJob,
        partner_gpus: List[int],
        sub_batch: int,
        partner_sub_batch: int,
        xi_new: float,
        xi_partner: float,
        start_time: float = 0.0,
    ) -> None:
        partner_job.advance_progress(start_time)
        for gpu_id in partner_gpus:
            gpu = self.get_gpu(gpu_id)
            assert gpu.job1 is partner_job, "Sharing requires an occupied-by-one GPU"
            gpu.job2 = new_job

        new_job.assigned_gpus = list(partner_gpus)
        new_job.sharing_partner = partner_job
        new_job.sub_batch_size = sub_batch
        new_job.xi_self = xi_new
        new_job.xi_partner = xi_partner
        new_job.start_time = start_time if new_job.start_time < 0 else new_job.start_time

        if partner_job.sharing_partner is None:
            partner_job.sharing_partner = new_job
        partner_job.sub_batch_size = max(1, min(int(partner_sub_batch), int(partner_job.batch_size)))
        partner_job.xi_self = xi_partner
        partner_job.last_update_time = start_time

        self._job_to_gpu_ids[new_job.job_id] = list(partner_gpus)

    def release_job(self, job: DDLJob) -> None:
        gpu_ids = self._job_to_gpu_ids.pop(job.job_id, [])
        for gpu_id in gpu_ids:
            gpu = self.get_gpu(gpu_id)
            if gpu.job1 is job:
                gpu.job1 = None
                gpu.job2 = None
            elif gpu.job2 is job:
                gpu.job2 = None
        job.assigned_gpus = []
        job.sharing_partner = None
        job.sub_batch_size = None
        job.xi_self = 1.0
        job.xi_partner = 1.0

    def snapshot(self) -> Dict[str, int]:
        return {
            "free": len(self.free_gpus),
            "occupied_by_one": len(self.occupied_by_one_job),
            "full": sum(1 for gpu in self.gpus if gpu.is_full()),
        }