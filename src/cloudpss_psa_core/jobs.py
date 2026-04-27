from __future__ import annotations

import time


def wait_for_completion(job, *, job_name: str, timeout: int = 300, interval: int = 2) -> None:
    start = time.time()
    while True:
        status = job.status()
        if status == 1:
            return
        if status == 2:
            raise RuntimeError(f"{job_name} job failed")
        if time.time() - start > timeout:
            raise TimeoutError(f"{job_name} job timed out")
        time.sleep(interval)
