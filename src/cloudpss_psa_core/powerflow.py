from __future__ import annotations

from .jobs import wait_for_completion
from .tables import table_rows


def run_powerflow_tables(model):
    job = model.runPowerFlow()
    wait_for_completion(job, job_name="Power-flow")
    result = job.result
    return table_rows(result.getBuses()[0]), table_rows(result.getBranches()[0])
