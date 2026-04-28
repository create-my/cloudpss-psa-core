import gc
import os
import sys
import time
import ctypes
from ctypes import wintypes
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

load_dotenv(ROOT.parent / ".env")

from psa.tool_box.PowerSystemAnalysis import PowerSystemAnalysis  # noqa: E402

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)

kernel32.GetCurrentProcess.restype = wintypes.HANDLE
psapi.GetProcessMemoryInfo.argtypes = [
    wintypes.HANDLE,
    ctypes.c_void_p,
    wintypes.DWORD,
]
psapi.GetProcessMemoryInfo.restype = wintypes.BOOL


SIZE_T = ctypes.c_size_t


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", SIZE_T),
        ("WorkingSetSize", SIZE_T),
        ("QuotaPeakPagedPoolUsage", SIZE_T),
        ("QuotaPagedPoolUsage", SIZE_T),
        ("QuotaPeakNonPagedPoolUsage", SIZE_T),
        ("QuotaNonPagedPoolUsage", SIZE_T),
        ("PagefileUsage", SIZE_T),
        ("PeakPagefileUsage", SIZE_T),
        ("PrivateUsage", SIZE_T),
    ]


def rss_mb() -> float:
    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
    ok = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    )
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.WorkingSetSize / 1024 / 1024


def log(step: str) -> None:
    print(f"[DEBUG] {step} | rss_mb={rss_mb():.2f}", file=sys.__stdout__, flush=True)


def main() -> int:
    model = "model/yuanxuefeng/IEEE39"
    flow_job = "SA_潮流计算"
    flow_config = "SA_参数方案"

    log("start")
    sa = PowerSystemAnalysis()
    log("after_init_object")

    t0 = time.time()
    result = sa.initModelAndCreateSACanvas(cloudpss_model=model)
    log(f"after_init_model elapsed_s={time.time() - t0:.2f}")
    print(result, file=sys.__stdout__, flush=True)
    print(
        {
            "bus_keys": len(sa.bus_keys),
            "gen_keys": len(sa.gen_keys),
            "load_keys": len(sa.load_keys),
            "acline_keys": len(sa.acline_keys),
            "jobs": len(sa.project.jobs),
            "configs": len(sa.project.configs),
        },
        file=sys.__stdout__,
        flush=True,
    )

    seed = 12345
    log("before_randomize")
    pf_setting = sa.get_power_flow_sample_simple_ramdom(
        flowJobName=flow_job,
        flowConfigname=flow_config,
        seed=seed,
        low=1.0,
        high=1.0,
        V_low=1.0,
        V_high=1.0,
        p=0.0,
    )
    log("after_randomize_and_run")
    print({"pf_setting_rows": len(pf_setting)}, file=sys.__stdout__, flush=True)

    t1 = time.time()
    bus_raw = sa.runner.result.getBuses()
    log(f"after_getBuses elapsed_s={time.time() - t1:.2f}")
    print(
        {
            "bus_tables": len(bus_raw),
            "bus_columns": len(bus_raw[0]["data"]["columns"]) if bus_raw else None,
            "bus_rows": len(bus_raw[0]["data"]["columns"][0]["data"]) if bus_raw else None,
        },
        file=sys.__stdout__,
        flush=True,
    )

    t2 = time.time()
    branch_raw = sa.runner.result.getBranches()
    log(f"after_getBranches elapsed_s={time.time() - t2:.2f}")
    print(
        {
            "branch_tables": len(branch_raw),
            "branch_columns": len(branch_raw[0]["data"]["columns"]) if branch_raw else None,
            "branch_rows": len(branch_raw[0]["data"]["columns"][0]["data"]) if branch_raw else None,
        },
        file=sys.__stdout__,
        flush=True,
    )

    t3 = time.time()
    bus_result = sa.get_bus_all_pf_result()
    log(f"after_materialize_bus_result elapsed_s={time.time() - t3:.2f}")
    print({"bus_result_rows": len(bus_result)}, file=sys.__stdout__, flush=True)

    t4 = time.time()
    acline_result = sa.get_acline_all_pf_result()
    log(f"after_materialize_branch_result elapsed_s={time.time() - t4:.2f}")
    print({"acline_result_rows": len(acline_result)}, file=sys.__stdout__, flush=True)

    t5 = time.time()
    gen_ok = sa.get_gen_ph_P(bus_result)
    log(f"after_validate elapsed_s={time.time() - t5:.2f}")
    print({"gen_ok": gen_ok}, file=sys.__stdout__, flush=True)

    del bus_raw
    del branch_raw
    del bus_result
    del acline_result
    gc.collect()
    log("after_gc")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
