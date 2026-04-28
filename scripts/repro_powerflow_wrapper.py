import ctypes
import gc
import os
import sys
import time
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
    print(
        {
            "step": step,
            "rss_mb": round(rss_mb(), 2),
            "ts": round(time.time(), 3),
        },
        file=sys.__stdout__,
        flush=True,
    )


def main() -> int:
    model = os.getenv("PSA_DEBUG_MODEL", "model/yuanxuefeng/IEEE39")
    flow_job = os.getenv("PSA_DEBUG_FLOW_JOB", "SA_潮流计算")
    flow_config = os.getenv("PSA_DEBUG_FLOW_CONFIG", "SA_参数方案")

    log("start")
    sa = PowerSystemAnalysis()
    log("after_init_object")

    init_message = sa.initModelAndCreateSACanvas(cloudpss_model=model)
    log("after_init_model")
    print(init_message, file=sys.__stdout__, flush=True)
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

    result = sa.power_flow_sample_simple_ramdom(
        flowJobName=flow_job,
        flowConfigname=flow_config,
        P_low=1.0,
        P_high=1.0,
        V_low=1.0,
        V_high=1.0,
    )
    log("after_power_flow_sample_simple_ramdom")
    print(result, file=sys.__stdout__, flush=True)

    if sa.pf_result is not None:
        print(
            {
                "pf_status": sa.pf_result.get("status"),
                "pf_setting_rows": len(sa.pf_result.get("pf_setting", [])),
                "bus_rows": len(sa.pf_result.get("bus_result", [])),
                "branch_rows": len(sa.pf_result.get("acline_result", [])),
            },
            file=sys.__stdout__,
            flush=True,
        )

    gc.collect()
    log("after_gc")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
