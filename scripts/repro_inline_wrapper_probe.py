from pathlib import Path
import sys
import ctypes
from ctypes import wintypes
from dotenv import load_dotenv


root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
load_dotenv(root.parent / ".env")

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)
kernel32.GetCurrentProcess.restype = wintypes.HANDLE
psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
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


def rss_mb():
    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
    ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.WorkingSetSize / 1024 / 1024


from psa.tool_box.PowerSystemAnalysis import PowerSystemAnalysis


print({"step": "start", "rss_mb": round(rss_mb(), 2)}, file=sys.__stdout__, flush=True)
sa = PowerSystemAnalysis()
print({"step": "after_init_object", "rss_mb": round(rss_mb(), 2)}, file=sys.__stdout__, flush=True)
sa.initModelAndCreateSACanvas(cloudpss_model="model/yuanxuefeng/IEEE39")
print({"step": "after_init_model", "rss_mb": round(rss_mb(), 2)}, file=sys.__stdout__, flush=True)
result = sa.power_flow_sample_simple_ramdom(
    flowJobName="SA_潮流计算",
    flowConfigname="SA_参数方案",
    P_low=1.0,
    P_high=1.0,
    V_low=1.0,
    V_high=1.0,
)
print({"step": "after_wrapper", "rss_mb": round(rss_mb(), 2), "result": result}, file=sys.__stdout__, flush=True)
print(
    {
        "pf_status": sa.pf_result.get("status"),
        "bus_rows": len(sa.pf_result.get("bus_result", [])),
        "branch_rows": len(sa.pf_result.get("acline_result", [])),
        "pf_rows": len(sa.pf_result.get("pf_setting", [])),
    },
    file=sys.__stdout__,
    flush=True,
)
