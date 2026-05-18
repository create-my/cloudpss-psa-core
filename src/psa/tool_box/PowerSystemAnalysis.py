"""
电力系统分析模块 (PowerSystemAnalysis)

本模块提供电力系统的全面分析功能，包括潮流计算、暂态稳定性分析、
N-1故障分析、数据采样和结果保存等功能。
"""

import gc
import threading
import uuid
import cloudpss
from datetime import datetime
import os
import time
import json
import numpy as np
import plotly.graph_objects as go
from .S_S_SyncComp import S_S_SyncComp
import random
import h5py
from typing import Annotated, Optional, List, Dict, Tuple, Any
from minio import Minio

from pydantic import Field
from psa.utils.SaveToMinIO import (
    upload_plotly_to_minio,
    upload_plotly_html_to_minio,
    upload_json_to_minio,
    save_flow_to_hdf5_minio,
    save_emt_to_hdf5_minio
)
from psa.utils.SaveToLocal import (
    upload_plotly_to_local,
    upload_plotly_html_to_local,
    upload_json_to_local,
    upload_csv_to_local,
    upload_text_to_local,
    save_emt_to_hdf5_local,
    save_flow_to_hdf5_local,
)
from dotenv import load_dotenv
import hashlib
import logging

# 获取当前模块的 logger
logger = logging.getLogger(__name__)

load_dotenv()


# ==================== 常量定义 ====================
class AnalysisConstants:
    """集中管理电力系统分析的所有魔术数字和配置常量"""

    # 电压限制
    VOLTAGE_MIN_NORMAL = float(os.getenv('PSA_VOLTAGE_MIN_NORMAL', '0.95'))
    VOLTAGE_MAX_NORMAL = float(os.getenv('PSA_VOLTAGE_MAX_NORMAL', '1.05'))
    VOLTAGE_MIN_STRICT = float(os.getenv('PSA_VOLTAGE_MIN_STRICT', '0.90'))
    VOLTAGE_MAX_STRICT = float(os.getenv('PSA_VOLTAGE_MAX_STRICT', '1.10'))
    VOLTAGE_LOW_THRESHOLD = float(os.getenv('PSA_VOLTAGE_LOW_THRESHOLD', '0.7'))
    VOLTAGE_LOW_DURATION_LIMIT = float(os.getenv('PSA_VOLTAGE_LOW_DURATION_LIMIT', '1.0'))  # 秒

    # 频率限制
    FREQUENCY_MIN = float(os.getenv('PSA_FREQUENCY_MIN', '49.0'))  # Hz
    FREQUENCY_MAX = float(os.getenv('PSA_FREQUENCY_MAX', '51.0'))  # Hz
    FREQUENCY_BASE = float(os.getenv('PSA_FREQUENCY_BASE', '50.0'))  # Hz

    # 功角限制
    POWER_ANGLE_DIFF_MAX = float(os.getenv('PSA_POWER_ANGLE_DIFF_MAX', '360.0'))  # 度

    # 故障相关参数
    FAULT_START_TIME_DEFAULT = float(os.getenv('PSA_FAULT_START_TIME_DEFAULT', '3.0'))  # 秒
    FAULT_CUT_TIME_MIN = float(os.getenv('PSA_FAULT_CUT_TIME_MIN', '0.08'))  # 秒
    FAULT_CUT_TIME_MAX = float(os.getenv('PSA_FAULT_CUT_TIME_MAX', '0.2'))  # 秒
    FAULT_TYPE_DEFAULT = int(os.getenv('PSA_FAULT_TYPE_DEFAULT', '7'))
    FAULT_TIME_NORMAL_STATE = int(os.getenv('PSA_FAULT_TIME_NORMAL_STATE', '9999'))  # 表示常态，不触发故障

    # 采样和仿真参数
    DEFAULT_SAMPLING_FREQ = int(os.getenv('PSA_DEFAULT_SAMPLING_FREQ', '100'))  # Hz
    RANDOM_SEED_MAX = int(os.getenv('PSA_RANDOM_SEED_MAX', '1000000'))
    WIND_TURBINE_POWER_FACTOR = float(os.getenv('PSA_WIND_TURBINE_POWER_FACTOR', '1.5'))

    # 迭代和重试限制
    MAX_POWER_FLOW_RETRIES = int(os.getenv('PSA_MAX_POWER_FLOW_RETRIES', '100'))
    POWER_FLOW_TIMEOUT_SECONDS = int(os.getenv('PSA_POWER_FLOW_TIMEOUT_SECONDS', '300'))  # 5分钟超时

    # HDF5路径模板
    HDF5_PATH_TEMPLATES = {
        "CF": os.getenv('PSA_HDF5_PATH_CF', 'HLB_CloudPSS/samples_{project_key}/fail.h5'),
        "CP": os.getenv('PSA_HDF5_PATH_CP', 'HLB_CloudPSS/samples_{project_key}/pass.h5'),
        "ZG": os.getenv('PSA_HDF5_PATH_ZG', 'HLB_CloudPSS/ZW_{project_key}/good_data.h5'),
        "ZB": os.getenv('PSA_HDF5_PATH_ZB', 'HLB_CloudPSS/ZW_{project_key}/bad_data.h5')
    }

    # MinIO路径模板
    MINIO_WAVEFORM_PATH_TEMPLATE = os.getenv('PSA_MINIO_WAVEFORM_PATH_TEMPLATE', 
                                              '{project_key}/n_1/Waveform/{year}/{month}/{day}/wave_{timestamp}_{uuid}.png')

    # 默认调整比例
    DEFAULT_VOLTAGE_ADJUST_RATIO = float(os.getenv('PSA_DEFAULT_VOLTAGE_ADJUST_RATIO', '0.1'))

    # 平衡机索引（通常是最后一个发电机）
    BALANCE_MACHINE_INDEX = int(os.getenv('PSA_BALANCE_MACHINE_INDEX', '-1'))


# ==================== 辅助函数 ====================

def _safe_get_env(key: str, default: Optional[str] = None) -> str:
    """
    安全获取环境变量

    Args:
        key: 环境变量名
        default: 默认值

    Returns:
        环境变量值

    Raises:
        RuntimeError: 如果环境变量不存在且没有默认值
    """
    value = os.getenv(key, default)
    if value is None:
        raise RuntimeError(f"环境变量 {key} 未设置")
    return value


def _env_flag(key: str, default: bool = False) -> bool:
    """Parse common boolean-like environment values."""
    value = os.getenv(key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value

    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off", ""}:
        return False
    return bool(value)


def _extract_source_value(value: Any, default: float = 0.0) -> float:
    """
    从字典中提取'source'值或直接转换为float

    Args:
        value: 可能是字典或数值
        default: 默认值

    Returns:
        提取的浮点数值
    """
    if value is None:
        return default
    if isinstance(value, dict):
        return float(value.get('source', default))
    return float(value)


def _generate_unique_path(
    project_key: str,
    base_path: str,
    file_prefix: str,
    file_extension: str = 'png',
    batch_id: Optional[str] = None
) -> str:
    """
    统一生成 MinIO 对象的存储路径
    
    逻辑：
    1. 如果提供 batch_id，文件名格式为: {batch_id}_{file_prefix}.{extension}
    2. 如果未提供，文件名格式为: {file_prefix}_{timestamp}_{uuid}.{extension}
    """
    now = datetime.now()
    
    if batch_id:
        # 批量模式：使用指定的 batch_id 保持文件关联性
        filename = f"{batch_id}_{file_prefix}.{file_extension}"
    else:
        # 唯一模式：生成带时间戳和随机位的唯一文件名
        timestamp = time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())
        unique_id = uuid.uuid4().hex[:6]
        filename = f"{file_prefix}_{timestamp}_{unique_id}.{file_extension}"

    # 构建统一的目录结构：项目/业务路径/年/月/日/文件名
    return f'{project_key}/{base_path}/{now.year}/{now.month}/{now.day}/{filename}'

def generate_unique_name(name: str, format: str = 'png') -> str:
    """
    生成带哈希的唯一文件名（保留兼容性）

    Args:
        name: 基础名称
        format: 文件格式

    Returns:
        唯一文件名
    """
    now = datetime.now()
    year = now.year
    month = now.month
    day = now.day

    timestamp = int(time.time() * 1000)
    raw_string = f"{name}_{timestamp}"
    unique_string = hashlib.md5(raw_string.encode()).hexdigest()

    return f"{year}/{month:02d}_{day:02d}/{name}_{unique_string}.{format}"


def _resolve_lightweight_mode(
    analysis_mode: str,
    freq: Optional[int],
    max_count: Optional[int],
    emt_end_time: Optional[float],
) -> Tuple[int, int, float]:
    presets = {
        "quick": {"freq": 20, "max_count": 4, "emt_end_time": 8.0},
        "balanced": {"freq": 50, "max_count": 8, "emt_end_time": 10.0},
        "detailed": {"freq": 100, "max_count": 12, "emt_end_time": 12.0},
    }
    if analysis_mode not in presets:
        raise ValueError(f"Unsupported analysis_mode: {analysis_mode}")

    preset = presets[analysis_mode]
    resolved_freq = preset["freq"] if freq is None else freq
    resolved_max_count = preset["max_count"] if max_count is None else max_count
    resolved_emt_end_time = preset["emt_end_time"] if emt_end_time is None else emt_end_time
    return resolved_freq, resolved_max_count, resolved_emt_end_time


def _infer_severity_level(si_value: float, violation_ratio: float) -> str:
    if si_value >= 1.0 or violation_ratio >= 0.75:
        return "severe"
    if si_value >= 0.6 or violation_ratio >= 0.5:
        return "high"
    if si_value >= 0.2 or violation_ratio > 0.0:
        return "medium"
    return "low"


def _normalize_voltage_level(value: Any) -> float:
    normalized = round(_extract_source_value(value), 6)
    if abs(normalized - round(normalized)) < 1e-6:
        return float(int(round(normalized)))
    return normalized


def _format_voltage_level(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:.6g}"


def _build_disturbance_conclusion_markdown(
    *,
    severity_level: str,
    si_value: float,
    valid_channel_count: int,
    screened_bus_count: int,
    violation_bus_count: int,
    fault_context: Dict[str, Any],
    lightweight_config: Dict[str, Any],
    bus_selection: Dict[str, Any],
    per_bus_summary: List[Dict[str, Any]],
) -> str:
    top_buses = [
        row for row in per_bus_summary
        if row["upper_violation"] or row["lower_violation"]
    ]
    top_buses = sorted(
        top_buses,
        key=lambda row: min(row["dv_upper_margin"], row["dv_lower_margin"]),
    )[:3]

    lines = [
        "# Disturbance Severity Analysis Summary",
        "",
        "## Overall Conclusion",
        "",
        f"- Severity level: `{severity_level}`",
        f"- SI: `{si_value:.4f}`",
        f"- Monitored buses: `{screened_bus_count}`",
        f"- Valid channels: `{valid_channel_count}`",
        f"- Buses with voltage limit violation: `{violation_bus_count}`",
        "",
        "## Fault Scenario",
        "",
        f"- Transmission key: `{fault_context.get('transKey')}`",
        f"- Side: `{fault_context.get('side')}`",
        f"- Fault start time: `{fault_context.get('fault_start_time')}` s",
        f"- Cut time: `{fault_context.get('cut_time')}` s",
        f"- Fault type index: `{fault_context.get('fault_type_index')}`",
        "",
        "## Lightweight Configuration",
        "",
        f"- Analysis mode: `{lightweight_config.get('analysis_mode')}`",
        f"- Sampling frequency: `{lightweight_config.get('freq')}` Hz",
        f"- Max bus count: `{lightweight_config.get('MaxCount')}`",
        f"- EMT end time: `{lightweight_config.get('emt_end_time')}` s",
        f"- CPU config: `n_cpu={lightweight_config.get('n_cpu')}`, `n_ele_cpu={lightweight_config.get('n_ele_cpu')}`",
        "",
        "## Bus Selection",
        "",
        f"- Mode: `{bus_selection.get('mode')}`",
        f"- Target voltage level: `{bus_selection.get('selected_voltage_level_label', 'N/A')}`",
        f"- Candidate buses at target level: `{bus_selection.get('candidate_bus_count', 'N/A')}`",
        f"- Selected buses: `{len(bus_selection.get('selected_bus_keys', []))}`",
        f"- Strategy: `{bus_selection.get('selection_reason', 'N/A')}`",
        "",
        "## Key Buses",
        "",
    ]

    if not top_buses:
        lines.append("- No voltage limit violations were detected in the monitored buses.")
    else:
        for row in top_buses:
            lines.append(
                f"- `{row['bus_label']}`: upper margin={row['dv_upper_margin']:.4f}, "
                f"lower margin={row['dv_lower_margin']:.4f}, valid={row['is_valid']}"
            )

    return "\n".join(lines) + "\n"


def _normalize_plot_export_format(format_name: Optional[str]) -> str:
    normalized = (format_name or "json").strip().lower()
    if normalized in {"json", "html", "png"}:
        return normalized
    return "json"


def _get_int_env(key: str, default: int) -> int:
    value = os.getenv(key)
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _downsample_xy(
    x_values: Any,
    y_values: Any,
    max_points: int,
) -> tuple[list[Any], list[Any]]:
    x_list = list(x_values) if x_values is not None else []
    y_list = list(y_values) if y_values is not None else []
    if max_points <= 0:
        return x_list, y_list

    point_count = min(len(x_list), len(y_list))
    if point_count <= max_points:
        return x_list[:point_count], y_list[:point_count]

    indices = np.linspace(0, point_count - 1, num=max_points, dtype=int)
    indices = np.unique(indices)
    return [x_list[index] for index in indices], [y_list[index] for index in indices]


def _prepare_plot_payload_for_export(
    plot_payload: Dict[str, Any],
    max_points_per_trace: int,
) -> Dict[str, Any]:
    payload_data = plot_payload.get("data", {})
    traces = payload_data.get("traces", [])

    export_traces = []
    for trace in traces:
        export_trace = dict(trace)
        x_values, y_values = _downsample_xy(
            trace.get("x"),
            trace.get("y"),
            max_points_per_trace,
        )
        export_trace["x"] = x_values
        export_trace["y"] = y_values
        export_traces.append(export_trace)

    export_payload = dict(plot_payload)
    export_payload["data"] = dict(payload_data)
    export_payload["data"]["traces"] = export_traces
    return export_payload


def _build_plotly_figure_from_payload(
    plot_payload: Dict[str, Any],
    max_points_per_trace: int,
):
    payload_data = plot_payload.get("data", {})
    figure = go.Figure()

    for trace in payload_data.get("traces", []):
        x_values, y_values = _downsample_xy(
            trace.get("x"),
            trace.get("y"),
            max_points_per_trace,
        )
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode=trace.get("mode", "lines"),
                name=trace.get("name"),
            )
        )

    figure.update_layout(
        title=payload_data.get("title"),
        xaxis_title="Time / s",
        yaxis_title="Value",
    )
    return figure


def _create_or_append_hdf5_dataset(
    group: h5py.Group,
    dataset_name: str,
    data: np.ndarray
) -> None:
    """
    在HDF5组中创建或追加数据集

    Args:
        group: HDF5组对象
        dataset_name: 数据集名称
        data: 要保存的数据
    """
    if dataset_name in group:
        dataset = group[dataset_name]
        old_shape = dataset.shape
        new_shape = (old_shape[0] + data.shape[0],) + dataset.shape[1:]
        dataset.resize(new_shape)
        dataset[old_shape[0]:] = data
    else:
        group.create_dataset(
            dataset_name,
            data=data,
            maxshape=(None,) + data.shape[1:],
            chunks=True
        )


# ==================== 主类 ====================

class PowerSystemAnalysis(S_S_SyncComp):
    """电力系统分析工具类"""

    def __init__(self):
        logger.info("[PowerSystemAnalysis] 初始化 PowerSystemAnalysis 实例")
        super(PowerSystemAnalysis, self).__init__()
        self.pf_result = None
        self.hdf5_writer = None  # Ray Actor 引用（如果在 Ray 环境中）
        self.batch_id = None  # 批次ID，用于批量仿真
        self.is_batch_mode = False  # 是否为批量仿真模式
        logger.info("[PowerSystemAnalysis] 初始化完成")

    def clear_runtime_state(
        self,
        clear_project: Annotated[bool, Field(description="是否同时清理已加载的项目对象和相关缓存")] = False,
    ) -> Dict[str, Any]:
        """
        清理当前分析实例中缓存的重对象，避免 MCP 常驻进程长期持有大内存。

        Returns:
            包含清理结果的字典。
        """
        logger.info(f"[clear_runtime_state] 开始清理运行时状态 - clear_project={clear_project}")

        released = {
            "runner": self.runner is not None,
            "pf_result": self.pf_result is not None,
            "project": bool(clear_project and getattr(self, "project", None)),
        }

        self.runner = None
        self.pf_result = None

        if clear_project:
            self.project = 0
            self.topo = None
            self.g = None
            self.current_canvas = None
            self.compLabelDict = {}
            self.channelPinDict = {}
            self.compLib = {}
            self.compCount = {}
            self.pos = {}
            self.initial_pf_setting = []
            self.bus_keys = np.array([])
            self.gen_keys = np.array([])
            self.load_keys = np.array([])
            self.acline_keys = np.array([])
            self.trans_keys = np.array([])
            self.gen_label = []
            self.channel_keys = np.array([])
            self.minio_client = None

        gc.collect()
        logger.info(f"[clear_runtime_state] 清理完成 - released={released}")
        return {"status": "success", "released": released, "clear_project": clear_project}

    def _summarize_bus_voltage_levels(self) -> List[Dict[str, Any]]:
        level_map: Dict[float, Dict[str, Any]] = {}
        for bus_key in self.bus_keys:
            bus_component = self.project.getComponentByKey(bus_key)
            voltage_level = _normalize_voltage_level(bus_component.args.get("VBase"))
            entry = level_map.setdefault(
                voltage_level,
                {
                    "voltage_level": voltage_level,
                    "voltage_level_label": f"{_format_voltage_level(voltage_level)} kV",
                    "count": 0,
                    "bus_keys": [],
                    "bus_labels": [],
                },
            )
            entry["count"] += 1
            entry["bus_keys"].append(bus_key)
            entry["bus_labels"].append(self._getBusLabel(bus_key))

        return sorted(
            level_map.values(),
            key=lambda item: (-item["count"], -item["voltage_level"]),
        )

    def _ensure_component_graph(self) -> None:
        if getattr(self, "g", None) is not None and getattr(self, "topo", None) is not None:
            return
        logger.info("[_ensure_component_graph] 正在构建拓扑图以执行关键母线筛选")
        self.refreshTopology()
        self.generateNetwork(show=False)

    def _rank_bus_keys_by_fault_proximity(
        self,
        trans_key: Optional[str],
        candidate_bus_keys: List[str],
    ) -> List[str]:
        if not candidate_bus_keys:
            return []

        fallback_keys = sorted(candidate_bus_keys, key=lambda key: (self._getBusLabel(key), key))
        if not trans_key:
            return fallback_keys

        try:
            self._ensure_component_graph()
            graph = self.g
            if graph is None:
                return fallback_keys

            trans_vertex_name = trans_key if str(trans_key).startswith("/") else f"/{trans_key}"
            source_vertex = graph.vs.find(name=trans_vertex_name)

            target_indices = []
            keyed_targets = []
            for bus_key in candidate_bus_keys:
                bus_vertex_name = bus_key if str(bus_key).startswith("/") else f"/{bus_key}"
                try:
                    bus_vertex = graph.vs.find(name=bus_vertex_name)
                except ValueError:
                    continue
                target_indices.append(bus_vertex.index)
                keyed_targets.append(bus_key)

            if not target_indices:
                return fallback_keys

            distances = graph.distances(source=[source_vertex.index], target=target_indices)[0]
            ranked = []
            unreachable = []
            for bus_key, distance in zip(keyed_targets, distances):
                item = (distance, self._getBusLabel(bus_key), bus_key)
                if np.isfinite(distance):
                    ranked.append(item)
                else:
                    unreachable.append(item)

            ranked.sort(key=lambda item: (item[0], item[1], item[2]))
            unreachable.sort(key=lambda item: (item[1], item[2]))
            ordered_keys = [item[2] for item in ranked + unreachable]
            remaining_keys = [key for key in fallback_keys if key not in ordered_keys]
            return ordered_keys + remaining_keys
        except Exception as exc:
            logger.warning(
                f"[_rank_bus_keys_by_fault_proximity] 无法按故障邻近度排序，回退到标签排序: {exc}",
                exc_info=True,
            )
            return fallback_keys

    def _resolve_default_bus_selection(
        self,
        fault_context: Dict[str, Any],
        max_count: int,
    ) -> Dict[str, Any]:
        voltage_levels = self._summarize_bus_voltage_levels()
        if not voltage_levels:
            raise RuntimeError("No bus voltage levels available in the current model")

        selected_level = voltage_levels[0]
        candidate_bus_keys = list(selected_level["bus_keys"])
        ranked_bus_keys = self._rank_bus_keys_by_fault_proximity(
            fault_context.get("transKey"),
            candidate_bus_keys,
        )
        selected_bus_keys = ranked_bus_keys[:max_count] if max_count is not None else ranked_bus_keys

        return {
            "mode": "auto_single_voltage_level",
            "selected_voltage_level": selected_level["voltage_level"],
            "selected_voltage_level_label": selected_level["voltage_level_label"],
            "candidate_bus_count": selected_level["count"],
            "selected_bus_keys": selected_bus_keys,
            "selected_bus_labels": [self._getBusLabel(key) for key in selected_bus_keys],
            "selection_reason": (
                "Automatically selected the single voltage level with the most buses in the model "
                "and prioritized buses nearest to the faulted transmission component."
            ),
            "available_voltage_levels": [
                {
                    "voltage_level": entry["voltage_level"],
                    "voltage_level_label": entry["voltage_level_label"],
                    "count": entry["count"],
                }
                for entry in voltage_levels
            ],
        }

    def _build_manual_bus_selection(
        self,
        *,
        Keys: Optional[List[str]],
        NameSet: Optional[List[str]],
        VMin: Optional[float],
        VMax: Optional[float],
        max_count: int,
    ) -> Dict[str, Any]:
        return {
            "mode": "manual_filters",
            "selected_voltage_level": None,
            "selected_voltage_level_label": "User-defined",
            "candidate_bus_count": None,
            "selected_bus_keys": list(Keys or []),
            "selected_bus_labels": [],
            "selection_reason": (
                "Used explicit bus filters from the caller. "
                f"VMin={VMin}, VMax={VMax}, NameSet size={len(NameSet or [])}, "
                f"Keys size={len(Keys or [])}, MaxCount={max_count}."
            ),
            "available_voltage_levels": [],
        }

    def run_disturbance_severity_analysis(
        self,
        cloudpss_model: Annotated[str, Field(description="完整模型 ID，例如 model/username/modelname")] = None,
        flowJobName: Annotated[str, Field(description="潮流计算方案名称")] = "SA_潮流计算",
        emtJobName: Annotated[str, Field(description="电磁暂态计算方案名称")] = "SA_电磁暂态仿真",
        configName: Annotated[str, Field(description="参数方案名称")] = "SA_参数方案",
        analysis_mode: Annotated[str, Field(description="轻量分析模式：quick、balanced、detailed")] = "quick",
        P_low: Annotated[float, Field(description="随机潮流下限乘数")] = 1.0,
        P_high: Annotated[float, Field(description="随机潮流上限乘数")] = 1.0,
        VMin: Annotated[float, Field(description="筛选母线的最小电压等级")] = None,
        VMax: Annotated[float, Field(description="筛选母线的最大电压等级")] = None,
        NameSet: Annotated[list[str], Field(description="指定母线名称集合")] = None,
        Keys: Annotated[list[str], Field(description="指定母线 Key 集合")] = None,
        freq: Annotated[Optional[int], Field(description="输出采样频率，默认随 analysis_mode 决定")] = None,
        MaxCount: Annotated[Optional[int], Field(description="最多输出的母线数量，默认随 analysis_mode 决定")] = None,
        PlotName: Annotated[str, Field(description="电压输出图名称")] = "S04-Voltage",
        emt_end_time: Annotated[Optional[float], Field(description="EMT 仿真结束时间，默认随 analysis_mode 决定")] = None,
        n_cpu: Annotated[int, Field(description="EMT 使用的 CPU 数量")] = 1,
        n_ele_cpu: Annotated[int, Field(description="EMT 电气求解 CPU 数量")] = 1,
        dv_judge: Annotated[Optional[list[list]], Field(description="DV 判据，默认使用内置标准")] = None,
        dv_vmin_recovery_ratio: Annotated[float, Field(description="DV 电压恢复最小比例阈值")] = 0.2,
        dv_vmax_recovery_ratio: Annotated[float, Field(description="DV 电压恢复最大比例阈值")] = 1.8,
        si_tinterval: Annotated[float, Field(description="SI 积分起点相对故障时刻的偏移")] = 0.11,
        si_window: Annotated[float, Field(description="SI 第一阶段积分窗口时长")] = 3.0,
        si_stage1_threshold: Annotated[float, Field(description="SI 第一阶段电压偏差阈值")] = 0.25,
        si_stage2_threshold: Annotated[float, Field(description="SI 第二阶段电压偏差阈值")] = 0.1,
        save_artifacts: Annotated[bool, Field(description="是否保存结果 JSON、CSV、Markdown 和图表")] = True,
        reinitialize_model: Annotated[bool, Field(description="是否强制重新加载模型")] = False,
        cleanup_after: Annotated[bool, Field(description="结束后是否清理 runner 和缓存结果")] = True,
    ) -> Dict[str, Any]:
        """
        以轻量配置执行一次随机扰动后的 DV / SI 严重度分析，并导出 DUDV 图。

        该方法用于减少 MCP 往返次数，并默认限制输出通道数量与仿真规模。
        """
        freq, MaxCount, emt_end_time = _resolve_lightweight_mode(
            analysis_mode,
            freq,
            MaxCount,
            emt_end_time,
        )
        logger.info(
            "[run_disturbance_severity_analysis] 开始执行轻量扰动严重度分析 - "
            f"analysis_mode={analysis_mode}, flowJobName={flowJobName}, emtJobName={emtJobName}, "
            f"configName={configName}, freq={freq}, MaxCount={MaxCount}, emt_end_time={emt_end_time}"
        )

        if (self.project == 0 or self.project is None) and not cloudpss_model:
            raise ValueError("当前未初始化模型，必须提供 cloudpss_model")

        try:
            if cloudpss_model is not None and (reinitialize_model or self.project == 0 or self.project is None):
                self.initModelAndCreateSACanvas(cloudpss_model)

            job = self._get_project_job_or_raise(emtJobName)
            job["args"].update(
                {
                    "end_time": emt_end_time,
                    "n_cpu": n_cpu,
                    "n_ele_cpu": n_ele_cpu,
                    "output_channels": [],
                }
            )

            power_flow = self.power_flow_sample_simple_ramdom(
                flowJobName,
                configName,
                P_low=P_low,
                P_high=P_high,
            )
            if power_flow.get("status") != "success":
                raise RuntimeError(f"Power flow failed: {power_flow}")

            fault_context = self.generate_random_fault_params_set_N_1()
            if any(param is not None for param in (VMin, VMax, NameSet, Keys)):
                bus_selection = self._build_manual_bus_selection(
                    Keys=Keys,
                    NameSet=NameSet,
                    VMin=VMin,
                    VMax=VMax,
                    max_count=MaxCount,
                )
                selected_keys = Keys
            else:
                bus_selection = self._resolve_default_bus_selection(fault_context, MaxCount)
                selected_keys = bus_selection["selected_bus_keys"]

            screened_bus = self.addVoltageMeasures(
                emtJobName,
                VMin=VMin,
                VMax=VMax,
                NameSet=NameSet,
                Keys=selected_keys,
                freq=freq,
                PlotName=PlotName,
                MaxCount=MaxCount,
                ReplaceExistingOutputs=True,
            )
            screened_bus_count = screened_bus.get("screenedBusCount", len(screened_bus.get("screenedBus", [])))
            if screened_bus_count <= 0:
                raise RuntimeError("No buses selected for voltage measures")

            runner_id = self.runProject(emtJobName, configName, showLogs=False)
            dv_result = self.calculateDV(
                emtJobName,
                0,
                judge=dv_judge,
                VminR=dv_vmin_recovery_ratio,
                VmaxR=dv_vmax_recovery_ratio,
            )
            si_result = self.calculateSI(
                emtJobName,
                0,
                Tinterval=si_tinterval,
                T1=si_window,
                dV1=si_stage1_threshold,
                dV2=si_stage2_threshold,
                VminR=dv_vmin_recovery_ratio,
                VmaxR=dv_vmax_recovery_ratio,
            )
            dv_upper_key = "电压上限裕度"
            dv_lower_key = "电压下限裕度"
            dv_valid_key = "有效通道索引"
            dudv_plot = self.draw_DUDV(dv_result[dv_upper_key], dv_result[dv_lower_key])

            if not dv_result.get(dv_valid_key):
                raise RuntimeError(f"No valid channels in DV result: {dv_result}")
            if "SI" not in si_result:
                raise RuntimeError(f"Missing SI result: {si_result}")

            bus_labels = [self.project.getComponentByKey(key).label for key in screened_bus.get("screenedBus", [])]
            bus_selection["selected_bus_keys"] = list(screened_bus.get("screenedBus", []))
            bus_selection["selected_bus_labels"] = list(bus_labels)
            per_bus_summary = []
            for idx, bus_key in enumerate(screened_bus.get("screenedBus", [])):
                dv_upper = float(dv_result[dv_upper_key][idx])
                dv_lower = float(dv_result[dv_lower_key][idx])
                per_bus_summary.append(
                    {
                        "bus_key": bus_key,
                        "bus_label": bus_labels[idx],
                        "dv_upper_margin": dv_upper,
                        "dv_lower_margin": dv_lower,
                        "upper_violation": dv_upper < 0,
                        "lower_violation": dv_lower < 0,
                        "is_valid": idx in dv_result[dv_valid_key],
                    }
                )

            violation_bus_count = sum(
                1 for row in per_bus_summary if row["upper_violation"] or row["lower_violation"]
            )
            violation_ratio = (
                violation_bus_count / screened_bus_count if screened_bus_count else 0.0
            )
            severity_level = _infer_severity_level(float(si_result["SI"]), violation_ratio)
            lightweight_config = {
                "analysis_mode": analysis_mode,
                "freq": freq,
                "MaxCount": MaxCount,
                "emt_end_time": emt_end_time,
                "n_cpu": n_cpu,
                "n_ele_cpu": n_ele_cpu,
            }
            markdown_summary = _build_disturbance_conclusion_markdown(
                severity_level=severity_level,
                si_value=float(si_result["SI"]),
                valid_channel_count=len(dv_result[dv_valid_key]),
                screened_bus_count=screened_bus_count,
                violation_bus_count=violation_bus_count,
                fault_context=fault_context,
                lightweight_config=lightweight_config,
                bus_selection=bus_selection,
                per_bus_summary=per_bus_summary,
            )
            target_voltage_text = bus_selection.get("selected_voltage_level_label", "用户自定义范围")
            analysis_conclusion = (
                f"本次扰动严重度等级为 {severity_level}。"
                f"按 {target_voltage_text} 监测范围共监测 {screened_bus_count} 个母线，SI={float(si_result['SI']):.4f}，"
                f"其中 {violation_bus_count} 个母线出现电压越限。"
            )

            artifact_paths = {}
            if save_artifacts:
                project_key = self.project.rid.split('/')[-1]
                summary_payload = {
                    "runner_id": runner_id,
                    "fault_context": fault_context,
                    "screened_bus": screened_bus.get("screenedBus", []),
                    "bus_labels": bus_labels,
                    "per_bus_summary": per_bus_summary,
                    "dv_result": dv_result,
                    "si_result": si_result,
                    "severity_level": severity_level,
                    "analysis_conclusion": analysis_conclusion,
                    "lightweight_config": lightweight_config,
                    "bus_selection": bus_selection,
                }

                summary_json_path = _generate_unique_path(project_key, "DisturbanceSeverity", "summary", "json")
                summary_csv_path = _generate_unique_path(project_key, "DisturbanceSeverity", "bus-summary", "csv")
                summary_md_path = _generate_unique_path(project_key, "DisturbanceSeverity", "summary", "md")
                artifact_paths["summary_json"] = upload_json_to_local(summary_payload, summary_json_path)
                artifact_paths["summary_csv"] = upload_csv_to_local(per_bus_summary, summary_csv_path)
                artifact_paths["summary_markdown"] = upload_text_to_local(markdown_summary, summary_md_path)

                margin_fig = go.Figure()
                margin_fig.add_trace(
                    go.Bar(
                        x=bus_labels,
                        y=[row["dv_upper_margin"] for row in per_bus_summary],
                        name="DV Upper Margin",
                    )
                )
                margin_fig.add_trace(
                    go.Bar(
                        x=bus_labels,
                        y=[row["dv_lower_margin"] for row in per_bus_summary],
                        name="DV Lower Margin",
                    )
                )
                margin_fig.update_layout(
                    title="DV Margin Summary",
                    xaxis_title="Bus",
                    yaxis_title="Margin",
                    barmode="group",
                )
                margin_chart_path = _generate_unique_path(project_key, "DisturbanceSeverity", "dv-margin-chart", "html")
                artifact_paths["dv_margin_chart"] = upload_plotly_html_to_local(margin_fig, margin_chart_path)

            result = {
                "ok": True,
                "runner_id": runner_id,
                "fault_context": fault_context,
                "screened_bus": screened_bus.get("screenedBus", []),
                "bus_labels": bus_labels,
                "screened_bus_count": screened_bus_count,
                "per_bus_summary": per_bus_summary,
                "dv_result": dv_result,
                "si_result": si_result,
                "dudv_plot": dudv_plot,
                "severity_level": severity_level,
                "analysis_conclusion": analysis_conclusion,
                "artifacts": artifact_paths,
                "lightweight_config": lightweight_config,
                "bus_selection": bus_selection,
                "expert_parameters": {
                    "dv_judge": dv_judge,
                    "dv_vmin_recovery_ratio": dv_vmin_recovery_ratio,
                    "dv_vmax_recovery_ratio": dv_vmax_recovery_ratio,
                    "si_tinterval": si_tinterval,
                    "si_window": si_window,
                    "si_stage1_threshold": si_stage1_threshold,
                    "si_stage2_threshold": si_stage2_threshold,
                },
            }
            logger.info("[run_disturbance_severity_analysis] 轻量扰动严重度分析完成")
            return result
        finally:
            if cleanup_after:
                try:
                    self.clear_runtime_state(clear_project=False)
                except Exception as cleanup_exc:
                    logger.warning(
                        f"[run_disturbance_severity_analysis] 清理运行时状态失败: {cleanup_exc}",
                        exc_info=True,
                    )

    def initModelAndCreateSACanvas(
        self,
        cloudpss_model: Annotated[str,Field(description="需要进行分析的完整算例ID，需包含用户名，如“model/username/modelname”",pattern=r"^model/[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+$")]
    ) -> str:
        """
        加载用户指定的模型，初始化工具，并创建一个用于安全性分析的画布

        Returns:
            初始化完成信息，包括潮流计算方案、电磁暂态方案和参数方案名称
        """
        logger.info("[initModelAndCreateSACanvas] 开始初始化模型和创建安全分析画布")

        try:
            SIMSTUDIO_TOKEN = _safe_get_env('SIMSTUDIO_TOKEN')
            CLOUDPSS_API_URL = _safe_get_env('CLOUDPSS_API_URL')
            # CLOUDPSS_MODEL = _safe_get_env('CLOUDPSS_MODEL')


            ProjectKey = cloudpss_model.split('/')[-1]
            UserName = cloudpss_model.split('/')[1]
            # UserName = _safe_get_env('USER_NAME')
            logger.debug(f"[initModelAndCreateSACanvas] ProjectKey={ProjectKey}, UserName={UserName}")

            self.setConfig(SIMSTUDIO_TOKEN, CLOUDPSS_API_URL, UserName, ProjectKey)
            logger.info("[initModelAndCreateSACanvas] 配置已设置")

            self.setInitialConditions()
            logger.info("[initModelAndCreateSACanvas] 初始条件已设置")

            self.createSACanvas()
            self.setCompLabelDict()
            self.setChannelPinDict()
            self.config['deleteEdges'] = True
            self.createSSSCACanvas()
            logger.info("[initModelAndCreateSACanvas] 画布和字典已创建")

            self.save_to_minio = _env_flag('SAVETOMINIO', False)
            self.save_to_local = _env_flag('SAVETOLOCAL', True)
            if self.save_to_minio:         
                self.minio_client = Minio(
                    _safe_get_env('MINIO_ENDPOINT'),
                    access_key=_safe_get_env('MINIO_ACCESS_KEY'),
                    secret_key=_safe_get_env('MINIO_SECRET_KEY'),
                    secure=False
                )
            else:
                self.minio_client = None
            logger.info(f"[initModelAndCreateSACanvas] MinIO客户端已初始化 - endpoint={os.getenv('MINIO_ENDPOINT')}")

            self.createOrUpdateJob(flag="create", stype="emtps", name="SA_电磁暂态仿真")
            self.createOrUpdateJob(flag="create", stype="power-flow", name="SA_潮流计算")
            self.createOrUpdateConfig(flag="create", name="SA_参数方案")
            logger.info("[initModelAndCreateSACanvas] 计算方案和参数方案已创建")

            logger.info("[initModelAndCreateSACanvas] 初始化完成")
            return "初始化完成，潮流计算方案为：SA_潮流计算，电磁暂态方案为：SA_电磁暂态仿真，参数方案为：SA_参数方案"
            return 
        except Exception as e:
            logger.error(f"[initModelAndCreateSACanvas] 初始化失败: {str(e)}", exc_info=True)
            raise

    def setInitialConditions(self) -> None:
        """
        设置初始条件，包括CloudPSS token和API URL，加载CloudPSS模型和组件库，
        并初始化各类组件的键和设置
        """
        logger.info("[setInitialConditions] 开始设置初始条件")

        try:
            super().setInitialConditions()
            logger.debug("[setInitialConditions] 父类初始条件已设置")

            cloudpss.setToken(self.config['token'])
            os.environ['CLOUDPSS_API_URL'] = self.config['apiURL']
            logger.debug(f"[setInitialConditions] CloudPSS配置 - API_URL={self.config['apiURL']}")

            dir_path = os.path.dirname(os.path.abspath(__file__))
            self.project = cloudpss.Model.fetch(
                f"model/{self.config['username']}/{self.config['model']}")
            logger.info(f"[setInitialConditions] 模型已加载 - model/{self.config['username']}/{self.config['model']}")

            comp_lib_path = os.path.join(dir_path, self.config['comLibName'])
            with open(comp_lib_path, "r", encoding='utf-8') as f:
                self.compLib = json.load(f)
            self.compCount = {key: 0 for key in self.compLib.keys()}
            logger.debug(f"[setInitialConditions] 组件库已加载 - 共{len(self.compLib)}个组件定义")

            self.bus_keys = self.get_bus_all_keys()
            self.gen_keys = self.get_generator_all_keys()
            self.load_keys = self.get_load_all_keys()
            self.acline_keys = self.get_acline_all_keys()
            logger.info(f"[setInitialConditions] 组件键已获取 - 母线:{len(self.bus_keys)}, 发电机:{len(self.gen_keys)}, 负荷:{len(self.load_keys)}, 线路:{len(self.acline_keys)}")

            self.initial_pf_setting = self.get_power_flow_settings()
            self.trans_keys = self.get_transformer_all_keys()
            self.gen_label = self.get_generator_all_label()
            self.channel_keys = self.get_channel_all_keys()
            # self.transmissionLineMapping = self.get_transmissionLineMapping()
            # self.save_config = self.get_save_config()
            logger.info(f"[setInitialConditions] 变压器:{len(self.trans_keys)}, 通道:{len(self.channel_keys)}, 初始潮流设置:{len(self.initial_pf_setting)}")

            logger.info("[setInitialConditions] 初始条件设置完成")
        except Exception as e:
            logger.error(f"[setInitialConditions] 设置初始条件失败: {str(e)}", exc_info=True)
            raise

    def get_bus_all_name(self) -> List[str]:
        """
        获取所有母线组件的名称

        Returns:
            包含所有母线名称的列表
        """
        bus_name = []
        for key in self.bus_keys:
            bus = self.project.getComponentByKey(key)
            bus_name.append(bus.args['Name'])
        return bus_name

    def get_bus_all_pf_result(self) -> List[List[Any]]:
        """
        从潮流计算结果中获取所有母线的详细潮流数据

        Returns:
            包含母线键、标签、电压幅值、相角、发电机有功和无功的列表
        """
        bus_result = self.runner.result.getBuses()[0]['data']['columns']
        return [
            [bus_keys, bus_label, bus_V, bus_theta, gen_P, gen_Q]
            for bus_keys, bus_label, bus_V, bus_theta, gen_P, gen_Q in
            zip(bus_result[0]['data'],
                bus_result[1]['data'],
                bus_result[2]['data'],
                bus_result[3]['data'],
                bus_result[4]['data'],
                bus_result[5]['data'])
        ]

    def get_acline_all_pf_result(self) -> List[List[Any]]:
        """
        从潮流计算结果中获取所有交流线路的详细潮流数据

        Returns:
            包含线路键、起始母线、终止母线、起始端有功、起始端无功、终止端有功、终止端无功的列表
        """
        acline_result = self.runner.result.getBranches()[0]['data']['columns']
        return [
            [acline_key, acline_i, acline_j, P_i, Q_i, P_j, Q_j]
            for acline_key, acline_i, acline_j, P_i, Q_i, P_j, Q_j
            in zip(acline_result[0]['data'],
                   acline_result[1]['data'],
                   acline_result[4]['data'],
                   acline_result[2]['data'],
                   acline_result[3]['data'],
                   acline_result[5]['data'],
                   acline_result[6]['data'])
        ]

    def get_generator_all_p_set(self) -> Dict[str, float]:
        """
        获取所有发电机（不包括光伏电站）的有功功率设置值

        Returns:
            键为发电机键，值为有功功率设置值的字典
        """
        pset = {}
        for gen_key in self.gen_keys:
            pset[gen_key] = _extract_source_value(
                self.project.getComponentByKey(gen_key).args.get('pf_P')
            )
        return pset

    def get_generator_all_v_set(self) -> Dict[str, float]:
        """
        获取所有发电机（不包括光伏电站）的电压设置值

        Returns:
            键为发电机键，值为电压设置值的字典
        """
        vset = {}
        for gen_key in self.gen_keys:
            vset[gen_key] = _extract_source_value(
                self.project.getComponentByKey(gen_key).args.get('pf_V')
            )
        return vset

    def get_generator_all_pf_result(self) -> List[List[Any]]:
        """
        获取所有发电机在潮流计算后的结果，包括电压、有功和无功功率

        Returns:
            包含发电机键、电压、有功功率和无功功率的可序列化列表
        """
        bus_result = self.runner.result.getBuses()[0]['data']['columns']
        gen_keys = np.array(bus_result[1]['data'])
        idx = np.where(gen_keys != '')
        gen_keys = gen_keys[idx]
        gen_v = np.array(bus_result[2]['data'])[idx]
        gen_p = np.array(bus_result[4]['data'])[idx]
        gen_q = np.array(bus_result[5]['data'])[idx]
        return [
            gen_keys.tolist(),
            gen_v.tolist(),
            gen_p.tolist(),
            gen_q.tolist(),
        ]

    def get_load_all_p_set(self) -> Dict[str, float]:
        """
        获取所有负荷的有功功率设置值

        Returns:
            键为负荷键，值为有功功率设置值的字典
        """
        pset = {}
        for load_key in self.load_keys:
            pset[load_key] = _extract_source_value(
                self.project.getComponentByKey(load_key).args.get('p')
            )
        return pset

    def get_load_all_q_set(self) -> Dict[str, float]:
        """
        获取所有负荷的无功功率设置值

        Returns:
            键为负荷键，值为无功功率设置值的字典
        """
        qset = {}
        for load_key in self.load_keys:
            qset[load_key] = _extract_source_value(
                self.project.getComponentByKey(load_key).args.get('q')
            )
        return qset

    def set_generator_all_p_set(self, pset: List[float]) -> None:
        """
        设置所有发电机的有功功率

        Args:
            pset: 与gen_keys顺序对应的有功功率设置值列表或数组，单位为MW
        """
        for gen, p in zip(self.gen_keys, pset):
            self.project.getComponentByKey(gen).args['pf_P'] = p

    def set_generator_all_v_set(self, vset: List[float]) -> None:
        """
        设置所有发电机的电压标幺值

        Args:
            vset: 与gen_keys顺序对应的电压设置值列表或数组
        """
        for gen, v in zip(self.gen_keys, vset):
            self.project.getComponentByKey(gen).args['pf_V'] = v

    def set_load_all_p_set(self, pset: List[float]) -> None:
        """
        设置所有负荷的有功功率

        Args:
            pset: 与load_keys顺序对应的有功功率设置值列表或数组，单位为MW
        """
        for load, p in zip(self.load_keys, pset):
            self.project.getComponentByKey(load).args['p'] = p

    def set_load_all_q_set(self, qset: List[float]) -> None:
        """
        设置所有负荷的无功功率

        Args:
            qset: 与load_keys顺序对应的无功功率设置值列表或数组，单位为MVar
        """
        for load, q in zip(self.load_keys, qset):
            self.project.getComponentByKey(load).args['q'] = q

    def get_power_flow_sample_simple_ramdom(
        self,
        flowJobName: str,
        flowConfigname: str,
        seed: Optional[int] = None,
        low: float = 1.0,
        high: float = 1.0,
        V_low: float = 1.0,
        V_high: float = 1.0,
        gen_list: Optional[List[str]] = None,
        load_list: Optional[List[str]] = None,
        p: float = AnalysisConstants.DEFAULT_VOLTAGE_ADJUST_RATIO
    ) -> List[List[Any]]:
        """
        生成潮流随机样本。通过随机化发电机和负荷的潮流设置来创建不同的运行场景，
        并尝试运行潮流计算直到成功

        Args:
            flowJobName: 潮流计算方案名称
            flowConfigname: 潮流计算参数方案
            seed: 随机数生成器的种子
            low: 随机化参数的下限乘数
            high: 随机化参数的上限乘数
            V_low: PV型发电机电压随机化的下限乘数
            V_high: PV型发电机电压随机化的上限乘数
            gen_list: 用于随机化的发电机键列表
            load_list: 用于随机化的负荷键列表
            p: 随机调整PV型发电机电压的概率

        Returns:
            成功生成随机潮流样本后的潮流设置
        """
        logger.info(f"[get_power_flow_sample_simple_ramdom] 开始生成潮流随机样本 - flowJobName={flowJobName}, seed={seed}")
        logger.debug(f"[get_power_flow_sample_simple_ramdom] 参数 - low={low}, high={high}, V_low={V_low}, V_high={V_high}, p={p}")

        if seed is None:
            seed = np.random.randint(1, AnalysisConstants.RANDOM_SEED_MAX)
            logger.debug(f"[get_power_flow_sample_simple_ramdom] 生成随机种子: {seed}")

        rng = np.random.default_rng(seed)
        Vmin = AnalysisConstants.VOLTAGE_MIN_NORMAL
        Vmax = AnalysisConstants.VOLTAGE_MAX_NORMAL
        n = 0

        if gen_list is None:
            gen_list = self.gen_keys
        if load_list is None:
            load_list = self.load_keys
        logger.debug(f"[get_power_flow_sample_simple_ramdom] 发电机数量={len(gen_list)}, 负荷数量={len(load_list)}")

        start_time = time.time()

        while True:
            # 检查超时
            if time.time() - start_time > AnalysisConstants.POWER_FLOW_TIMEOUT_SECONDS:
                logger.error(f"[get_power_flow_sample_simple_ramdom] 潮流计算超时（超过{AnalysisConstants.POWER_FLOW_TIMEOUT_SECONDS}秒）")
                raise TimeoutError(f"潮流计算超时，尝试了{n}次")

            # 检查最大重试次数
            if n >= AnalysisConstants.MAX_POWER_FLOW_RETRIES:
                logger.error(f"[get_power_flow_sample_simple_ramdom] 达到最大重试次数({AnalysisConstants.MAX_POWER_FLOW_RETRIES})")
                raise RuntimeError(f"潮流计算失败，尝试了{n}次")

            self.set_power_flow_settings(self.initial_pf_setting)

            for setting in self.initial_pf_setting:
                comp = self.project.getComponentByKey(setting[0])

                if comp.definition == 'model/CloudPSS/WGSource':
                    comp.args['pf_P'] = AnalysisConstants.WIND_TURBINE_POWER_FACTOR * float(comp.args['WT_Num']) * rng.random()
                elif comp.definition == 'model/CloudPSS/PVStation':
                    comp.args['PG0'] = setting[2] * (low + (high - low) * rng.random())
                    comp.args['QG0'] = setting[3] * (low + (high - low) * rng.random())
                else:
                    if setting[1] == 'gen_PQ':
                        comp.args['pf_P'] = setting[2] * (low + (high - low) * rng.random())
                        comp.args['pf_Q'] = setting[3] * (low + (high - low) * rng.random())
                    elif setting[1] == 'gen_PV':
                        comp.args['pf_P'] = setting[2] * (low + (high - low) * rng.random())
                        V = setting[3]
                        if Vmin <= V <= Vmax and rng.random() < p:
                            comp.args['pf_V'] = min(max(V * (V_low + (V_high - V_low) * rng.random()), Vmin), Vmax)
                    elif setting[1] == 'load':
                        comp.args['p'] = setting[2] * (low + (high - low) * rng.random())
                        comp.args['q'] = setting[3] * (low + (high - low) * rng.random())

            try:
                self.runProject(flowJobName, configName=flowConfigname, showLogs=False)
            except Exception as e:
                n += 1
                logger.warning(f"[get_power_flow_sample_simple_ramdom] 潮流计算失败，重试 - 尝试次数={n}, error={str(e)}")
                continue

            n += 1
            logger.info(f'[get_power_flow_sample_simple_ramdom] 潮流样本仿真完成 - 尝试次数={n}')

            try:
                self.runner.result.powerFlowModify(self.project)
                logger.info('[get_power_flow_sample_simple_ramdom] 潮流样本设置成功')
            except Exception as e:
                logger.warning(f'[get_power_flow_sample_simple_ramdom] 潮流样本设置失败: {str(e)}, 重试')
                continue
            break

        logger.info(f'[get_power_flow_sample_simple_ramdom] 样本生成成功 - 潮流仿真次数={n}')
        pf_setting = self.get_power_flow_settings()

        return pf_setting

    def set_acline_faults(self) -> None:
        """
        在所有交流线路上设置N-1双侧接地故障，故障启动和切除时间设置为9999模拟常态
        """
        self.createSACanvas()
        for key in self.acline_keys:
            self.setN_1_GroundFault_DoubleSides(
                key,
                fault_start_time=AnalysisConstants.FAULT_TIME_NORMAL_STATE,
                cut_time=AnalysisConstants.FAULT_TIME_NORMAL_STATE,
                fault_type='7'
            )

    def add_output_channels(
        self,
        jobname: str,
        freq: int = AnalysisConstants.DEFAULT_SAMPLING_FREQ
    ) -> None:
        """
        为暂态稳定分析添加常用的输出测量通道，包括线路有功、母线电压幅值和发电机功角

        Args:
            jobname: 要添加输出通道的作业名称
            freq: 测量数据的采样频率
        """
        self.createSACanvas()
        self.createJob(stype='emtp', name=jobname)

        self.addComponentOutputMeasures(
            jobName=jobname,
            compRID='model/CloudPSS/TranssmissionLineRouter',
            measuredKey='Ps',
            conditions=[{'arg': 'canvas', 'Min': None, 'Max': None, 'Set': ['geo']}],
            freq=freq,
            plotName='线路有功'
        )
        self.addComponentOutputMeasures(
            jobName=jobname,
            compRID='model/CloudPSS/_newBus_3p',
            measuredKey='Vrms',
            conditions=[{'arg': 'canvas', 'Min': None, 'Max': None, 'Set': None}],
            freq=freq,
            plotName='母线电压幅值'
        )
        self.addComponentOutputMeasures(
            jobName=jobname,
            compRID='model/CloudPSS/SyncGeneratorRouter',
            measuredKey='loadangle_so',
            conditions=[{'arg': 'canvas', 'Min': None, 'Max': None, 'Set': None}],
            freq=freq,
            plotName='发电机功角'
        )

    def get_gen_ph_P(self, bus_result: List[List[Any]]) -> bool:
        """
        获取平衡机的有功功率和无功功率限制，并对潮流计算结果（特别是母线电压和平衡机功率）进行校验

        Args:
            bus_result: 母线的潮流计算结果数据

        Returns:
            如果所有校验都通过则返回True；否则返回False
        """
        logger.info("[get_gen_ph_P] 开始校验平衡机功率和母线电压")

        try:
            # 查找平衡机（BusType == 2）
            gen_ph = None
            gen_comp = None

            for gen_key in self.gen_keys:
                comp = self.project.getComponentByKey(gen_key)
                if comp.args['BusType'] == 2 or comp.args['BusType'] == '2':
                    gen_ph = gen_key
                    gen_comp = comp
                    break

            if gen_comp is None:
                logger.warning("[get_gen_ph_P] 未找到平衡机")
                return False

            # 获取平衡机参数
            gen_ph_P = _extract_source_value(gen_comp.args['Smva'])
            gen_ph_Qmin = _extract_source_value(gen_comp.args['pf_Qmin'])
            gen_ph_Qmax = _extract_source_value(gen_comp.args['pf_Qmax'])

            logger.debug(f"[get_gen_ph_P] 平衡机参数 - gen_ph={gen_ph}, P={gen_ph_P}, Qmin={gen_ph_Qmin}, Qmax={gen_ph_Qmax}")

            # 校验母线电压和平衡机功率
            for i in range(len(bus_result)):
                # 校验电压
                if (bus_result[i][2] < AnalysisConstants.VOLTAGE_MIN_STRICT or
                    bus_result[i][2] > AnalysisConstants.VOLTAGE_MAX_STRICT):
                    logger.warning(f'[get_gen_ph_P] 母线电压不满足要求 - 母线索引={i}, 电压={bus_result[i][2]}')
                    return False

                # 校验平衡机功率
                if bus_result[i][1] == gen_ph:
                    logger.info(f"[get_gen_ph_P] 找到平衡机 - gen_ph={gen_ph}, P={bus_result[i][4]}, Q={bus_result[i][5]}")
                    if (bus_result[i][4] > gen_ph_P or
                        bus_result[i][5] < gen_ph_Qmin or
                        bus_result[i][5] > gen_ph_Qmax):
                        logger.warning('[get_gen_ph_P] 平衡机功率不满足要求')
                        return False

            logger.info("[get_gen_ph_P] 校验通过")
            return True
        except Exception as e:
            logger.error(f"[get_gen_ph_P] 校验失败: {str(e)}", exc_info=True)
            raise


    def generate_random_fault_params_set_N_1(self) -> Dict[str, Any]:
        """
        随机生成一组用于设置故障的参数，并设置N-1故障

        Returns:
            包含故障参数的字典
        """
        logger.info("[generate_random_fault_params_set_N_1] 开始生成随机N-1故障参数")

        try:
            xl = self.acline_keys.astype(str)
            byq = self.trans_keys.astype(str)

            transKey_list = np.concatenate((xl, byq))
            transKey = random.choice(transKey_list)
            side = random.choice([0, 1])
            fault_start_time = AnalysisConstants.FAULT_START_TIME_DEFAULT
            cut_time = round(
                fault_start_time + random.uniform(
                    AnalysisConstants.FAULT_CUT_TIME_MIN,
                    AnalysisConstants.FAULT_CUT_TIME_MAX
                ),
                2
            )
            fault_type = AnalysisConstants.FAULT_TYPE_DEFAULT

            logger.info(f"[generate_random_fault_params_set_N_1] 生成故障参数 - transKey={transKey}, side={side}, fault_start={fault_start_time}s, cut_time={cut_time}s, fault_type={fault_type}")

            result = self.setN_1_GroundFault(transKey, float(side), float(fault_start_time), float(cut_time), int(fault_type))

            logger.info("[generate_random_fault_params_set_N_1] N-1故障设置成功")
            return result
        except Exception as e:
            logger.error(f"[generate_random_fault_params_set_N_1] 生成故障参数失败: {str(e)}", exc_info=True)
            raise

    def extract_and_check_data(
        self,
        jobName: Annotated[str, Field(description="仿真计算方案名称")],
        transKey: Annotated[str, Field(description="故障所在的传输元件键值")] = None,
        fault_start_time: Annotated[float, Field(description="故障开始时间")] = None,
        cut_time: Annotated[float, Field(description="故障切除时间")] = None,
        fault_type_index: Annotated[int, Field(description="故障类型索引")] = None,
    ) -> Dict[str, Any]:
        """
        从仿真结果中提取关键电力系统数据并执行稳定性检查

        Returns:
            包含检查结果和MinIO路径的字典
        """
        logger.info(f"[extract_and_check_data] 开始提取和检查仿真数据 - jobName={jobName}")

        try:
            # 获取仿真步长
            job = self._get_project_job_or_raise(jobName)
            step_time = job["args"]['step_time']
            logger.debug(f"[extract_and_check_data] 仿真步长: {step_time}s")

            # 设置功角数据的时间限制
            time_limit = 3.0  # 秒
            logger.info(f"[extract_and_check_data] 功角数据将提取前{time_limit}秒的数据")

            # 提取数据
            PAresult = self.runner.result.getPlots()
            PAresult_values = list(PAresult)
            bus_voltage_data = np.array([trace['y'] for trace in PAresult_values[0]['data']['traces']])
            power_data = np.array([trace['y'] for trace in PAresult_values[1]['data']['traces']])
            frequency_data = np.array([trace['y'] for trace in PAresult_values[2]['data']['traces']]) * AnalysisConstants.FREQUENCY_BASE
            # 根据实际时间值筛选功角数据，只保留时间 <= 3.0 秒的数据点
            power_angle_data = np.array([
                np.array(trace['y'])[np.array(trace['x']) <= time_limit]
                for trace in PAresult_values[3]['data']['traces']
            ])
            logger.info(f"[extract_and_check_data] 数据提取完成 - 母线电压:{bus_voltage_data.shape}, 功率:{power_data.shape}, 频率:{frequency_data.shape}, 功角:{power_angle_data.shape}")

            # 执行检查
            logger.info("[extract_and_check_data] 开始执行稳定性检查...")
            voltage_ok,min_voltage = self.check_voltage(bus_voltage_data, step_time)
            frequency_ok,max_freq_deviation = self.check_frequency(frequency_data)
            power_angle_ok,max_diff = self.check_power_angle_diff(power_angle_data)
            logger.info(f"[extract_and_check_data] 检查完成 - voltage_ok={voltage_ok}, frequency_ok={frequency_ok}, power_angle_ok={power_angle_ok}")

            # 获取项目信息
            projectKey = self.project.rid.split('/')[-1]
            bucket_name = _safe_get_env('MINIO_BUCKET_NAME') if self.save_to_minio else None
            picture_paths = []
            plot_export_errors = []
            plot_export_enabled = (
                (self.save_to_local or self.save_to_minio)
                and _env_flag('PSA_EXTRACT_EXPORT_PLOTS', False)
            )
            plot_export_format = _normalize_plot_export_format(
                os.getenv('PSA_EXTRACT_EXPORT_FORMAT', 'json')
            ) if plot_export_enabled else 'none'
            max_points_per_trace = (
                _get_int_env('PSA_EXTRACT_EXPORT_MAX_POINTS_PER_TRACE', 1200)
                if plot_export_enabled else 0
            )

            if plot_export_enabled:
                logger.info(
                    f"[extract_and_check_data] 开始导出波形文件 - format={plot_export_format}, "
                    f"max_points_per_trace={max_points_per_trace}"
                )
                plot_payloads = PAresult_values[:4]

                for i, plot_payload in enumerate(plot_payloads):
                    current_path = None
                    try:
                        if plot_export_format == 'json':
                            export_payload = _prepare_plot_payload_for_export(
                                plot_payload,
                                max_points_per_trace,
                            )
                            path = _generate_unique_path(
                                projectKey,
                                'n_1/Waveform',
                                'wave',
                                'json',
                            )
                            if self.save_to_minio:
                                current_path = upload_json_to_minio(
                                    export_payload,
                                    self.minio_client,
                                    bucket_name,
                                    path,
                                )
                            if self.save_to_local:
                                local_path = upload_json_to_local(export_payload, path)
                                if not current_path:
                                    current_path = local_path
                        else:
                            figure = _build_plotly_figure_from_payload(
                                plot_payload,
                                max_points_per_trace,
                            )
                            file_extension = 'html' if plot_export_format == 'html' else plot_export_format
                            path = _generate_unique_path(
                                projectKey,
                                'n_1/Waveform',
                                'wave',
                                file_extension,
                            )
                            if self.save_to_minio:
                                if plot_export_format == 'html':
                                    current_path = upload_plotly_html_to_minio(
                                        figure,
                                        self.minio_client,
                                        bucket_name,
                                        path,
                                    )
                                else:
                                    current_path = upload_plotly_to_minio(
                                        figure,
                                        self.minio_client,
                                        bucket_name,
                                        path,
                                        format=plot_export_format,
                                    )
                            if self.save_to_local:
                                if plot_export_format == 'html':
                                    local_path = upload_plotly_html_to_local(figure, path)
                                else:
                                    local_path = upload_plotly_to_local(
                                        figure,
                                        path,
                                        format=plot_export_format,
                                    )
                                if not current_path:
                                    current_path = local_path
                    except Exception as plot_exc:
                        logger.warning(
                            f"[extract_and_check_data] Plot export failed for index={i}: {plot_exc}",
                            exc_info=True
                        )
                        plot_export_errors.append({
                            "plot_index": i,
                            "error": str(plot_exc)
                        })
                    picture_paths.append(current_path)
                logger.info(f"[extract_and_check_data] 波形导出完成 - 共{len(picture_paths)}个文件")
            else:
                logger.info(
                    "[extract_and_check_data] 跳过波形导出。"
                    "如需导出，请设置 PSA_EXTRACT_EXPORT_PLOTS=1。"
                )

            while len(picture_paths) < 4:
                picture_paths.append(None)

            # 返回检查结果
            logger.info("[extract_and_check_data] 数据提取和检查完成")
            return {
                "fault_info":{
                    "transKey": transKey,
                    "fault_start_time": fault_start_time,
                    "cut_time": cut_time,
                    "fault_type": fault_type_index
                },
                "check_result":{
                    "voltage_ok": str(voltage_ok),
                    "min_voltage": min_voltage,
                    "frequency_ok": str(frequency_ok),
                    "max_freq_deviation": max_freq_deviation,
                    "power_angle_ok": str(power_angle_ok),
                    "max_power_angle_diff": max_diff
                },
                "plotly_result": {
                    "minio_path1": picture_paths[0],
                    "minio_path2": picture_paths[1],
                    "minio_path3": picture_paths[2],
                    "minio_path4": picture_paths[3]
                },
                "plot_export": {
                    "enabled": plot_export_enabled,
                    "format": plot_export_format,
                    "max_points_per_trace": max_points_per_trace,
                },
                "plot_export_errors": plot_export_errors
            }
        except Exception as e:
            logger.error(f"[extract_and_check_data] 提取和检查数据失败: {str(e)}", exc_info=True)
            raise

    def power_flow_sample_simple_ramdom(
        self,
        flowJobName: Annotated[str, Field(description="潮流计算方案名称")],
        flowConfigname: Annotated[str, Field(description="潮流计算参数方案")],
        P_low: Annotated[float, Field(description="随机化参数的下限乘数")] = 1.0,
        P_high: Annotated[float, Field(description="随机化参数的上限乘数")] = 1.0,
        V_low: Annotated[float, Field(description="PV型发电机电压随机化的下限乘数")] = 1.0,
        V_high: Annotated[float, Field(description="PV型发电机电压随机化的上限乘数")] = 1.0,
        V_adjust_ratio: Annotated[float, Field(description="随机调整PV型发电机电压的概率")] = AnalysisConstants.DEFAULT_VOLTAGE_ADJUST_RATIO
    ) -> Dict[str, Any]:
        """
        生成潮流随机样本并进行校验

        Returns:
            包含状态和相关数据的字典
        """
        logger.info(f"[power_flow_sample_simple_ramdom] 开始生成潮流随机样本 - flowJobName={flowJobName}")
        logger.debug(f"[power_flow_sample_simple_ramdom] 参数 - P_low={P_low}, P_high={P_high}, V_low={V_low}, V_high={V_high}, V_adjust_ratio={V_adjust_ratio}")

        try:
            seed = np.random.randint(1, AnalysisConstants.RANDOM_SEED_MAX)
            logger.debug(f"[power_flow_sample_simple_ramdom] 生成随机种子: {seed}")

            # 执行潮流计算
            pf_setting = self.get_power_flow_sample_simple_ramdom(
                flowJobName,
                flowConfigname,
                seed=seed,
                low=P_low,
                high=P_high,
                V_low=V_low,
                V_high=V_high,
                p=V_adjust_ratio
            )
            logger.info("[power_flow_sample_simple_ramdom] 潮流样本生成完成")

            bus_result = self.get_bus_all_pf_result()
            acline_result = self.get_acline_all_pf_result()

            # 对结果进行处理，确保返回的数据是可序列化的
            processed_pf_setting = [setting[2:] for setting in pf_setting]
            processed_bus_result = [result[2:] for result in bus_result]
            processed_acline_result = [result[3:] for result in acline_result]
            logger.debug(f"[power_flow_sample_simple_ramdom] 数据处理完成 - 潮流设置数量={len(processed_pf_setting)}, 母线结果数量={len(processed_bus_result)}, 线路结果数量={len(processed_acline_result)}")

            # 校验平衡机有功和无功，校验节点电压
            jy_result = self.get_gen_ph_P(bus_result)

            if not jy_result:
                logger.warning("[power_flow_sample_simple_ramdom] 潮流校验未通过")
                self.pf_result = {
                    'status': 'failed',
                    'pf_setting': processed_pf_setting,
                    'bus_result': processed_bus_result,
                    'acline_result': processed_acline_result,
                }
                return {'status': 'failed', "message": "潮流未收敛"}
            else:
                logger.info("[power_flow_sample_simple_ramdom] 潮流校验通过")
                self.pf_result = {
                    'status': 'success',
                    'pf_setting': processed_pf_setting,
                    'bus_result': processed_bus_result,
                    'acline_result': processed_acline_result,
                }
                return {'status': 'success',"P_low": P_low, "P_high": P_high}
        except Exception as e:
            logger.error(f"[power_flow_sample_simple_ramdom] 生成潮流样本失败: {str(e)}", exc_info=True)
            self.pf_result = {'status': 'error', 'error_message': str(e)}
            return {'status': 'error', 'error_message': str(e)}

    def save_flow_emt_hdf5(
        self,
        transKey: Annotated[str, Field(description="故障所在的传输元件键值")] = None,
        side: Annotated[float, Field(description="故障发生在线路上的位置")] = None,
        fault_start_time: Annotated[float, Field(description="故障开始时间")] = None,
        cut_time: Annotated[float, Field(description="故障切除时间")] = None,
        fault_type_index: Annotated[int, Field(description="故障类型索引")] = None,
        P_low: Annotated[float, Field(description="当前仿真负荷区间的下限")] = 1.0,
        P_high: Annotated[float, Field(description="当前仿真负荷区间的上限")] = 1.0,
        # check_result: Annotated[Dict[str, Any], Field(description="仿真结果检查输出")],
    ) -> Dict[str, str]:
        """
        将故障工况下的仿真结果保存为 HDF5 文件

        支持两种模式：
        - Ray Actor 模式：使用 self.hdf5_writer 进行线程安全的保存
        - 单机模式：使用 threading.Lock 进行线程安全的保存

        Returns:
            包含flow_path和emt_path的字典
        """
        logger.info(f"[save_flow_emt_hdf5] 开始保存潮流和暂态数据 - P_low={P_low}, P_high={P_high}")
        logger.debug(f"[save_flow_emt_hdf5] 故障参数 - transKey={transKey}, side={side}, fault_start={fault_start_time}s, cut_time={cut_time}s, fault_type={fault_type_index}")
        if P_high is None or P_low is None or transKey is None or side is None or fault_start_time is None or cut_time is None or fault_type_index is None:
            error_msg = "[save_flow_emt_hdf5] 缺少必要的参数，无法保存数据"
            logger.error(error_msg)
            raise ValueError(error_msg)
        try:
            # 获取 project_key 和 bucket_name
            project_key = self.config['model']
            bucket_name = _safe_get_env('MINIO_BUCKET_NAME') if self.save_to_minio else None

            # 确定保存类别
            if self.pf_result['status'] == 'failed':
                logger.info("[save_flow_emt_hdf5] 潮流计算失败，保存到fail类别")
                flow_category = "fail"
            elif self.pf_result['status'] == 'success':
                logger.info("[save_flow_emt_hdf5] 潮流计算成功，保存到pass类别")
                flow_category = "pass"
            else:
                raise ValueError(f"未知的潮流状态: {self.pf_result['status']}")

            # # 确定 EMT 保存类别
            # voltage_ok = check_result['voltage_ok']
            # frequency_ok = check_result['frequency_ok']
            # power_angle_ok = check_result['power_angle_ok']

            # if voltage_ok and frequency_ok and power_angle_ok:
            #     logger.info("[save_flow_emt_hdf5] 暂态稳定性检查通过，保存到good类别")
            #     emt_category = "good"
            # else:
            #     logger.info("[save_flow_emt_hdf5] 暂态稳定性检查未通过，保存到bad类别")
            #     emt_category = "bad"
            emt_category = "pass"
            # 生成 MinIO 对象路径
            batch_id = self.batch_id if self.is_batch_mode else None

            flow_object_path = _generate_unique_path(project_key, 'n_1/flow_result', flow_category, 'h5', batch_id)
            emt_object_path = _generate_unique_path(project_key, 'n_1/emt_result', emt_category, 'h5', batch_id)

            logger.debug(f"[save_flow_emt_hdf5] MinIO路径 - flow={flow_object_path}, emt={emt_object_path}")

            # 构造 initial_state
            # if transKey in self.transmissionLineMapping:
            #     corresponding_value = self.transmissionLineMapping[transKey]
            # else:
            #     corresponding_value = -1

            initial_state = [transKey, side, fault_start_time, cut_time, fault_type_index]
            logger.debug(f"[save_flow_emt_hdf5] 初始状态 - {initial_state}")

            # 检查是否使用 Ray Actor 模式
            if hasattr(self, 'hdf5_writer') and self.hdf5_writer is not None:
                logger.info("[save_flow_emt_hdf5] 使用 Ray Actor 模式保存数据到MinIO")

                # 提取 EMT 数据
                PAresult = self.runner.result.getPlots()
                PAresult_values = list(PAresult)

                bus_voltage_data = np.array([trace['y'] for trace in PAresult_values[0]['data']['traces']])
                power_data = np.array([trace['y'] for trace in PAresult_values[1]['data']['traces']])
                frequency_data = np.array([trace['y'] for trace in PAresult_values[2]['data']['traces']]) * AnalysisConstants.FREQUENCY_BASE
                power_angle_data = np.array([trace['y'] for trace in PAresult_values[3]['data']['traces']])
                job = getattr(self, "_last_run_job", None) or {}
                step_time = job.get("args", {}).get("step_time", 0.01)
                voltage_ok, min_voltage = self.check_voltage(bus_voltage_data, step_time)
                frequency_ok, max_freq_deviation = self.check_frequency(frequency_data)
                power_angle_ok, max_power_angle_diff = self.check_power_angle_diff(power_angle_data)
                status = [voltage_ok, frequency_ok, power_angle_ok]
                check_results = [
                    min_voltage,
                    max_freq_deviation,
                    max_power_angle_diff,
                ]

                # 通过 Ray Actor 保存到 MinIO（不传递 minio_client，Actor 内部会创建）
                import ray
                result = ray.get(self.hdf5_writer.save_flow_emt.remote(
                    # 保存位置参数
                    self.save_to_local,
                    self.save_to_minio,
                    # MinIO 参数（不传递 minio_client，Actor 内部会创建）
                    bucket_name,
                    flow_object_path,
                    emt_object_path,
                    # 潮流数据参数
                    P_low,
                    P_high,
                    [self.pf_result['pf_setting']],
                    [self.pf_result['bus_result']],
                    [self.pf_result['acline_result']],
                    # EMT 数据参数
                    initial_state,
                    bus_voltage_data,
                    power_data,
                    frequency_data,
                    power_angle_data,
                    status,
                    check_results
                ))

                logger.info(f"[save_flow_emt_hdf5] Ray Actor 模式数据保存到MinIO完成")
                return result

            else:
                # 单机模式：直接调用 MinIO 保存函数
                logger.info("[save_flow_emt_hdf5] 使用单机模式保存数据到MinIO")

                # 提取 EMT 数据
                PAresult = self.runner.result.getPlots()
                PAresult_values = list(PAresult)

                bus_voltage_data = np.array([trace['y'] for trace in PAresult_values[0]['data']['traces']])
                power_data = np.array([trace['y'] for trace in PAresult_values[1]['data']['traces']])
                frequency_data = np.array([trace['y'] for trace in PAresult_values[2]['data']['traces']]) * AnalysisConstants.FREQUENCY_BASE
                power_angle_data = np.array([trace['y'] for trace in PAresult_values[3]['data']['traces']])
                job = getattr(self, "_last_run_job", None) or {}
                step_time = job.get("args", {}).get("step_time", 0.01)
                voltage_ok, min_voltage = self.check_voltage(bus_voltage_data, step_time)
                frequency_ok, max_freq_deviation = self.check_frequency(frequency_data)
                power_angle_ok, max_power_angle_diff = self.check_power_angle_diff(power_angle_data)
                status = [voltage_ok, frequency_ok, power_angle_ok]
                check_results = [
                    min_voltage,
                    max_freq_deviation,
                    max_power_angle_diff,
                ]

                if self.save_to_minio:
                    # 保存潮流结果到 MinIO
                    flow_url = save_flow_to_hdf5_minio(
                        self.minio_client,
                        bucket_name,
                        flow_object_path,
                        P_low,
                        P_high,
                        [self.pf_result['pf_setting']],
                        [self.pf_result['bus_result']],
                        [self.pf_result['acline_result']]
                    )

                    # 保存暂态结果到 MinIO
                    emt_url = save_emt_to_hdf5_minio(
                        self.minio_client,
                        bucket_name,
                        emt_object_path,
                        initial_state,
                        bus_voltage_data,
                        power_data,
                        frequency_data,
                        power_angle_data,
                        status,
                        check_results
                    )
                if self.save_to_local:
                    # 保存潮流结果到 MinIO
                    local_flow_url = save_flow_to_hdf5_local(
                        flow_object_path,
                        P_low,
                        P_high,
                        [self.pf_result['pf_setting']],
                        [self.pf_result['bus_result']],
                        [self.pf_result['acline_result']]
                    )

                    # 保存暂态结果到 MinIO
                    local_emt_url = save_emt_to_hdf5_local(
                        emt_object_path,
                        initial_state,
                        bus_voltage_data,
                        power_data,
                        frequency_data,
                        power_angle_data,
                        status,
                        check_results
                    )
                if self.save_to_local and not self.save_to_minio:
                    logger.info(f"[save_flow_emt_hdf5] 单机模式数据保存到本地完成 - flow_url={local_flow_url}, emt_url={local_emt_url}")
                    return {"flow_url": local_flow_url, "emt_url": local_emt_url}
                else:
                    logger.info(f"[save_flow_emt_hdf5] 单机模式数据保存到MinIO完成 - flow_url={flow_url}, emt_url={emt_url}")

                    return {"flow_url": flow_url, "emt_url": emt_url}

        except Exception as e:
            logger.error(f"[save_flow_emt_hdf5] 保存数据失败: {str(e)}", exc_info=True)
            raise

    def check_voltage(self, bus_voltage_data: np.ndarray, step_time: float) -> tuple[bool, float]:
        """
        检查电压稳定性，并返回最低电压值。

        Args:
            bus_voltage_data: 母线电压数据 (shape: [num_buses, num_steps])
            step_time: 仿真步长

        Returns:
            (如果电压稳定返回True, 否则返回False, 最低电压值 (p.u.))
        """
        logger.info("[check_voltage] 开始检查电压稳定性")
        logger.debug(f"[check_voltage] 母线数量={len(bus_voltage_data)}, step_time={step_time}s")

        min_voltage = 10.0  # 初始化为一个非常高的值

        try:
            is_stable = True
            
            # 优化：先计算全局最低电压，再进行持续时间判断
            if bus_voltage_data.size > 0:
                # 找到所有母线、所有时刻中的最小值
                min_voltage = np.min(bus_voltage_data)
            else:
                min_voltage = 0.0 # 处理空数据情况

            # 检查持续低压：这是判断稳定性的关键
            for i in range(len(bus_voltage_data)):
                voltage = bus_voltage_data[i]
                below_threshold_time = 0.0
                for j in range(len(voltage)):
                    
                    # 检查电压是否低于阈值
                    if voltage[j] < AnalysisConstants.VOLTAGE_LOW_THRESHOLD:
                        below_threshold_time += step_time
                    else:
                        below_threshold_time = 0.0

                    # 如果电压持续低于阈值超过限制时间，判定为不合格
                    if below_threshold_time >= AnalysisConstants.VOLTAGE_LOW_DURATION_LIMIT:
                        logger.warning(f'[check_voltage] 电压不合格 - 母线索引={i}, 持续低压时间={below_threshold_time:.4f}s')
                        is_stable = False
                        # 注意：为了报告完整性，即使找到不合格项，我们可能仍需遍历完所有母线
                        # 但根据原代码的逻辑，一旦发现不合格项就应该立即返回
                        return False, min_voltage
            
            if is_stable:
                logger.info("[check_voltage] 电压检查通过")
            
            return is_stable, min_voltage
        except Exception as e:
            logger.error(f"[check_voltage] 电压检查失败: {str(e)}", exc_info=True)
            # 异常情况下，返回 False，并返回当前已知的最低电压（或默认值）
            return False, min_voltage if min_voltage != 10.0 else 0.0
    def check_frequency(self, frequency_data: np.ndarray) -> tuple[bool, float]:
        """
        检查频率稳定性，并返回最大频率偏移值 (Hz)。

        Args:
            frequency_data: 频率数据 (np.ndarray)

        Returns:
            (如果频率稳定返回True, 否则返回False, 最大频率偏移 (Hz))
        """
        logger.info("[check_frequency] 开始检查频率稳定性")
        logger.debug(f"[check_frequency] 频率数据shape={frequency_data.shape if hasattr(frequency_data, 'shape') else len(frequency_data)}")

        max_freq_deviation = 0.0
        
        try:
            if frequency_data.size == 0:
                logger.warning("[check_frequency] 频率数据为空")
                return True, 0.0
                
            # 计算所有时刻的频率相对于额定频率 (50Hz 或 60Hz) 的偏移量
            # 假设 AnalysisConstants.RATED_FREQUENCY 存储了额定频率值（例如 50.0）
            # 如果没有额定频率常量，则直接检查 min/max 即可，这里我们假设您指的是频率偏差的绝对最大值
            
            # 检查是否超出范围 (稳定性判断)
            is_stable = np.all((frequency_data >= AnalysisConstants.FREQUENCY_MIN) &
                            (frequency_data <= AnalysisConstants.FREQUENCY_MAX))
                            
            # 计算最大频率偏移 (报告指标)
            # 偏移量 = 实际频率 - 额定频率。我们关心的是最大的绝对偏差
            # 如果 AnalysisConstants 中没有额定频率，我们用 (max_freq - min_freq) / 2 近似，或者只报告 max(abs(freq - 50))
            
            # 假设我们关注的是与额定频率的绝对最大偏差
            rated_freq = 50.0 # 假设额定频率是 50Hz
            if hasattr(AnalysisConstants, 'RATED_FREQUENCY'):
                rated_freq = AnalysisConstants.RATED_FREQUENCY
                
            # 计算绝对偏差的最大值
            max_freq_deviation = np.max(np.abs(frequency_data - rated_freq))
            
            if not is_stable:
                logger.warning(f'[check_frequency] 频率不合格 - 超出{AnalysisConstants.FREQUENCY_MIN}-{AnalysisConstants.FREQUENCY_MAX}Hz范围')
            else:
                logger.info("[check_frequency] 频率检查通过")
                
            # 返回稳定性结果和最大偏差
            return is_stable, max_freq_deviation
            
        except Exception as e:
            logger.error(f"[check_frequency] 频率检查失败: {str(e)}", exc_info=True)
            # 异常情况下返回 False 和 0.0
            return False, 0.0
    def check_power_angle_diff(self, power_angle_data: np.ndarray) -> tuple[bool, float]:
        """
        检查功角差，并返回最大功角差 (deg)。

        Args:
            power_angle_data: 功角数据 (shape: [num_generators, num_steps])

        Returns:
            (如果功角差合格返回True, 否则返回False, 最大功角差 (deg))
        """
        logger.info("[check_power_angle_diff] 开始检查功角差")
        logger.debug(f"[check_power_angle_diff] 发电机数量={len(power_angle_data)}")

        max_diff = 0.0

        try:
            power_angle_array = np.array(power_angle_data)
            num_generators = len(power_angle_array)
            
            if num_generators < 2:
                logger.info("[check_power_angle_diff] 发电机数量不足，功角差检查通过")
                return True, 0.0

            # 初始化一个空列表来存储所有时刻、所有发电机对的功角差
            all_diffs = []

            # 遍历每一对发电机
            for i in range(num_generators):
                for j in range(i + 1, num_generators):
                    # 功角差是两个发电机功角时间序列的逐点绝对差值
                    # 假设 power_angle_array[i] 和 power_angle_array[j] 都是时间序列
                    # 简化：原代码的四层循环有误，不应遍历 power_angle_array[i] 和 power_angle_array[j] 的内部
                    # 应该比较的是同一时刻 (k) 两个发电机 i 和 j 的功角
                    
                    # 计算两个时间序列的逐点差值
                    diff_series = np.abs(power_angle_array[i] - power_angle_array[j])
                    
                    # 记录这组发电机对的最大差值
                    all_diffs.append(np.max(diff_series))
                    
            # 找到所有发电机对、所有时刻中的最大差值 (报告指标)
            if all_diffs:
                max_diff = np.max(all_diffs)
            
            # 检查是否合格 (稳定性判断)
            if max_diff > AnalysisConstants.POWER_ANGLE_DIFF_MAX:
                logger.warning(f'[check_power_angle_diff] 功角不合格 - 最大角度差={max_diff:.2f}度')
                return False, max_diff
            
            logger.info("[check_power_angle_diff] 功角检查通过")
            return True, max_diff
            
        except Exception as e:
            logger.error(f"[check_power_angle_diff] 功角检查失败: {str(e)}", exc_info=True)
            # 异常情况下返回 False 和 0.0
            return False, 0.0
    def set_power_flow_settings(
        self,
        pf_settings: List[List[Any]],
        include_keys: bool = True
    ) -> None:
        """
        根据提供的潮流设置更新模型组件的潮流参数

        Args:
            pf_settings: 潮流设置的列表
            include_keys: 指示pf_settings中是否包含组件键
        """
        if include_keys:
            for setting in pf_settings:
                comp = self.project.getComponentByKey(setting[0])

                if setting[1] == 'gen_PQ':
                    comp.args['pf_P'] = setting[2]
                    comp.args['pf_Q'] = setting[3]
                elif setting[1] == 'gen_PV':
                    comp.args['pf_P'] = setting[2]
                    comp.args['pf_V'] = setting[3]
                elif setting[1] == 'gen_slack':
                    comp.args['pf_V'] = setting[2]
                    comp.args['pf_Theta'] = setting[3]
                elif setting[1] == 'PV_station':
                    comp.args['PG0'] = setting[2]
                    comp.args['QG0'] = setting[3]
                elif setting[1] == 'load':
                    comp.args['p'] = setting[2]
                    comp.args['q'] = setting[3]
        else:
            for i, setting in enumerate(pf_settings):
                if i < len(self.gen_keys):
                    comp = self.project.getComponentByKey(self.gen_keys[i])
                    if comp.definition != 'model/CloudPSS/PVStation':
                        bus_type = comp.args['BusType']
                        if bus_type == '0' or bus_type == 0:
                            comp.args['pf_P'] = setting[0]
                            comp.args['pf_Q'] = setting[1]
                        elif bus_type == '1' or bus_type == 1:
                            comp.args['pf_P'] = setting[0]
                            comp.args['pf_V'] = setting[1]
                        elif bus_type == '2' or bus_type == 2:
                            comp.args['pf_V'] = setting[0]
                            comp.args['pf_Theta'] = setting[1]
                    else:
                        comp.args['PG0'] = setting[0]
                        comp.args['QG0'] = setting[1]
                else:
                    comp = self.project.getComponentByKey(self.load_keys[i - len(self.gen_keys)])
                    comp.args['p'] = setting[0]
                    comp.args['q'] = setting[1]

    def get_bus_all_keys(self) -> np.ndarray:
        """
        获取所有母线组件的键（RIDs）

        Returns:
            包含所有母线键的NumPy数组
        """
        bus_keys = list(self.project.getComponentsByRid('model/CloudPSS/_newBus_3p').keys())
        return np.array(bus_keys)

    def get_generator_all_keys(self) -> np.ndarray:
        """
        获取所有发电机组件的键

        Returns:
            包含所有发电机键的NumPy数组
        """
        gen1_keys = list(self.project.getComponentsByRid('model/CloudPSS/SyncGeneratorRouter').keys())
        gen2_keys = list(self.project.getComponentsByRid('model/CloudPSS/_newACVoltageSource_3p').keys())
        gen3_keys = list(self.project.getComponentsByRid('model/CloudPSS/WGSource').keys())
        gen4_keys = list(self.project.getComponentsByRid('model/CloudPSS/PVStation').keys())

        gen_keys = np.concatenate([gen1_keys, gen2_keys, gen3_keys, gen4_keys])
        return gen_keys

    def get_load_all_keys(self) -> np.ndarray:
        """
        获取所有负荷组件的键

        Returns:
            包含所有负荷键的NumPy数组
        """
        load1_keys = list(self.project.getComponentsByRid('model/CloudPSS/_newExpLoad_3p'))
        return np.concatenate([load1_keys])

    def get_acline_all_keys(self) -> np.ndarray:
        """
        获取所有交流线路组件的键

        Returns:
            包含所有交流线路键的NumPy数组
        """
        acline1_keys = list(self.project.getComponentsByRid('model/CloudPSS/TransmissionLine'))
        return np.concatenate([acline1_keys])

    def get_power_flow_settings(self) -> List[List[Any]]:
        """
        获取当前模型中所有发电机和负荷的潮流设置

        Returns:
            包含潮流设置的列表
        """
        pf_setting = []

        for gen_key in self.gen_keys:
            comp = self.project.getComponentByKey(gen_key)

            if comp.definition != 'model/CloudPSS/PVStation':
                P = _extract_source_value(comp.args.get('pf_P'))
                Q = _extract_source_value(comp.args.get('pf_Q'))
                V = _extract_source_value(comp.args.get('pf_V'))
                theta = _extract_source_value(comp.args.get('pf_Theta'))
                bus_type = comp.args.get('BusType')

                if bus_type == '0' or bus_type == 0:
                    pf_setting.append([gen_key, 'gen_PQ', P, Q])
                elif bus_type == '1' or bus_type == 1:
                    pf_setting.append([gen_key, 'gen_PV', P, V])
                elif bus_type == '2' or bus_type == 2:
                    pf_setting.append([gen_key, 'gen_slack', V, theta])
            else:
                P = _extract_source_value(comp.args.get('PG0'))
                Q = _extract_source_value(comp.args.get('QG0'))
                pf_setting.append([gen_key, 'PV_station', P, Q])

        for load_key in self.load_keys:
            P = _extract_source_value(self.project.getComponentByKey(load_key).args.get('p'))
            Q = _extract_source_value(self.project.getComponentByKey(load_key).args.get('q'))
            pf_setting.append([load_key, 'load', P, Q])

        return pf_setting

    def get_transformer_all_keys(self) -> np.ndarray:
        """
        获取所有变压器组件的键

        Returns:
            包含所有变压器键的NumPy数组
        """
        trans1_keys = list(self.project.getComponentsByRid('model/CloudPSS/_newTransformer_3p2w'))
        trans2_keys = list(self.project.getComponentsByRid('model/CloudPSS/_newTransformer_3p3w'))
        return np.concatenate([trans1_keys, trans2_keys])

    def get_generator_all_label(self) -> List[str]:
        """
        获取所有发电机组件的标签

        Returns:
            包含所有发电机标签的列表
        """
        gen_label = []
        for key in self.gen_keys:
            gen = self.project.getComponentByKey(key)
            gen_label.append(gen.label)
        return gen_label

    def get_channel_all_keys(self) -> np.ndarray:
        """
        获取所有通道组件的键

        Returns:
            包含所有通道键的NumPy数组
        """
        channel_keys = list(self.project.getComponentsByRid('model/CloudPSS/_newChannel'))
        return np.concatenate([channel_keys])

    def get_transmissionLineMapping(self) -> Dict[str, int]:
        """
        获取输电线路映射

        Returns:
            线路键到索引的映射字典
        """
        key_list = self.project.getComponentsByRid("model/CloudPSS/TransmissionLine")
        return {item: idx + 1 for idx, item in enumerate(key_list)}

    def get_save_config(self) -> Dict[str, str]:
        """
        获取保存配置

        Returns:
            包含各类保存路径的字典
        """
        project_key = self.config['model']
        return {
            "CF": AnalysisConstants.HDF5_PATH_TEMPLATES["CF"].format(project_key=project_key),
            "CP": AnalysisConstants.HDF5_PATH_TEMPLATES["CP"].format(project_key=project_key),
            "ZG": AnalysisConstants.HDF5_PATH_TEMPLATES["ZG"].format(project_key=project_key),
            "ZB": AnalysisConstants.HDF5_PATH_TEMPLATES["ZB"].format(project_key=project_key)
        }
