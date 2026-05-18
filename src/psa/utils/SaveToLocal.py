from __future__ import annotations

import csv
import json
import logging
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import h5py
import numpy as np

logger = logging.getLogger(__name__)


def _safe_get_env(key: str, default: Optional[str] = None) -> str:
    value = os.getenv(key, default)
    if value is None:
        raise RuntimeError(f"Environment variable {key} is not set")
    return value


def _get_local_base_dir() -> str:
    return _safe_get_env("PSA_LOCAL_SAVE_DIR", os.getcwd())


def _build_local_path(object_name: str) -> str:
    base_dir = _get_local_base_dir()
    local_path = os.path.normpath(os.path.join(base_dir, object_name))
    parent = os.path.dirname(local_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return local_path


def upload_plotly_to_local(fig_obj, object_name: str, format: str = "png") -> str:
    local_path = _build_local_path(object_name)
    try:
        img_bytes = fig_obj.to_image(format=format)
    except Exception as exc:
        fallback_path = str(Path(local_path).with_suffix(".html"))
        logger.warning(
            "Plotly static image export failed for %s, falling back to HTML: %s",
            object_name,
            exc,
        )
        with open(fallback_path, "w", encoding="utf-8") as file_obj:
            file_obj.write(fig_obj.to_html(include_plotlyjs="cdn", full_html=True))
        return fallback_path
    with open(local_path, "wb") as file_obj:
        file_obj.write(img_bytes)
    return local_path


def upload_plotly_html_to_local(fig_obj, object_name: str) -> str:
    local_path = _build_local_path(object_name)
    with open(local_path, "w", encoding="utf-8") as file_obj:
        file_obj.write(fig_obj.to_html(include_plotlyjs="cdn", full_html=True))
    return local_path


def upload_matplotlib_to_local(plt_obj, object_name: str, format: str = "png") -> str:
    local_path = _build_local_path(object_name)
    plt_obj.savefig(local_path, format=format)
    return local_path


def upload_json_to_local(json_data: Any, object_name: str, format: str = "application/json") -> str:
    del format
    local_path = _build_local_path(object_name)
    with open(local_path, "w", encoding="utf-8") as file_obj:
        json.dump(json_data, file_obj, ensure_ascii=False, indent=2)
    return local_path


def upload_text_to_local(text: str, object_name: str, format: str = "text/plain") -> str:
    del format
    local_path = _build_local_path(object_name)
    with open(local_path, "w", encoding="utf-8") as file_obj:
        file_obj.write(text)
    return local_path


def upload_csv_to_local(rows: list[dict[str, Any]] | list[list[Any]], object_name: str) -> str:
    local_path = _build_local_path(object_name)
    with open(local_path, "w", newline="", encoding="utf-8") as file_obj:
        if rows and isinstance(rows[0], dict):
            fieldnames = list(rows[0].keys())
            writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)  # type: ignore[arg-type]
        else:
            writer = csv.writer(file_obj)
            writer.writerows(rows)
    return local_path


def generate_local_hdf5_path(
    project_key: str,
    base_path: str,
    file_prefix: str,
    batch_id: Optional[str] = None,
) -> str:
    now = datetime.now()
    if batch_id:
        filename = f"{batch_id}_{file_prefix}.h5"
    else:
        timestamp = time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())
        unique_id = uuid.uuid4().hex[:6]
        filename = f"{file_prefix}_{timestamp}_{unique_id}.h5"
    return f"{project_key}/{base_path}/{now.year}/{now.month}/{now.day}/{filename}"


def _as_array(data: Any) -> np.ndarray:
    arr = np.asarray(data)
    if arr.dtype.kind in {"U", "O"}:
        return arr.astype(h5py.string_dtype(encoding="utf-8"))
    return arr


def _create_or_append_hdf5_dataset(group: h5py.Group, dataset_name: str, data: np.ndarray) -> None:
    if dataset_name in group:
        dataset = group[dataset_name]
        old_shape = dataset.shape
        new_shape = (old_shape[0] + data.shape[0],) + dataset.shape[1:]
        dataset.resize(new_shape)
        dataset[old_shape[0]:] = data
        return

    group.create_dataset(
        dataset_name,
        data=data,
        maxshape=(None,) + data.shape[1:],
        chunks=True,
    )


def save_flow_to_hdf5_local(
    object_path: str,
    P_low: float,
    P_high: float,
    pf_setting_list,
    bus_V_list,
    acline_result_list,
) -> str:
    local_path = _build_local_path(object_path)
    pf_setting_arr = _as_array(pf_setting_list)
    bus_v_arr = _as_array(bus_V_list)
    acline_arr = _as_array(acline_result_list)
    group_name = f"{P_low}_{P_high}"

    with h5py.File(local_path, "a") as file_obj:
        group = file_obj.require_group(group_name)
        _create_or_append_hdf5_dataset(group, "pf_setting", pf_setting_arr)
        _create_or_append_hdf5_dataset(group, "bus_V", bus_v_arr)
        _create_or_append_hdf5_dataset(group, "acline_result", acline_arr)
    return local_path


def save_emt_to_hdf5_local(
    object_path: str,
    values,
    info,
    axis,
    data_names,
    status,
    check_results,
    fault_start_time: float = 3,
    savePath: str = "CF",
) -> str:
    del savePath
    local_path = _build_local_path(object_path)
    values_arr = _as_array(values)
    axis_arr = _as_array(axis)
    info_arr = _as_array(info)
    data_names_arr = _as_array(data_names)
    status_arr = _as_array(status)
    check_results_arr = _as_array(check_results)

    with h5py.File(local_path, "a") as file_obj:
        group_name = str(fault_start_time)
        group = file_obj.require_group(group_name)
        _create_or_append_hdf5_dataset(group, "values", values_arr)
        _create_or_append_hdf5_dataset(group, "axis", axis_arr)
        _create_or_append_hdf5_dataset(group, "info", info_arr)
        _create_or_append_hdf5_dataset(group, "data_names", data_names_arr)
        _create_or_append_hdf5_dataset(group, "status", status_arr)
        _create_or_append_hdf5_dataset(group, "check_results", check_results_arr)
    return local_path
