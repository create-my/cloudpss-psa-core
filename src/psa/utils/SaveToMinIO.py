from __future__ import annotations

import csv
import io
import json
import logging
import os
import socket
import tempfile
import time
import uuid
from datetime import datetime
from typing import Any, Optional

import h5py
import numpy as np

logger = logging.getLogger(__name__)


def _safe_get_env(key: str, default: Optional[str] = None) -> str:
    value = os.getenv(key, default)
    if value is None:
        raise RuntimeError(f"Environment variable {key} is not set")
    return value


def get_local_ip() -> str:
    del socket
    _safe_get_env("MINIO_ENDPOINT")
    return "http://" + _safe_get_env("MINIO_ENDPOINT") + "/"


def _ensure_bucket_public(minio_client, bucket_name: str) -> None:
    if not minio_client.bucket_exists(bucket_name):
        minio_client.make_bucket(bucket_name)
        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"AWS": ["*"]},
                    "Action": ["s3:GetObject"],
                    "Resource": [f"arn:aws:s3:::{bucket_name}/*"],
                }
            ],
        }
        minio_client.set_bucket_policy(bucket_name, json.dumps(policy))


def upload_plotly_to_minio(fig_obj, minio_client, bucket_name: str, object_name: str, format: str = "png") -> str:
    try:
        img_bytes = fig_obj.to_image(format=format)
    except Exception as exc:
        html_object_name = str(os.path.splitext(object_name)[0] + ".html")
        logger.warning(
            "Plotly static image export failed for %s, falling back to HTML: %s",
            object_name,
            exc,
        )
        return upload_plotly_html_to_minio(fig_obj, minio_client, bucket_name, html_object_name)

    img_buffer = io.BytesIO(img_bytes)
    img_buffer.seek(0)
    _ensure_bucket_public(minio_client, bucket_name)
    minio_client.put_object(
        bucket_name,
        object_name,
        img_buffer,
        length=len(img_bytes),
        content_type=f"image/{format}",
    )
    return get_local_ip() + f"{bucket_name}/{object_name}"


def upload_plotly_html_to_minio(fig_obj, minio_client, bucket_name: str, object_name: str) -> str:
    html_str = fig_obj.to_html(include_plotlyjs="cdn", full_html=True)
    html_bytes = html_str.encode("utf-8")
    html_buffer = io.BytesIO(html_bytes)
    _ensure_bucket_public(minio_client, bucket_name)
    minio_client.put_object(
        bucket_name,
        object_name,
        html_buffer,
        length=len(html_bytes),
        content_type="text/html",
    )
    return get_local_ip() + f"{bucket_name}/{object_name}"


def upload_matplotlib_to_minio(plt_obj, minio_client, bucket_name: str, object_name: str, format: str = "png") -> str:
    img_buffer = io.BytesIO()
    plt_obj.savefig(img_buffer, format=format)
    img_bytes = img_buffer.getvalue()
    img_buffer.seek(0)
    _ensure_bucket_public(minio_client, bucket_name)
    minio_client.put_object(
        bucket_name,
        object_name,
        img_buffer,
        length=len(img_bytes),
        content_type=f"image/{format}",
    )
    return get_local_ip() + f"{bucket_name}/{object_name}"


def upload_json_to_minio(json_data: Any, minio_client, bucket_name: str, object_name: str, format: str = "application/json") -> str:
    del format
    json_bytes = json.dumps(json_data, ensure_ascii=False, indent=2).encode("utf-8")
    json_buffer = io.BytesIO(json_bytes)
    _ensure_bucket_public(minio_client, bucket_name)
    minio_client.put_object(
        bucket_name,
        object_name,
        json_buffer,
        length=len(json_bytes),
        content_type="application/json",
    )
    return get_local_ip() + f"{bucket_name}/{object_name}"


def upload_text_to_minio(text: str, minio_client, bucket_name: str, object_name: str, format: str = "text/plain") -> str:
    del format
    text_bytes = text.encode("utf-8")
    text_buffer = io.BytesIO(text_bytes)
    _ensure_bucket_public(minio_client, bucket_name)
    minio_client.put_object(
        bucket_name,
        object_name,
        text_buffer,
        length=len(text_bytes),
        content_type="text/plain",
    )
    return get_local_ip() + f"{bucket_name}/{object_name}"


def upload_csv_to_minio(rows: list[dict[str, Any]] | list[list[Any]], minio_client, bucket_name: str, object_name: str) -> str:
    buffer = io.StringIO()
    if rows and isinstance(rows[0], dict):
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(buffer, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)  # type: ignore[arg-type]
    else:
        writer = csv.writer(buffer)
        writer.writerows(rows)
    payload = buffer.getvalue().encode("utf-8")
    binary = io.BytesIO(payload)
    _ensure_bucket_public(minio_client, bucket_name)
    minio_client.put_object(
        bucket_name,
        object_name,
        binary,
        length=len(payload),
        content_type="text/csv",
    )
    return get_local_ip() + f"{bucket_name}/{object_name}"


def _create_temp_hdf5_file() -> str:
    fd, path = tempfile.mkstemp(suffix=".h5")
    os.close(fd)
    return path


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


def _upload_local_file_to_minio(local_path: str, minio_client, bucket_name: str, object_name: str, content_type: str) -> str:
    _ensure_bucket_public(minio_client, bucket_name)
    minio_client.fput_object(bucket_name, object_name, local_path, content_type=content_type)
    return get_local_ip() + f"{bucket_name}/{object_name}"


def save_flow_to_hdf5_minio(
    minio_client,
    bucket_name: str,
    object_name: str,
    P_low: float,
    P_high: float,
    pf_setting_list,
    bus_V_list,
    acline_result_list,
) -> str:
    local_path = _create_temp_hdf5_file()
    try:
        with h5py.File(local_path, "a") as file_obj:
            group = file_obj.require_group(f"{P_low}_{P_high}")
            _create_or_append_hdf5_dataset(group, "pf_setting", _as_array(pf_setting_list))
            _create_or_append_hdf5_dataset(group, "bus_V", _as_array(bus_V_list))
            _create_or_append_hdf5_dataset(group, "acline_result", _as_array(acline_result_list))
        return _upload_local_file_to_minio(local_path, minio_client, bucket_name, object_name, "application/x-hdf5")
    finally:
        if os.path.exists(local_path):
            os.remove(local_path)


def save_emt_to_hdf5_minio(
    minio_client,
    bucket_name: str,
    object_name: str,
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
    local_path = _create_temp_hdf5_file()
    try:
        with h5py.File(local_path, "a") as file_obj:
            group = file_obj.require_group(str(fault_start_time))
            _create_or_append_hdf5_dataset(group, "values", _as_array(values))
            _create_or_append_hdf5_dataset(group, "info", _as_array(info))
            _create_or_append_hdf5_dataset(group, "axis", _as_array(axis))
            _create_or_append_hdf5_dataset(group, "data_names", _as_array(data_names))
            _create_or_append_hdf5_dataset(group, "status", _as_array(status))
            _create_or_append_hdf5_dataset(group, "check_results", _as_array(check_results))
        return _upload_local_file_to_minio(local_path, minio_client, bucket_name, object_name, "application/x-hdf5")
    finally:
        if os.path.exists(local_path):
            os.remove(local_path)
