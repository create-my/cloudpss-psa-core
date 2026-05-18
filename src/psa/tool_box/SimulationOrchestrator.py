from __future__ import annotations

import copy
import inspect
import itertools
import logging
import os
import random
import re
import traceback
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, Tuple

import numpy as np
import ray
from pydantic import Field

from psa.tool_box.AsyncTaskManager import AsyncTaskManager
from psa.tool_box.PowerSystemAnalysis import PowerSystemAnalysis
from psa.utils.SaveToLocal import save_emt_to_hdf5_local, save_flow_to_hdf5_local
from psa.utils.SaveToMinIO import save_emt_to_hdf5_minio, save_flow_to_hdf5_minio


logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


STATUS_KEY = "\u72b6\u6001"
TASK_ID_KEY = "\u4efb\u52a1ID"
CREATED_AT_KEY = "\u521b\u5efa\u65f6\u95f4"
STARTED_AT_KEY = "\u5f00\u59cb\u65f6\u95f4"
COMPLETED_AT_KEY = "\u5b8c\u6210\u65f6\u95f4"
TOTAL_SIM_KEY = "\u603b\u4eff\u771f\u6570"
COMPLETED_SIM_KEY = "\u5df2\u5b8c\u6210\u6570"
FAILED_SIM_KEY = "\u5931\u8d25\u6570"
ERROR_KEY = "\u9519\u8bef\u4fe1\u606f"
ERROR_DETAIL_KEY = "\u9519\u8bef\u8be6\u60c5"
STATUS_DESC_KEY = "\u72b6\u6001\u8bf4\u660e"


def _contains_minio_references(output: Any) -> bool:
    """Return True when a result looks like it contains exported file paths."""

    minio_like_keys = {
        "url",
        "path",
        "minio",
        "file_path",
        "object_path",
        "flow_url",
        "emt_url",
        "waveform",
        "href",
        "link",
    }
    url_pattern = re.compile(
        r"https?://[^\s]+|.*\.(?:h5|hdf5|png|jpg|jpeg|pdf|json|csv)$",
        re.IGNORECASE,
    )

    if isinstance(output, dict):
        for key, value in output.items():
            if any(token in str(key).lower() for token in minio_like_keys):
                return True
            if _contains_minio_references(value):
                return True
        return False

    if isinstance(output, str):
        return bool(url_pattern.match(output))

    if isinstance(output, (list, tuple)):
        return any(_contains_minio_references(item) for item in output)

    return False


@ray.remote
class HDF5WriterActor:
    """Optional centralized writer kept for compatibility with existing code."""

    def __init__(self) -> None:
        self.minio_client = None
        endpoint = os.getenv("MINIO_ENDPOINT")
        if endpoint:
            from minio import Minio

            self.minio_client = Minio(
                endpoint,
                access_key=os.getenv("MINIO_ACCESS_KEY"),
                secret_key=os.getenv("MINIO_SECRET_KEY"),
                secure=False,
            )
            logger.info("Initialized MinIO client for HDF5WriterActor")
        else:
            logger.info("MINIO_ENDPOINT is not set; HDF5WriterActor will only save locally")

    def _get_or_create_minio_client(self):
        if self.minio_client is not None:
            return self.minio_client

        endpoint = os.getenv("MINIO_ENDPOINT")
        if not endpoint:
            raise RuntimeError("MINIO_ENDPOINT is required when save_to_minio is enabled")

        from minio import Minio

        self.minio_client = Minio(
            endpoint,
            access_key=os.getenv("MINIO_ACCESS_KEY"),
            secret_key=os.getenv("MINIO_SECRET_KEY"),
            secure=False,
        )
        return self.minio_client

    def save_flow_emt(
        self,
        save_to_local: int,
        save_to_minio: int,
        bucket_name: str | None,
        flow_object_path: str,
        emt_object_path: str,
        P_low: float,
        P_high: float,
        pf_setting_list: List[Any],
        bus_V_list: List[Any],
        acline_result_list: List[Any],
        initial_state: List[Any],
        bus_voltage_data: np.ndarray,
        power_data: np.ndarray,
        frequency_data: np.ndarray,
        power_angle_data: np.ndarray,
        status: List[Any] | None = None,
        check_results: List[Any] | None = None,
    ) -> Dict[str, str]:
        flow_result = None
        emt_result = None
        status = status if status is not None else []
        check_results = check_results if check_results is not None else []

        if save_to_minio:
            minio_client = self._get_or_create_minio_client()
            flow_result = save_flow_to_hdf5_minio(
                minio_client,
                bucket_name,
                flow_object_path,
                P_low,
                P_high,
                pf_setting_list,
                bus_V_list,
                acline_result_list,
            )
            emt_result = save_emt_to_hdf5_minio(
                minio_client,
                bucket_name,
                emt_object_path,
                initial_state,
                bus_voltage_data,
                power_data,
                frequency_data,
                power_angle_data,
                status,
                check_results,
            )

        if save_to_local:
            flow_result = save_flow_to_hdf5_local(
                flow_object_path,
                P_low,
                P_high,
                pf_setting_list,
                bus_V_list,
                acline_result_list,
            )
            emt_result = save_emt_to_hdf5_local(
                emt_object_path,
                initial_state,
                bus_voltage_data,
                power_data,
                frequency_data,
                power_angle_data,
                status,
                check_results,
            )

        if flow_result is None or emt_result is None:
            raise RuntimeError("No HDF5 output was produced")

        return {"flow_url": flow_result, "emt_url": emt_result}


class SimulationOrchestrator:
    """Execute a single flow definition step by step on one PSA instance."""

    def __init__(self, tool_instance: PowerSystemAnalysis):
        self.tool_instance = tool_instance

    def _build_final_args(self, method, params: Dict[str, Any], results: Dict[str, Any]) -> Dict[str, Any]:
        signature = inspect.signature(method)
        final_args: Dict[str, Any] = {}
        for param_name in signature.parameters:
            if param_name in params:
                final_args[param_name] = params[param_name]
            elif param_name in results:
                final_args[param_name] = results[param_name]
        return final_args

    def run_steps(self, steps: List[Dict[str, Any]]) -> Dict[str, Any]:
        logger.info("Running flow with %s steps", len(steps))
        results: Dict[str, Any] = {}
        saved_results: Dict[str, Any] = {}
        last_output: Dict[str, Any] | None = None

        for idx, step in enumerate(steps, start=1):
            method_name = step["name"]
            params = step.get("params", {})

            try:
                method = getattr(self.tool_instance, method_name)
            except AttributeError:
                return {
                    "error": f"Method not found: {method_name}",
                    "error_type": "AttributeError",
                    "failed_step": method_name,
                    "step_index": idx,
                }

            final_args = self._build_final_args(method, params, results)
            logger.info("Step %s/%s: %s", idx, len(steps), method_name)

            try:
                output = method(**final_args)
            except Exception as exc:
                return {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "failed_step": method_name,
                    "step_index": idx,
                    "traceback": traceback.format_exc(),
                }

            if isinstance(output, dict):
                results.update(output)
                last_output = output
            else:
                last_output = {"result": output}

            if last_output and _contains_minio_references(last_output):
                saved_results[method_name] = copy.deepcopy(last_output)

        if last_output is None:
            last_output = {}

        if saved_results:
            return {"final_result": last_output, "files_results": saved_results}
        return last_output


@ray.remote
def run_simulation(tool_instance, steps, sim_id, hdf5_writer=None):
    """Compatibility entrypoint retained for older Ray-based callers."""

    if hdf5_writer is not None:
        tool_instance.hdf5_writer = hdf5_writer

    orchestrator = SimulationOrchestrator(tool_instance)
    try:
        result = orchestrator.run_steps(steps)
        if isinstance(result, dict) and "error" in result:
            result.setdefault("sim_id", sim_id)
        return result
    except Exception as exc:
        return {
            "error": str(exc),
            "error_type": type(exc).__name__,
            "sim_id": sim_id,
            "traceback": traceback.format_exc(),
        }


def is_spec_dict(value: Any) -> bool:
    return isinstance(value, dict) and any(key in value for key in ("choices", "range", "random"))


def merge_zip_groups(zip_list: List[List[str]]) -> List[List[str]]:
    merged: List[List[str]] = []
    working = [list(group) for group in zip_list]
    while working:
        current = set(working.pop(0))
        changed = True
        while changed:
            changed = False
            for group in working[:]:
                if current.intersection(group):
                    current.update(group)
                    working.remove(group)
                    changed = True
        merged.append(sorted(current))
    return merged


def expand_spec(spec: Dict[str, Any]) -> List[Any]:
    if "choices" in spec:
        return list(spec["choices"])

    if "range" in spec:
        range_spec = spec["range"]
        if isinstance(range_spec, list) and len(range_spec) >= 2:
            start, end = range_spec[0], range_spec[1]
            step = range_spec[2] if len(range_spec) >= 3 else 1
        elif isinstance(range_spec, dict):
            start = range_spec["start"]
            end = range_spec["end"]
            step = range_spec.get("step", 1)
        else:
            raise ValueError(f"Unsupported range spec: {range_spec}")
        return list(np.arange(start, end + step, step))

    if "random" in spec:
        random_spec = spec["random"]
        if isinstance(random_spec, list) and len(random_spec) >= 3:
            low, high, count = random_spec[0], random_spec[1], random_spec[2]
        elif isinstance(random_spec, dict):
            low = random_spec["low"]
            high = random_spec["high"]
            count = random_spec.get("count", random_spec.get("n", 1))
        else:
            raise ValueError(f"Unsupported random spec: {random_spec}")
        return [random.uniform(low, high) for _ in range(int(count))]

    return [spec]


def expand_value(value: Any) -> List[Any]:
    if is_spec_dict(value):
        return expand_spec(value)
    if isinstance(value, dict):
        return expand_params_recursive(value)
    return [value]


def expand_params_recursive(params: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not params:
        return [{}]

    expanded_each: Dict[str, List[Any]] = {}
    for key, value in params.items():
        expanded_each[key] = expand_value(value)

    keys = list(expanded_each.keys())
    variants = itertools.product(*(expanded_each[key] for key in keys))
    return [{key: value for key, value in zip(keys, variant)} for variant in variants]


def get_nested_value(data: Dict[str, Any], path: str) -> Tuple[bool, Any]:
    current: Any = data
    for segment in path.split("."):
        if not isinstance(current, dict) or segment not in current:
            return False, None
        current = current[segment]
    return True, current


def set_nested_value(data: Dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    current = data
    for segment in parts[:-1]:
        if segment not in current or not isinstance(current[segment], dict):
            current[segment] = {}
        current = current[segment]
    current[parts[-1]] = value


def deep_update_nested(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update_nested(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def get_param_base_values_from_spec(step_params: Dict[str, Any], param_subpath: str) -> List[Any]:
    ok, value = get_nested_value(step_params, param_subpath)
    if not ok:
        return []
    if is_spec_dict(value):
        return expand_spec(value)
    if isinstance(value, list):
        return list(value)
    return [value]


def expand_steps_to_batches(flow_def: Dict[str, Any]) -> List[List[Dict[str, Any]]]:
    base_steps = flow_def.get("steps", [])
    if not base_steps:
        return []

    top_zip = flow_def.get("zip", [])
    if top_zip and isinstance(top_zip[0], str):
        top_zip = [top_zip]
    if top_zip:
        top_zip = merge_zip_groups(top_zip)

    if not top_zip:
        per_step_variants = [expand_params_recursive(step.get("params", {})) for step in base_steps]
        batches: List[List[Dict[str, Any]]] = []
        for variant_product in itertools.product(*per_step_variants):
            batch: List[Dict[str, Any]] = []
            for step_def, param_variant in zip(base_steps, variant_product):
                batch.append({"name": step_def["name"], "params": copy.deepcopy(param_variant)})
            batches.append(batch)
        return batches

    step_name_to_params = {step["name"]: step.get("params", {}) for step in base_steps}
    per_group_batches: List[List[List[Dict[str, Any]]]] = []

    for zip_group in top_zip:
        parsed_paths: List[Tuple[str, str]] = []
        values_lists: List[List[Any]] = []

        for path in zip_group:
            if "." not in path:
                raise ValueError(f"zip path must be in 'stepName.paramPath' format: {path}")
            step_name, param_subpath = path.split(".", 1)
            if step_name not in step_name_to_params:
                raise ValueError(f"Unknown step referenced by zip: {step_name}")
            parsed_paths.append((step_name, param_subpath))
            base_values = get_param_base_values_from_spec(step_name_to_params[step_name], param_subpath)
            if not base_values:
                raise ValueError(f"No candidate values found for zip path: {path}")
            values_lists.append(base_values)

        lengths = [len(items) for items in values_lists]
        if len(set(lengths)) != 1:
            raise ValueError(f"zip value counts do not match: {list(zip(zip_group, lengths))}")

        group_batches: List[List[Dict[str, Any]]] = []
        for index in range(lengths[0]):
            batch = copy.deepcopy(base_steps)
            for (step_name, param_subpath), values in zip(parsed_paths, values_lists):
                target_value = values[index]
                for step in batch:
                    if step["name"] == step_name:
                        set_nested_value(step.setdefault("params", {}), param_subpath, target_value)
                        break
            group_batches.append(batch)
        per_group_batches.append(group_batches)

    combined_batches: List[List[Dict[str, Any]]] = []
    for grouped_product in itertools.product(*per_group_batches):
        merged = copy.deepcopy(base_steps)
        for group_batch in grouped_product:
            for index, step in enumerate(group_batch):
                deep_update_nested(merged[index].setdefault("params", {}), step.get("params", {}))
        combined_batches.append(merged)

    resolved_batches: List[List[Dict[str, Any]]] = []
    for template in combined_batches:
        per_step_variants = [expand_params_recursive(step.get("params", {})) for step in template]
        for variant_product in itertools.product(*per_step_variants):
            batch: List[Dict[str, Any]] = []
            for step_def, param_variant in zip(template, variant_product):
                batch.append({"name": step_def["name"], "params": copy.deepcopy(param_variant)})
            resolved_batches.append(batch)

    return resolved_batches


def _validate_flow(flow: Dict[str, Any]) -> None:
    if not isinstance(flow, dict):
        raise ValueError(f"flow must be a dict, got {type(flow)}")
    if "steps" not in flow:
        raise ValueError("flow must contain 'steps'")
    if not isinstance(flow["steps"], list) or not flow["steps"]:
        raise ValueError("flow['steps'] must be a non-empty list")


def _resolve_num_cpus(num_cpus: Optional[int]) -> int:
    if num_cpus is not None:
        if not isinstance(num_cpus, int) or num_cpus <= 0:
            raise ValueError(f"num_cpus must be a positive integer, got {num_cpus}")
        return num_cpus

    env_value = os.getenv("RAY_NUM_CPUS")
    if env_value:
        parsed = int(env_value)
        if parsed <= 0:
            raise ValueError(f"RAY_NUM_CPUS must be positive, got {parsed}")
        return parsed

    return max(1, (os.cpu_count() or 2) - 1)


def _prepare_batches(flow: Dict[str, Any], num_simulations: Optional[int]) -> List[List[Dict[str, Any]]]:
    batches = expand_steps_to_batches(flow)
    if not batches:
        raise ValueError("No simulation batches were generated from flow")

    if num_simulations is None:
        return batches

    if not isinstance(num_simulations, int) or num_simulations <= 0:
        raise ValueError(f"num_simulations must be a positive integer, got {num_simulations}")

    if len(batches) == 1:
        return [copy.deepcopy(batches[0]) for _ in range(num_simulations)]

    return batches


def parallel_run(
    flow: Annotated[
        dict[str, Any],
        Field(description="Simulation flow definition with a steps list."),
    ],
    num_simulations: Annotated[
        Optional[int],
        Field(description="Repeat count when the flow expands to exactly one batch."),
    ] = None,
    num_cpus: Annotated[
        Optional[int],
        Field(description="Reserved for compatibility; currently used for validation only."),
    ] = None,
    batch_id: Annotated[
        Optional[str],
        Field(description="Batch identifier used for exported filenames."),
    ] = None,
) -> list:
    """Execute one or more expanded flows and return per-simulation results."""

    _validate_flow(flow)
    _resolve_num_cpus(num_cpus)
    batches = _prepare_batches(flow, num_simulations)

    results: List[Dict[str, Any]] = []
    for sim_id, steps in enumerate(batches):
        tool_instance = PowerSystemAnalysis()
        if batch_id:
            tool_instance.batch_id = batch_id
            tool_instance.is_batch_mode = True

        orchestrator = SimulationOrchestrator(tool_instance)
        try:
            result = orchestrator.run_steps(steps)
        except Exception as exc:
            result = {
                "error": str(exc),
                "error_type": type(exc).__name__,
                "sim_id": sim_id,
                "traceback": traceback.format_exc(),
            }

        if isinstance(result, dict) and "sim_id" not in result:
            result["sim_id"] = sim_id
        results.append(result)

    return results


def get_step_temp() -> Dict[str, Any]:
    steps = [
        {"name": "initModelAndCreateSACanvas"},
        {"name": "createOrUpdateConfig", "optional": True},
        {"name": "createOrUpdateJob", "optional": True},
        {"name": "power_flow_sample_simple_ramdom"},
        {
            "name": "generate_random_fault_params_set_N_1_or_setN_1_GroundFault",
            "description": "Replace this placeholder with a concrete fault step before submission.",
        },
        {"name": "addComponentOutputMeasures"},
        {"name": "runProject"},
        {"name": "save_flow_emt_hdf5"},
        {"name": "extract_and_check_data"},
    ]
    return {"steps": steps}


def get_default_config(
    cloudpss_model: Annotated[
        str,
        Field(
            description="Full CloudPSS model id, e.g. model/username/modelname",
            pattern=r"^model/[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+$",
        ),
    ]
):
    sa = PowerSystemAnalysis()
    sa.initModelAndCreateSACanvas(cloudpss_model)
    return {
        "emts": sa.getCurrentJob(stype="emtps", jobName="SA_\u7535\u78c1\u6682\u6001\u4eff\u771f"),
        "pf": sa.getCurrentJob(stype="power-flow", jobName="SA_\u6f6e\u6d41\u8ba1\u7b97"),
        "config": sa.getCurrentConfig(configName="SA_\u53c2\u6570\u65b9\u6848"),
    }


_task_manager: AsyncTaskManager | None = None


def _get_task_manager() -> AsyncTaskManager:
    global _task_manager
    if _task_manager is None:
        _task_manager = AsyncTaskManager()
    return _task_manager


def _get_error_detail(task_manager: AsyncTaskManager, task_id: str) -> str | None:
    error_log = task_manager._get_task_dir(task_id) / "error.log"
    if not error_log.exists():
        return None
    try:
        return error_log.read_text(encoding="utf-8")
    except Exception:
        return None


def _build_status_payload(task_manager: AsyncTaskManager, task_id: str) -> Dict[str, Any] | None:
    task_manager.get_task_status(task_id)
    metadata = task_manager._load_metadata(task_id)
    if metadata is None:
        return None

    if metadata.status == "running":
        description = f"\u6b63\u5728\u6267\u884c {metadata.total_simulations} \u4e2a\u4eff\u771f\u4efb\u52a1"
    elif metadata.status == "completed":
        description = (
            f"\u5df2\u5b8c\u6210 {metadata.completed_simulations} \u4e2a\uff0c"
            f"\u5931\u8d25 {metadata.failed_simulations} \u4e2a"
        )
    elif metadata.status == "pending":
        description = "\u7b49\u5f85\u6267\u884c"
    elif metadata.status == "failed":
        description = f"\u4efb\u52a1\u5931\u8d25: {metadata.error_message or '-'}"
    else:
        description = metadata.status

    payload: Dict[str, Any] = {
        TASK_ID_KEY: metadata.task_id,
        CREATED_AT_KEY: metadata.created_at,
        STARTED_AT_KEY: metadata.started_at or "-",
        COMPLETED_AT_KEY: metadata.completed_at or "-",
        STATUS_KEY: metadata.status,
        TOTAL_SIM_KEY: metadata.total_simulations,
        COMPLETED_SIM_KEY: metadata.completed_simulations,
        FAILED_SIM_KEY: metadata.failed_simulations,
        ERROR_KEY: metadata.error_message or "-",
        STATUS_DESC_KEY: description,
    }

    if metadata.status == "failed":
        error_detail = _get_error_detail(task_manager, task_id)
        if error_detail:
            payload[ERROR_DETAIL_KEY] = error_detail

    return payload


def submit_batch_simulation(
    flow: Annotated[
        dict[str, Any],
        Field(description="Simulation flow definition with a steps list."),
    ],
    num_simulations: Annotated[
        Optional[int],
        Field(description="Repeat count when the flow expands to exactly one batch."),
    ] = None,
    num_cpus: Annotated[
        Optional[int],
        Field(description="Reserved CPU count hint for compatibility."),
    ] = None,
) -> dict[str, str]:
    _validate_flow(flow)
    if num_simulations is not None and (not isinstance(num_simulations, int) or num_simulations <= 0):
        raise ValueError(f"num_simulations must be a positive integer, got {num_simulations}")
    if num_cpus is not None and (not isinstance(num_cpus, int) or num_cpus <= 0):
        raise ValueError(f"num_cpus must be a positive integer, got {num_cpus}")

    task_manager = _get_task_manager()
    task_id = task_manager.submit_task(flow, num_simulations, num_cpus)
    return {
        "task_id": task_id,
        "message": "\u4efb\u52a1\u5df2\u63d0\u4ea4\uff0c\u6b63\u5728\u540e\u53f0\u6267\u884c",
        "tip": f"\u4f7f\u7528 query_batch_simulation_status('{task_id}') \u67e5\u8be2\u4efb\u52a1\u72b6\u6001",
    }


def query_batch_simulation_status(
    task_id: Annotated[str, Field(description="Task id returned by submit_batch_simulation")]
) -> dict[str, Any]:
    task_manager = _get_task_manager()
    payload = _build_status_payload(task_manager, task_id)
    if payload is None:
        return {
            "error": f"\u4efb\u52a1 {task_id} \u4e0d\u5b58\u5728",
            "tip": "\u53ef\u4f7f\u7528 list_batch_simulation_tasks() \u67e5\u770b\u53ef\u7528\u4efb\u52a1",
        }
    return payload


def get_batch_simulation_result(
    task_id: Annotated[str, Field(description="Task id returned by submit_batch_simulation")]
) -> Any:
    task_manager = _get_task_manager()
    metadata = task_manager._load_metadata(task_id)
    if metadata is None:
        return {
            "error": f"\u4efb\u52a1 {task_id} \u4e0d\u5b58\u5728",
            "tip": "\u8bf7\u68c0\u67e5 task_id \u662f\u5426\u6b63\u786e",
        }

    if metadata.status != "completed":
        return {
            "error": f"\u4efb\u52a1\u5c1a\u672a\u5b8c\u6210\uff0c\u5f53\u524d\u72b6\u6001: {metadata.status}",
            "tip": f"\u4f7f\u7528 query_batch_simulation_status('{task_id}') \u67e5\u770b\u4efb\u52a1\u8fdb\u5ea6",
        }

    full_result = task_manager._load_result(task_id)
    if full_result is None:
        return {
            "error": f"\u4efb\u52a1 {task_id} \u7684\u7ed3\u679c\u4e0d\u5b58\u5728",
            "tip": "\u8bf7\u68c0\u67e5\u4efb\u52a1\u76ee\u5f55\u4e0b\u7684 result.json",
        }

    result_file = task_manager._get_task_dir(task_id) / "result.json"
    payload: Dict[str, Any] = {"result_file": str(result_file.absolute())}

    if isinstance(full_result, list):
        total_count = len(full_result)
        payload["result"] = full_result
        payload["total_count"] = total_count
        payload["returned_count"] = total_count
        payload["truncated"] = False
        return payload

    payload["result"] = full_result
    return payload


def list_batch_simulation_tasks(
    status_filter: Annotated[
        Optional[str],
        Field(description="Optional status filter: pending/running/completed/failed"),
    ] = None,
    limit: Annotated[int, Field(description="Maximum number of tasks to return")] = 100,
) -> list[dict[str, Any]]:
    task_manager = _get_task_manager()
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")

    tasks: List[Dict[str, Any]] = []
    tasks_dir = Path(task_manager.tasks_dir)
    if not tasks_dir.exists():
        return tasks

    for task_dir in sorted(tasks_dir.iterdir(), reverse=True):
        if not task_dir.is_dir():
            continue
        task_id = task_dir.name
        payload = _build_status_payload(task_manager, task_id)
        if payload is None:
            continue
        if status_filter and payload.get(STATUS_KEY) != status_filter:
            continue
        tasks.append(payload)
        if len(tasks) >= limit:
            break

    return tasks


def clear_batch_simulation_tasks() -> dict[str, Any]:
    task_manager = _get_task_manager()
    return task_manager.clear_all_tasks()
