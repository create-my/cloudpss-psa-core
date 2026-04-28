from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import traceback
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)
PSA_SRC_ROOT = Path(__file__).resolve().parents[2]

if str(PSA_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(PSA_SRC_ROOT))


class TaskStatus(str, Enum):
    PENDING = 'pending'
    RUNNING = 'running'
    COMPLETED = 'completed'
    FAILED = 'failed'


@dataclass
class TaskMetadata:
    task_id: str
    status: str
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    total_simulations: int = 0
    completed_simulations: int = 0
    failed_simulations: int = 0
    error_message: Optional[str] = None
    pid: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TaskMetadata':
        return cls(**data)


class AsyncTaskManager:
    def __init__(self, tasks_dir: Optional[str] = None, auto_cleanup_on_start: bool = False):
        if tasks_dir is None:
            tasks_dir = os.getenv('PSA_TASKS_DIR', os.path.expanduser('~/.psa_tasks'))

        self.tasks_dir = Path(tasks_dir)
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        logger.info('AsyncTaskManager initialized, tasks_dir=%s', self.tasks_dir)

        if auto_cleanup_on_start:
            self._cleanup_on_startup()

    def _cleanup_on_startup(self) -> None:
        if not self.tasks_dir.exists():
            return

        cleaned = 0
        preserved = 0
        for task_dir in self.tasks_dir.iterdir():
            if not task_dir.is_dir():
                continue

            metadata = self._load_metadata(task_dir.name)
            if metadata is None:
                shutil.rmtree(task_dir, ignore_errors=True)
                cleaned += 1
                continue

            if metadata.status in {TaskStatus.PENDING.value, TaskStatus.COMPLETED.value, TaskStatus.FAILED.value}:
                shutil.rmtree(task_dir, ignore_errors=True)
                cleaned += 1
                continue

            if metadata.status == TaskStatus.RUNNING.value and metadata.pid and self._process_exists(metadata.pid):
                preserved += 1
                continue

            shutil.rmtree(task_dir, ignore_errors=True)
            cleaned += 1

        if cleaned or preserved:
            logger.info('Startup cleanup finished: cleaned=%s preserved=%s', cleaned, preserved)

    def _generate_task_id(self) -> str:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        return f'{timestamp}_{uuid.uuid4().hex[:8]}'

    def _get_task_dir(self, task_id: str) -> Path:
        return self.tasks_dir / task_id

    def _build_worker_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        pythonpath = env.get('PYTHONPATH')
        parts = [str(PSA_SRC_ROOT)]
        if pythonpath:
            parts.append(pythonpath)
        env['PYTHONPATH'] = os.pathsep.join(parts)
        env['PSA_TASKS_DIR'] = str(self.tasks_dir)
        return env

    def _save_metadata(self, task_id: str, metadata: TaskMetadata) -> None:
        task_dir = self._get_task_dir(task_id)
        task_dir.mkdir(parents=True, exist_ok=True)
        metadata_file = task_dir / 'metadata.json'
        metadata_file.write_text(json.dumps(metadata.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')

    def _load_metadata(self, task_id: str) -> Optional[TaskMetadata]:
        metadata_file = self._get_task_dir(task_id) / 'metadata.json'
        if not metadata_file.exists():
            return None
        try:
            return TaskMetadata.from_dict(json.loads(metadata_file.read_text(encoding='utf-8')))
        except Exception as exc:
            logger.warning('Failed to load metadata for %s: %s', task_id, exc)
            return None

    def _save_input(
        self,
        task_id: str,
        flow: Dict[str, Any],
        num_simulations: Optional[int],
        num_cpus: Optional[int],
    ) -> None:
        payload = {
            'flow': flow,
            'num_simulations': num_simulations,
            'num_cpus': num_cpus,
        }
        input_file = self._get_task_dir(task_id) / 'input.json'
        input_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    def _save_result(self, task_id: str, result: Any) -> None:
        result_file = self._get_task_dir(task_id) / 'result.json'
        result_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')

    def _load_result(self, task_id: str) -> Optional[Any]:
        result_file = self._get_task_dir(task_id) / 'result.json'
        if not result_file.exists():
            return None
        try:
            return json.loads(result_file.read_text(encoding='utf-8'))
        except Exception as exc:
            logger.warning('Failed to load result for %s: %s', task_id, exc)
            return None

    def _write_error_log(self, task_id: str, message: str, detail: str | None = None) -> None:
        error_log = self._get_task_dir(task_id) / 'error.log'
        text = f'Error: {message}\n\n'
        if detail:
            text += detail
        error_log.write_text(text, encoding='utf-8')

    @staticmethod
    def _process_exists(pid: int) -> bool:
        if pid <= 0:
            return False
        if os.name == 'nt':
            try:
                output = subprocess.check_output(
                    ['tasklist', '/FI', f'PID eq {pid}', '/FO', 'CSV', '/NH'],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    encoding='utf-8',
                    errors='ignore',
                ).strip()
            except Exception:
                return False
            if not output or output.startswith('INFO:'):
                return False
            return 'python' in output.lower()
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    @staticmethod
    def _terminate_process(pid: int) -> None:
        try:
            if os.name == 'nt':
                subprocess.run(
                    ['taskkill', '/PID', str(pid), '/T', '/F'],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                os.kill(pid, signal.SIGTERM)
        except Exception:
            pass

    @staticmethod
    def _count_result_items(result: Any) -> tuple[int, int]:
        if isinstance(result, list):
            success_count = sum(1 for item in result if not (isinstance(item, dict) and 'error' in item))
            failed_count = len(result) - success_count
            return success_count, failed_count
        if isinstance(result, dict) and 'error' in result:
            return 0, 1
        return 1, 0

    def submit_task(
        self,
        flow: Dict[str, Any],
        num_simulations: Optional[int] = None,
        num_cpus: Optional[int] = None,
    ) -> str:
        task_id = self._generate_task_id()
        task_dir = self._get_task_dir(task_id)
        task_dir.mkdir(parents=True, exist_ok=True)

        metadata = TaskMetadata(
            task_id=task_id,
            status=TaskStatus.PENDING.value,
            created_at=datetime.now().isoformat(),
            total_simulations=num_simulations or 0,
        )
        self._save_metadata(task_id, metadata)
        self._save_input(task_id, flow, num_simulations, num_cpus)

        python_executable = sys.executable
        worker_script = __file__
        creationflags = 0
        start_new_session = os.name != 'nt'
        if os.name == 'nt':
            creationflags = (
                getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
                | getattr(subprocess, 'DETACHED_PROCESS', 0)
            )

        try:
            process = subprocess.Popen(
                [python_executable, worker_script, task_id, str(self.tasks_dir)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                cwd=str(PSA_SRC_ROOT),
                env=self._build_worker_env(),
                creationflags=creationflags,
                start_new_session=start_new_session,
                close_fds=True,
            )
            metadata.pid = process.pid
            self._save_metadata(task_id, metadata)
            logger.info('Submitted task %s, worker pid=%s', task_id, process.pid)
            return task_id
        except Exception as exc:
            metadata.status = TaskStatus.FAILED.value
            metadata.completed_at = datetime.now().isoformat()
            metadata.error_message = f'failed to start worker: {exc}'
            self._save_metadata(task_id, metadata)
            self._write_error_log(task_id, str(exc), traceback.format_exc())
            raise

    def _execute_task_in_background(
        self,
        task_id: str,
        flow: Dict[str, Any],
        num_simulations: Optional[int],
        num_cpus: Optional[int],
    ) -> None:
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

        metadata = self._load_metadata(task_id)
        if metadata is None:
            raise FileNotFoundError(f'task metadata not found: {task_id}')

        metadata.status = TaskStatus.RUNNING.value
        metadata.started_at = datetime.now().isoformat()
        metadata.pid = os.getpid()
        self._save_metadata(task_id, metadata)

        try:
            from psa.tool_box.SimulationOrchestrator import parallel_run

            result = parallel_run(flow, num_simulations, num_cpus, batch_id=task_id)
            self._save_result(task_id, result)

            success_count, failed_count = self._count_result_items(result)
            metadata = self._load_metadata(task_id) or metadata
            metadata.status = TaskStatus.COMPLETED.value
            metadata.completed_at = datetime.now().isoformat()
            metadata.completed_simulations = success_count
            metadata.failed_simulations = failed_count
            if metadata.total_simulations == 0:
                metadata.total_simulations = success_count + failed_count
            self._save_metadata(task_id, metadata)
            logger.info('Task %s completed', task_id)
        except Exception as exc:
            metadata = self._load_metadata(task_id) or metadata
            metadata.status = TaskStatus.FAILED.value
            metadata.completed_at = datetime.now().isoformat()
            metadata.error_message = str(exc)
            self._save_metadata(task_id, metadata)
            self._write_error_log(task_id, str(exc), traceback.format_exc())
            logger.exception('Task %s failed', task_id)
            raise

    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        metadata = self._load_metadata(task_id)
        if metadata is None:
            return None

        if metadata.status == TaskStatus.RUNNING.value and metadata.pid and not self._process_exists(metadata.pid):
            result = self._load_result(task_id)
            if result is not None:
                success_count, failed_count = self._count_result_items(result)
                metadata.status = TaskStatus.COMPLETED.value
                metadata.completed_at = metadata.completed_at or datetime.now().isoformat()
                metadata.completed_simulations = success_count
                metadata.failed_simulations = failed_count
                if metadata.total_simulations == 0:
                    metadata.total_simulations = success_count + failed_count
            else:
                metadata.status = TaskStatus.FAILED.value
                metadata.completed_at = datetime.now().isoformat()
                metadata.error_message = metadata.error_message or 'worker process exited unexpectedly'
                error_log = self._get_task_dir(task_id) / 'error.log'
                if not error_log.exists():
                    self._write_error_log(task_id, metadata.error_message)
            self._save_metadata(task_id, metadata)

        description = {
            TaskStatus.PENDING.value: 'waiting to start',
            TaskStatus.RUNNING.value: f'running {metadata.total_simulations} simulations',
            TaskStatus.COMPLETED.value: f'completed {metadata.completed_simulations}, failed {metadata.failed_simulations}',
            TaskStatus.FAILED.value: f'failed: {metadata.error_message or "-"}',
        }.get(metadata.status, metadata.status)

        payload: Dict[str, Any] = {
            '任务ID': metadata.task_id,
            '创建时间': metadata.created_at,
            '开始时间': metadata.started_at,
            '完成时间': metadata.completed_at,
            '状态': metadata.status,
            '总仿真数': metadata.total_simulations,
            '已完成数': metadata.completed_simulations,
            '失败数': metadata.failed_simulations,
            '错误信息': metadata.error_message,
            '状态说明': description,
        }

        error_log = self._get_task_dir(task_id) / 'error.log'
        if metadata.status == TaskStatus.FAILED.value and error_log.exists():
            payload['错误详情'] = error_log.read_text(encoding='utf-8')

        return payload

    def get_task_result(self, task_id: str, max_results: int = 3) -> Optional[Dict[str, Any]]:
        metadata = self._load_metadata(task_id)
        if metadata is None:
            return None
        if metadata.status != TaskStatus.COMPLETED.value:
            return {
                'error': f'task not completed: {metadata.status}',
                'task_id': task_id,
            }

        full_result = self._load_result(task_id)
        if full_result is None:
            return {
                'error': 'result.json not found',
                'task_id': task_id,
            }

        payload: Dict[str, Any] = {
            'task_id': task_id,
            'result_file': str((self._get_task_dir(task_id) / 'result.json').absolute()),
        }
        if isinstance(full_result, list):
            payload['total_count'] = len(full_result)
            payload['returned_count'] = min(len(full_result), max_results)
            payload['truncated'] = len(full_result) > max_results
            payload['result'] = full_result[:max_results]
        else:
            payload['result'] = full_result
        return payload

    def list_tasks(self, status_filter: Optional[str] = None, limit: int = 100) -> list[Dict[str, Any]]:
        tasks: list[Dict[str, Any]] = []
        if not self.tasks_dir.exists():
            return tasks

        for task_dir in sorted(self.tasks_dir.iterdir(), reverse=True):
            if not task_dir.is_dir():
                continue
            payload = self.get_task_status(task_dir.name)
            if payload is None:
                continue
            if status_filter and payload.get('状态') != status_filter:
                continue
            tasks.append(payload)
            if len(tasks) >= limit:
                break
        return tasks

    def clear_all_tasks(self) -> Dict[str, Any]:
        cleared = 0
        failed: list[str] = []
        if not self.tasks_dir.exists():
            return {'cleared_count': 0, 'failed': failed}

        for task_dir in list(self.tasks_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            metadata = self._load_metadata(task_dir.name)
            if metadata and metadata.status == TaskStatus.RUNNING.value and metadata.pid:
                self._terminate_process(metadata.pid)
            try:
                shutil.rmtree(task_dir)
                cleared += 1
            except Exception:
                failed.append(task_dir.name)
        return {'cleared_count': cleared, 'failed': failed, 'tasks_dir': str(self.tasks_dir)}


def run_task_worker(task_id: str, tasks_dir: str) -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    manager = AsyncTaskManager(tasks_dir, auto_cleanup_on_start=False)
    input_file = manager._get_task_dir(task_id) / 'input.json'
    if not input_file.exists():
        raise FileNotFoundError(f'task input not found: {input_file}')

    payload = json.loads(input_file.read_text(encoding='utf-8'))
    manager._execute_task_in_background(
        task_id,
        payload['flow'],
        payload.get('num_simulations'),
        payload.get('num_cpus'),
    )


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(f'Usage: {sys.argv[0]} <task_id> <tasks_dir>')
        raise SystemExit(1)

    run_task_worker(sys.argv[1], sys.argv[2])



