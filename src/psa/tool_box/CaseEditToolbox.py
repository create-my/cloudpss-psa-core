from datetime import datetime
from typing import Tuple, Annotated,Dict
from pydantic import Field
import cloudpss
import os
import time
import json
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pandas as pd
import igraph as ig
from itertools import combinations
import plotly.figure_factory as ff
from psa.utils.SaveToMinIO import upload_csv_to_minio
from psa.utils.SaveToLocal import upload_csv_to_local
import copy
from cloudpss.model.implements.component import Component
from cloudpss.model.revision import ModelRevision
import plotly.io as pio
from cloudpss.job.job import Job as cjob
import logging

logger = logging.getLogger(__name__)

pio.renderers.default = "browser"

# 常量定义
# 运行状态常量
class SimulationStatus:
    """仿真状态常量"""
    RUNNING = 0          # 仿真运行中
    COMPLETED = 1        # 仿真完成
    FAILED = -1          # 仿真失败/错误
    NOT_STARTED = -2     # 未开始

# 重试和超时常量
MAX_RETRY_COUNT = int(os.getenv('CET_MAX_RETRY_COUNT', '5'))                 # 最大重试次数
RETRY_SLEEP_SECONDS = int(os.getenv('CET_RETRY_SLEEP_SECONDS', '60'))            # 重试间隔(秒)
STATUS_CHECK_INTERVAL = int(os.getenv('CET_STATUS_CHECK_INTERVAL', '10'))          # 状态检查间隔(秒)
JOB_FETCH_WAIT_SECONDS = int(os.getenv('CET_JOB_FETCH_WAIT_SECONDS', '2'))          # 任务获取等待间隔(秒)
WEBSOCKET_ERROR_SLEEP_SECONDS = int(os.getenv('CET_WEBSOCKET_ERROR_SLEEP_SECONDS', '15'))  # WebSocket错误后等待时间(秒)

# 坐标和布局常量
DEFAULT_POSITION_VALUE = int(os.getenv('CET_DEFAULT_POSITION_VALUE', '20'))         # 默认位置值

# 网络图形常量
DEFAULT_NETWORK_WIDTH = int(os.getenv('CET_DEFAULT_NETWORK_WIDTH', '800'))         # 网络图默认宽度
DEFAULT_NETWORK_HEIGHT = int(os.getenv('CET_DEFAULT_NETWORK_HEIGHT', '800'))        # 网络图默认高度
DEFAULT_NODE_SIZE = int(os.getenv('CET_DEFAULT_NODE_SIZE', '2'))               # 默认节点大小


def _env_flag(name: str, default: str = '0') -> bool:
    value = os.getenv(name, default)
    return value.strip().lower() in {'1', 'true', 'yes', 'on'}


ENABLE_WAVEFORM_PROGRESS = _env_flag('CET_ENABLE_WAVEFORM_PROGRESS', '0')


def decode_dict(data_dict, code_mapping):
    """
    解码字典，将编码值转换为实际值。

    Parameters
    ----------
    data_dict : dict
        要解码的数据字典
    code_mapping : dict
        编码映射字典

    Returns
    -------
    dict
        解码后的字典
    """
    # 参数验证
    if not isinstance(data_dict, dict):
        raise TypeError("data_dict 参数必须是字典类型")
    if not isinstance(code_mapping, dict):
        raise TypeError("code_mapping 参数必须是字典类型")

    decoded = {}
    for key, value in data_dict.items():
        if isinstance(value, list):
            # 跳过 list 类型的 value
            continue
        mapping = code_mapping.get(key, {})
        decoded[key] = mapping.get(value, value)
    return decoded

def is_number(s: str) -> bool:
    """
    Descriptions
    ----------
        判断一个字符串是否可以转换为数字。

    Parameters
    ----------
        s (str): 待判断的字符串。

    Returns
    -------
        bool: 如果可以转换为数字则返回 `True`，否则返回 `False`。
    """
    try:
        float(s)
        return True
    except ValueError:
        pass

    try:
        import unicodedata
        unicodedata.numeric(s)
        return True
    except (TypeError, ValueError):
        pass

    return False


def _build_name_variants(name: str) -> set[str]:
    """Generate reversible aliases for mojibake-prone job/config names."""
    if not isinstance(name, str):
        return set()

    variants: set[str] = set()
    pending = [name.strip()]
    transforms = (
        ("utf-8", "latin1"),
        ("latin1", "utf-8"),
        ("utf-8", "gbk"),
        ("gbk", "utf-8"),
        ("utf-8", "gb18030"),
        ("gb18030", "utf-8"),
    )

    while pending:
        current = pending.pop()
        if not current or current in variants:
            continue
        variants.add(current)
        for src, dst in transforms:
            try:
                candidate = current.encode(src).decode(dst)
            except Exception:
                continue
            if candidate and candidate not in variants:
                pending.append(candidate)

    return variants

class CaseEditToolbox:
    def __init__(self):
        """
            模块初始化。包括cloudpss库初始化、几个字典的定义。
        """
        logger.info("初始化 CaseEditToolbox 实例")

        self.config = {}
        self.config['token']='123'
        self.config['apiURL']='cloudpss.net'
        self.config['model']='test'
        self.config['username']='admin'

        self.config['comLibName'] = 'saSource.json'
        self.config['plotTool'] = 'plotly' #matplotlib, plotly
        self.config['iGraph'] = False # Generate iGraph network
        self.config['deleteEdges'] = False # Delete edges (shape=diagram-edges components) in network, and set pin-name connection
        self.project = 0

        self.compLib = {}
        self.compCount = {}
        self.pos = {}

        self.save_to_minio = 0
        self.save_to_local = 1
        self.minio_client = None

        self.topo = None
        self.g = None
        self.current_canvas = None

        self.compLabelDict = {}
        self.channelPinDict = {}
        self.runner = None
        self.initJobConfig()

        logger.info("CaseEditToolbox 初始化完成")

    def _find_named_project_entry(self, entries: list, target_name: str, entry_type: str) -> dict:
        """Resolve a project job/config by matching both readable and mojibake aliases."""
        if not isinstance(target_name, str) or not target_name:
            raise ValueError(f"{entry_type} 名称必须是非空字符串")

        target_variants = _build_name_variants(target_name)
        for entry in entries:
            entry_name = entry.get("name")
            if not isinstance(entry_name, str):
                continue
            if target_variants & _build_name_variants(entry_name):
                logger.info(f"[resolve_{entry_type}] 使用别名匹配成功 - requested={target_name}, actual={entry_name}")
                return entry

        available = [entry.get("name") for entry in entries if isinstance(entry.get("name"), str)]
        raise ValueError(f"未找到名称为 '{target_name}' 的{entry_type}。可用名称: {available}")

    def _get_project_job_or_raise(self, job_name: str) -> dict:
        jobs = self.project.getModelJob(job_name)
        if jobs:
            return jobs[0]
        return self._find_named_project_entry(self.project.jobs, job_name, "计算方案")

    def _get_project_config_or_raise(self, config_name: str) -> dict:
        configs = self.project.getModelConfig(config_name)
        if configs:
            return configs[0]
        return self._find_named_project_entry(self.project.configs, config_name, "参数方案")
        
    def initJobConfig(self):
        """
            EMTP计算的参数：
                'task_queue'：清华32：taskManager_RT， 成都32：taskManager_turbol
                'solver_option': 正常：'0'， CPU_turbol：‘7’
                'n_cpu': '1'，‘2’，‘4’，‘8’，‘16’，'32'
                output_channels:[['ss1', '200', '1000', '1', 'canvas_167_8,canvas_167_9']]
            
        """
        self.emtpJob_Init = {'args': {'begin_time': 0,
                'debug': 0,
                'end_time': 10,
                'initial_type': 0,
                'load_snapshot': 0,
                'load_snapshot_name': '',
                'max_initial_time': 1,
                'mergeBusNode': 0,
                'n_cpu': 16,
                'output_channels': [],
                'ramping_time': 0,
                'save_snapshot': 0,
                'save_snapshot_name': 'snapshot',
                'save_snapshot_time': 1,
                'solver': 0,
                'solver_option': 7,
                'step_time': 0.0001,
                'task_cmd': '',
                'task_queue': 'taskManager'},
            'name': 'CA电磁暂态仿真方案',
            'rid': 'job-definition/cloudpss/emtp'}

        self.pfJob_Init = {'args': {'@debug': '',
                '@priority': 0,
                '@queue': 1,
                '@tres': 'cpu=1',#逻辑核心数
                'CheckInput': 1,
                'MaxIteration': 30,
                'ShowRunLog': 2,
                'SkipPF': 0,
                'UseBusAngleAsInit': 1,
                'UseBusVoltageAsInit': 1,
                'UseReactivePowerLimit': 1,
                'UseVoltageLimit': 1},
            'name': 'CA潮流计算方案',
            'rid': 'function/CloudPSS/power-flow'}

        self.emtpsJob_Init = {'args': {'@debug': '',
                '@priority': 0,
                '@queue': 1,
                '@tres': 'cpu=1',#逻辑核心数
                'begin_time': 0,
                'comm': [],
                'comm_freq': 1,
                'comm_protocol': 0,
                'comm_type': 0,
                'ctrlparallel_option': 0,
                'debug': 0,
                'dev_id': 1,
                'dev_num': 1,
                'end_time': 15,
                'event_option': 0,
                'init_cfg': 0,
                'initial_type': 0,
                'kernel_option': 1,
                'load_snapshot': '0',
                'load_snapshot_name': '',
                'max_initial_time': 1,
                'mergeBusNode': 0,
                'multi_dev_partition': [],
                'n_cpu': 1, #实际使用的核心数
                'n_ele_cpu': 1,
                'only_partition': 0,
                'output_channels': [],
                'partition_info': [{'0': 0, '1': '', '2': '', 'ɵid': 25021700}],
                'partition_msg_output': 1,
                'partition_option': 0,
                'ramping_time': 0,
                'realtime_timeout': 10,
                'save_snapshot': 0,
                'save_snapshot_name': 'snapshot',
                'save_snapshot_time': 1,
                'sim_option': 0,
                'snapshot_cfg': 0,
                'solver': 0,
                'solver_option': 0, # 0:常规，1:分网，2:CPU-turbo
                'step_time': 0.00001,
                'task_cmd': '',},
                'name': 'CA电磁暂态仿真方案_新',
                'rid': 'function/CloudPSS/emtps'}

        self.proj_Config_Init = {'args': {}, 'name': 'CA参数方案', 'pins': {}}
        
    def createOrUpdateJob(
        self,
        flag: Annotated[str, Field(description="表示创建一个计算方案还是修改已有的计算方案。'create'表示创建，'update'表示修改")] = "update",
        stype: Annotated[str, Field(description="计算方案的类型，'emtps'表示电磁暂态仿真，'power-flow'表示潮流计算")] = 'emtps',
        name: Annotated[str, Field(description="计算方案的名称")] = None,
        args: Annotated[Dict, Field(description="计算方案的配置。可以不填全，填需要更新的参数即可。如果stype为emtps，则字典可选的key为：begin_time、end_time、step_time、solver_option、n_cpu、@queue、@tres等，分别表示开始时间、结束时间、积分步长、计算选项、核心数、任务队列、计算资源。如果 stype = 'emtps'，可配置的参数包括：- sim_option (str): 仿真类型:{0:\"离线仿真\",1:\"实时仿真\",2:\"组网仿真\"}- begin_time (float): 开始时间（单位：秒）- end_time (float): 结束时间（单位：秒）- step_time (float): 积分步长（单位：秒）- output_channels (list): 输出通道- solver (str): 求解器:{0:\"常规\",1:\"开关/离散事件处理增强\"}- init_cfg (bool): 是否启用启动参数配置:{0:\"关\",1:\"开\"},- snapshot_cfg (bool): 是否启用断面参数配置:{0:\"关\",1:\"开\"},- solver_option (dict): 计算选项：{0:\"常规\",1:\"分网并行\",2:\"CPU Turbo\",3:\"CPU Super Turbo\"},- n_cpu (int): 分配的总核心数- n_ele_cpu (int): 电气部分使用的核心数- ctrlparallel_option (bool): 控制系统与电气系统并行{0:\"关\",1:\"开\"},- partition_option (dict): 配置负载均衡策略{0:\"关\",1:\"开\"},- @queue (str): 任务队列:{1:\"默认队列\",2:\"超算中心\",3:\"Function队列\"}- @tres (str): 计算资源 - @priority (int): 优先级如果 stype = 'power-flow'，可配置的参数包括：- UseBusVoltageAsInit (bool): 使用母线电压幅值:{0:\"关\",1:\"开\"},- UseBusAngleAsInit (bool): 使用母线电压相角:{0:\"关\",1:\"开\"},- UseVoltageLimit (bool): 考虑电压约束:{0:\"关\",1:\"开\"},- UseReactivePowerLimit (bool): 考虑无功约束:{0:\"关\",1:\"开\"},- Method (str): 求解方式:{:\"power_flow\":\"潮流计算\",\"power_imbalance\":\"功率不平衡求解\",\"common_format\":\"生成潮流文件\"}- MaxIteration (int): 最大迭代次数- Tolerance (float): 收敛容差- @queue (str): 任务队列:{1:\"默认队列\",3:\"Function队列\"}- @tres (str): 计算资源- @priority (int): 优先级")] = None,
    ):
        """
        创建或修改一个计算方案。

        Examples
        --------
        >>> 创建一个名为'SA_电磁暂态仿真'的电磁暂态仿真计算方案，步长为0.00005秒，开始时间为0秒，结束时间为30秒，
        >>> createJob('emtp', name = 'SA_电磁暂态仿真', args = {'begin_time': 0,'end_time': 30,'step_time': 0.00005})
        """
        logger.info(f"[createOrUpdateJob] 开始执行 - flag={flag}, stype={stype}, name={name}")
        logger.debug(f"[createOrUpdateJob] 参数详情 - args={args}")

        if flag == "create":
            try:
                jobtemp = {}
                if(stype=='emtp'):
                    jobtemp = copy.deepcopy(self.emtpJob_Init)
                    logger.debug(f"[createOrUpdateJob] 使用 emtp 模板")
                elif(stype=='power-flow'):
                    jobtemp = copy.deepcopy(self.pfJob_Init)
                    logger.debug(f"[createOrUpdateJob] 使用 power-flow 模板")
                elif(stype=='emtps'):
                    jobtemp = copy.deepcopy(self.emtpsJob_Init)
                    logger.debug(f"[createOrUpdateJob] 使用 emtps 模板")

                if(name!=None):
                    jobtemp['name'] = name
                if(args!=None):
                    jobtemp['args'].update(args)
                    logger.debug(f"[createOrUpdateJob] 更新参数: {args}")

                self.project.addJob(jobtemp)
                logger.info(f"[createOrUpdateJob] 计算方案 '{name}' 创建成功")
                return "计算方案已创建"

            except Exception as e:
                logger.error(f"[createOrUpdateJob] 创建计算方案失败 - name={name}, error={str(e)}", exc_info=True)
                return f"[错误]：{e}"

        elif flag == "update":
            try:
                logger.info(f"[createOrUpdateJob] 开始更新计算方案 '{name}'")
                job = self._get_project_job_or_raise(name)
                job['args'].update(args)
                logger.info(f"[createOrUpdateJob] 计算方案 '{name}' 更新成功")
                logger.debug(f"[createOrUpdateJob] 更新后的参数: {job['args']}")
                return "计算方案已修改"

            except Exception as e:
                logger.error(f"[createOrUpdateJob] 更新计算方案失败 - name={name}, error={str(e)}", exc_info=True)
                return f"[错误]：{e}"
        
    def createOrUpdateConfig(
        self,
        flag: Annotated[str, Field(description="表示创建一个计算方案还是修改已有的计算方案。'create'表示创建(默认)，'update'表示修改")] = "update",
        name: Annotated[str, Field(description="参数方案名称")] = None,
        args: Annotated[dict, Field(description="参数方案的配置。可以不填全，填需要更新的参数即可")] = None,
        pins: Annotated[dict, Field(description="引脚配置")] = None,
    ):
        """
        创建或修改一个参数方案。
        """
        logger.info(f"[createOrUpdateConfig] 开始执行 - flag={flag}, name={name}")
        logger.debug(f"[createOrUpdateConfig] 参数详情 - args={args}, pins={pins}")

        if flag == "create":
            try:
                configtemp = copy.deepcopy(self.proj_Config_Init)
                if(name!=None):
                    configtemp['name'] = name
                if(args!=None):
                    configtemp['args'].update(args)
                if(pins!=None):
                    configtemp['pins'].update(pins)
                self.project.addConfig(configtemp)
                logger.info(f"[createOrUpdateConfig] 参数方案 '{name}' 创建成功")
                logger.debug(f"[createOrUpdateConfig] Config args: {configtemp['args']}")
                return "参数方案已创建"
            except Exception as e:
                logger.error(f"[createOrUpdateConfig] 创建参数方案失败 - name={name}, error={str(e)}", exc_info=True)
                return f"[错误]：{e}"

        elif flag == "update":
            try:
                logger.info(f"[createOrUpdateConfig] 开始更新参数方案 '{name}'")
                config = self._get_project_config_or_raise(name)
                if args:
                    config['args'].update(args)
                if pins:
                    config['pins'].update(pins)
                logger.info(f"[createOrUpdateConfig] 参数方案 '{name}' 更新成功")
                return "参数方案已修改"
            except Exception as e:
                logger.error(f"[createOrUpdateConfig] 更新参数方案失败 - name={name}, error={str(e)}", exc_info=True)
                return f"[错误]：{e}"  

    def addOutputs(
        self,
        jobName: Annotated[str, Field(description="计算方案的名称")],
        channels: Annotated[dict, Field(description="需要配置的输出通道，格式为：[输出图像名称, 输出频率, 输出图像类型, 图像宽度, 输出通道key]。")],
    ):
        """
        在EMTPS的计算方案中增加输出通道。

        Returns
        -------
            int: 输出通道的数量。
        """
        # 参数验证
        if not isinstance(jobName, str) or not jobName:
            raise ValueError("jobName 参数必须是非空字符串")
        if not isinstance(channels, dict):
            raise TypeError(f"channels 参数必须是字典类型")
        if len(channels) != 5:
            raise ValueError("channels 字典必须包含5个元素：[输出图像名称, 输出频率, 输出图像类型, 图像宽度, 输出通道key]")

        job = self._get_project_job_or_raise(jobName)

        if job['rid'] == self.emtpJob_Init['rid']:
            job['args']['output_channels'].append(channels)
        elif job['rid'] == self.emtpsJob_Init['rid']:
            job['args']['output_channels'].append(channels)
        else:
            raise ValueError(f"计算方案 '{jobName}' 不是EMTP或EMTPS类型")

        return len(job['args']['output_channels']) - 1

    def runProject(
        self,
        jobName: Annotated[str, Field(description="计算方案名称")],
        configName: Annotated[str, Field(description="参数方案名称")],
        showLogs: Annotated[bool, Field(description="是否显示日志")] = False,
        apiUrl: Annotated[str, Field(description="API的URL")] = None,
        websocketErrorTime: Annotated[float, Field(description="WebSocket错误时间")] = None,
    ):
        """
        运行仿真。会一直运行，直到仿真结束。

        Returns
        -------
            str: 运行结果id。
        """
        # 参数验证
        if not isinstance(jobName, str) or not jobName:
            raise ValueError("jobName 参数必须是非空字符串")
        if not isinstance(configName, str) or not configName:
            raise ValueError("configName 参数必须是非空字符串")
        if not isinstance(showLogs, bool):
            raise TypeError("showLogs 参数必须是布尔类型")
        if apiUrl is not None and not isinstance(apiUrl, str):
            raise TypeError("apiUrl 参数必须是字符串或 None")
        if websocketErrorTime is not None and not isinstance(websocketErrorTime, (int, float)):
            raise TypeError("websocketErrorTime 参数必须是数字或 None")

        logger.info(f"[runProject] 开始运行仿真 - jobName={jobName}, configName={configName}")
        logger.debug(
            f"[runProject] 参数 - showLogs={showLogs}, apiUrl={apiUrl}, "
            f"websocketErrorTime={websocketErrorTime}, "
            f"trackWaveformProgress={ENABLE_WAVEFORM_PROGRESS}"
        )

        job = self._get_project_job_or_raise(jobName)
        config = self._get_project_config_or_raise(configName)
        self._last_run_job = job

        logger.info(f"[runProject] 获取到计算方案: {job['name']}, rid={job['rid']}")
        logger.debug(f"[runProject] Job详情: {job}")
        logger.debug(f"[runProject] Config详情: {config}")

        # 启动 runner
        for i in range(MAX_RETRY_COUNT):
            try:
                logger.info(f"[runProject] 第 {i+1} 次尝试启动 runner")
                if apiUrl is not None:
                    self.runner = self.project.run(job=job, config=config, apiUrl=apiUrl)
                    logger.debug(f"[runProject] 使用自定义 apiUrl: {apiUrl}")
                else:
                    self.runner = self.project.run(job=job, config=config)
                logger.info(f"[runProject] Runner 启动成功, runner_id={self.runner.id}")
                break

            except Exception as e:
                logger.warning(f"[runProject] 第 {i+1} 次启动 runner 失败: {str(e)}, {RETRY_SLEEP_SECONDS}秒后重试")
                if i == MAX_RETRY_COUNT - 1:
                    logger.error(f"[runProject] Runner 启动失败，已重试{MAX_RETRY_COUNT}次", exc_info=True)
                time.sleep(RETRY_SLEEP_SECONDS)

        is_emt_job = job['rid'] in [self.emtpJob_Init['rid'], self.emtpsJob_Init['rid']]
        track_waveform_progress = ENABLE_WAVEFORM_PROGRESS and is_emt_job
        stime = None
        endstime = None

        if job['rid'] == self.emtpsJob_Init['rid']:
            endstime = float(job['args']['end_time'])
            logger.info(f"[runProject] 仿真预计结束时间: {endstime}s")

        time_start = time.time()
        logger.info(f'[runProject] 仿真开始运行, Runner Status: {self.runner.status()}')

        while self.runner.status() < SimulationStatus.COMPLETED:
            elapsed_time = time.time() - time_start
            status = self.runner.status()

            if showLogs:
                for log in self.runner.result.getLogs():
                    if 'data' in log.keys() and 'content' in log['data'].keys():
                        logger.info(f"[runProject:SimLog] {log['data']['content']}")

            if track_waveform_progress:
                try:
                    channel_names = self.runner.result.getPlotChannelNames(0)
                    if channel_names:
                        ckeytemp = channel_names[0]
                        x_values = self.runner.result.getPlotChannelData(0, ckeytemp).get('x', [])
                        if x_values:
                            stime = x_values[-1]
                            progress_pct = (stime / endstime * 100) if endstime and endstime > 0 else 0
                            logger.info(
                                f'[runProject] 进度: {round(stime, 2)}s / {endstime}s '
                                f'({progress_pct:.1f}%), 已耗时: {elapsed_time:.1f}s, Status: {status}'
                            )
                        else:
                            logger.info(f'[runProject] 耗时: {elapsed_time:.1f}s, Runner Status: {status}')
                    else:
                        logger.info(f'[runProject] 耗时: {elapsed_time:.1f}s, Runner Status: {status}')
                except Exception as exc:
                    logger.debug(f"[runProject] 读取波形进度失败，回退到状态轮询: {exc}")
                    logger.info(f'[runProject] 耗时: {elapsed_time:.1f}s, Runner Status: {status}')
            else:
                logger.info(f'[runProject] 耗时: {elapsed_time:.1f}s, Runner Status: {status}')

            time.sleep(STATUS_CHECK_INTERVAL)

            status = self.runner.status()
            if status == SimulationStatus.FAILED:
                logger.error('[runProject] 仿真出错，Runner Status = -1，可能是 WebSocket 问题')

                if (
                    websocketErrorTime is not None
                    and job['rid'] == self.emtpJob_Init['rid']
                    and track_waveform_progress
                    and stime is not None
                    and endstime is not None
                ):
                    if stime < endstime - websocketErrorTime:
                        logger.warning(f'[runProject] 仿真未完成，准备重新运行。当前时间: {round(stime,2)}s, 目标时间: {endstime}s')
                        time.sleep(WEBSOCKET_ERROR_SLEEP_SECONDS)
                        self.runProject(jobName, configName, showLogs, apiUrl, websocketErrorTime)
                        return self.runner.status()
                elif websocketErrorTime is not None and job['rid'] == self.emtpJob_Init['rid'] and track_waveform_progress:
                    logger.warning('[runProject] 无法获取仿真进度，准备重新运行')
                    time.sleep(WEBSOCKET_ERROR_SLEEP_SECONDS)
                    self.runProject(jobName, configName, showLogs, apiUrl, websocketErrorTime)

                logger.error('[runProject] 仿真失败，返回 -1')
                return SimulationStatus.FAILED

        logger.info(f"[runProject] 仿真成功完成, runner_id={self.runner.id}, 总耗时: {time.time()-time_start:.1f}s")
        return self.runner.id
    
    def getRunnerLogs(self):
        """
        Descriptions
        ----------
            读取runner.result.getLogs()。

        Returns
        -------
            list: 运行日志。
        """
        logger.info("[getRunnerLogs] 获取运行日志")
        try:
            if self.runner is None:
                logger.warning("[getRunnerLogs] Runner 未初始化")
                return []
            logs = self.runner.result.getLogs()
            logger.info(f"[getRunnerLogs] 成功获取 {len(logs)} 条日志")
            return logs
        except Exception as e:
            logger.error(f"[getRunnerLogs] 获取日志失败: {str(e)}", exc_info=True)
            return []

    def saveResult(
        self
    ):
        """
        保存仿真结果id。
        """
        logger.info("[saveResult] 开始保存仿真结果")

        try:
            projectKey = self.project.rid.split('/')[-1]
            # 获取当前时间
            now = datetime.now()
            year = now.year
            month = now.month
            day = now.day

            file_path = f'{projectKey}/ResultID/{year}/{month}/{day}/runner_ids.csv'
            logger.debug(f"[saveResult] 保存路径: {file_path}")

            # 表头 + 当前记录
            headers = ['Runner ID', 'Timestamp', 'Model RID', 'Model Name']
            row = [
                self.runner.id,  # 仿真结果ID
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                self.project.rid,  # 模型的rid
                self.project.name  # 模型名称
            ]

            logger.debug(f"[saveResult] Runner ID: {self.runner.id}")

            bucket_name = os.getenv('MINIO_BUCKET_NAME')

            # 检查 MinIO 上是否已有该文件（决定是否加表头）
            try:
                self.minio_client.stat_object(bucket_name, file_path)
                file_exists = True
                logger.debug(f"[saveResult] 文件已存在，将追加数据")
            except:
                file_exists = False
                logger.debug(f"[saveResult] 文件不存在，将创建新文件")

            # 构造要写入的数据
            if not file_exists:
                data = [headers, row]   # 新建时包含表头
            else:
                data = [row]            # 已存在则只追加数据

            return_path = None
            if self.save_to_local:
                local_path = upload_csv_to_local(data, file_path)
                logger.info(f"[saveResult] 仿真结果保存成功 - 本地路径: {local_path}")
            if self.save_to_minio:
                return_path = upload_csv_to_minio(data, self.minio_client, bucket_name, file_path)
                logger.info(f"[saveResult] 仿真结果保存成功 - 路径: {return_path}")
            if not return_path :
                return_path = local_path
            return {"文件已保存在": return_path}
        except Exception as e:
            logger.error(f"[saveResult] 保存仿真结果失败: {str(e)}", exc_info=True)
            return {"错误": str(e)}
        
    def plotResult(
        self,
        result: Annotated[object, Field(description="仿真结果")] = None,
        k: Annotated[int, Field(description="第k个坐标系")] = None,
    ):
        """
        画图，仅限于EMTPS(电磁暂态仿真)。作出第k个坐标系的图。

        Examples
        --------
            ca.plotResult(0)
            ca.plotResult(ca.runner.result,0)
            ca.plotResult(Result.load(file),0)
        """
        logger.info(f"[plotResult] 开始绘图 - k={k}")

        try:
            if(result==None):
                result = self.runner.result
                logger.debug("[plotResult] 使用 runner.result")
            elif (isinstance(result,str)):
                logger.info(f"[plotResult] 从结果 ID 加载: {result}")
                results_flow = cloudpss.Job.fetch(result)
                while not results_flow.status():
                    time.sleep(2)
                result = results_flow.result

            if k == None:
                k = 0
            logger.debug(f"[plotResult] 使用坐标系索引: {k}")

            if(self.config['plotTool']=='plotly'):
                logger.debug("[plotResult] 使用 Plotly 绘图")
                fig = go.Figure()
                ckeytemp = result.getPlotChannelNames(k)
                logger.info(f"[plotResult] 绘制 {len(ckeytemp)} 条曲线")

                for pk in ckeytemp:
                    x = result.getPlotChannelData(k,pk)['x']
                    y = result.getPlotChannelData(k,pk)['y']
                    fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name=pk))

                fig.update_layout(
                    title=result.getPlot(k)['data']['title'],
                    xaxis_title="x Axis Title",
                    yaxis_title="y Axis Title",
                )
                logger.info("[plotResult] Plotly 图表创建成功")
                return fig
            else:
                logger.debug("[plotResult] 使用 Matplotlib 绘图")
                fig = plt.figure(figsize=(6, 3))
                plt.title(result.getPlot(k)['data']['title'], fontproperties="Euclid")
                ckeytemp = result.getPlotChannelNames(k)
                handles = []

                for pk in ckeytemp:
                    x = result.getPlotChannelData(k, pk)['x']
                    y = result.getPlotChannelData(k, pk)['y']
                    hd, = plt.plot(x, y, label=pk)
                    handles.append(hd)

                plt.xlabel('Time / s', fontproperties="Euclid")
                plt.ylabel('Value', fontproperties="Euclid")
                plt.legend(handles=handles)
                plt.show()
                logger.info("[plotResult] Matplotlib 图表创建成功")
        except Exception as e:
            logger.error(f"[plotResult] 绘图失败: {str(e)}", exc_info=True)
            raise
       
    def displayPFResult(
        self,
        k: Annotated[int, Field(description="表格索引")] = None,
    ):
        """
        输出表格，仅限于Power Flow(潮流计算)。

        Notes
        -----
            runner.result.getBuses解析：
            x=runner.result.getBuses()
            x[0]['data']['title']
            x[0]['data']['columns'][0~n]['name']
            x[0]['data']['columns'][0~n]['data']
        """
        # 参数验证
        if k is not None and not isinstance(k, int):
            raise TypeError("k 参数必须是整数或 None")
        if k is not None and k < 0:
            raise ValueError("k 参数必须是非负整数")

        logger.info(f"[displayPFResult] 显示潮流计算结果 - k={k}")

        try:
            if k is None or k == 0:
                logger.debug("[displayPFResult] 显示母线数据表")
                self.show_table_plotly(self.runner.result.getBuses(), title="Bus Data")

            if k is None or k == 1:
                logger.debug("[displayPFResult] 显示支路数据表")
                self.show_table_plotly(self.runner.result.getBranches(), title="Branch Data")

            logger.info("[displayPFResult] 潮流结果显示完成")
        except Exception as e:
            logger.error(f"[displayPFResult] 显示潮流结果失败: {str(e)}", exc_info=True)
            raise  

    def show_table_plotly(
        self,
        data_dict: Annotated[dict, Field(description="自定义格式数据")],
        title: Annotated[str, Field(description="表格标题")] = None,
    ):
        """将自定义格式数据转为 DataFrame 并用 Plotly 显示"""
        df = pd.DataFrame()
        for col in data_dict[0]['data']['columns']:
            df[col['name']] = col['data']
        fig = ff.create_table(df)
        if title:
            fig.update_layout(title_text=title, title_x=0.5)
        fig.show()

    def initCanvasPos(
        self,
        canvas: Annotated[str, Field(description="指定图纸的key")],
    ):
        """
        初始化某图层的坐标。
        """
        if not isinstance(canvas, str) or not canvas:
            raise ValueError("canvas 参数必须是非空字符串")

        self.pos[canvas] = {}
        self.pos[canvas]['dx'] = DEFAULT_POSITION_VALUE
        self.pos[canvas]['dy'] = DEFAULT_POSITION_VALUE
        self.pos[canvas]['x0'] = DEFAULT_POSITION_VALUE
        self.pos[canvas]['y0'] = DEFAULT_POSITION_VALUE
        self.pos[canvas]['x'] = self.pos[canvas]['x0']
        self.pos[canvas]['y'] = self.pos[canvas]['y0']

        self.pos[canvas]['maxdy'] = 0
         
    def getRevision(
        self,
        file: Annotated[str, Field(description="可选，如果需要保存到本地，则指定文件路径")] = None,
    ):
        """
        获取当前项目版本信息的json格式。

        Returns
        -------
            dict: 当前的project.revision.toJSON()。
        """
        # 参数验证
        if file is not None and not isinstance(file, str):
            raise TypeError("file 参数必须是字符串或 None")

        r1 = copy.deepcopy(self.project.revision.toJSON())

        # if file!=None:
        #     with open(file, "w", encoding='utf-8') as f:
        #         f.write(json.dumps(r1, indent=4))


        if file is not None:
            os.makedirs(file, exist_ok=True)
            file_path = os.path.join(file, 'revision.json')
            with open(file_path, "w", encoding='utf-8') as f:
                f.write(json.dumps(r1, indent=4))
        return r1
    
    def loadRevision(
        self,
        revision: Annotated[dict, Field(description="某 revision 的 JSON 格式。")] = None,
        file: Annotated[str, Field(description="读取 revision 文件路径。")] = None
    ) -> None:
        """
        加载指定版本信息，提供直接上传某 revision 的 JSON 格式或读取版本文件两种方式。两个参数选其一即可。

        """
        # 参数验证
        if revision is None and file is None:
            raise ValueError("revision 和 file 参数至少需要提供一个")
        if revision is not None and file is not None:
            raise ValueError("revision 和 file 参数只能提供一个")

        if revision is not None:
            if not isinstance(revision, dict):
                raise TypeError("revision 参数必须是字典类型")
            self.project.revision = ModelRevision(revision)
        else:
            if not isinstance(file, str):
                raise TypeError("file 参数必须是字符串类型")
            if not os.path.exists(file):
                raise FileNotFoundError(f"文件不存在: {file}")
            with open(file, "r", encoding='utf-8') as f:
                revision_data = json.load(f)  # Bug修复: 使用文件句柄f而不是file字符串
                self.project.revision = ModelRevision(revision_data)  # Bug修复: 使用revision_data而不是revision

    def setConfig(
        self,
        token: Annotated[str, Field(description="从 cloudpss 平台中申请的 token。")] = None,
        apiURL: Annotated[str, Field(description="API 域名地址。")] = None,
        username: Annotated[str, Field(description="用户名。")] = None,
        model: Annotated[str, Field(description="算例名称（不带/model/username）。")] = None,
        comLibName: Annotated[str, Field(description="组件库文件名，默认 'saSource.json'。")] = None,
        iGraph: Annotated[bool, Field(description="是否生成 iGraph 网络。")] = None
    ) -> None:
        """
        配置模块，用于初始化。
        """
        # 参数验证
        if token is not None and (not isinstance(token, str) or not token):
            raise ValueError("token 参数必须是非空字符串或 None")
        if apiURL is not None and (not isinstance(apiURL, str) or not apiURL):
            raise ValueError("apiURL 参数必须是非空字符串或 None")
        if username is not None and (not isinstance(username, str) or not username):
            raise ValueError("username 参数必须是非空字符串或 None")
        if model is not None and (not isinstance(model, str) or not model):
            raise ValueError("model 参数必须是非空字符串或 None")
        if comLibName is not None and (not isinstance(comLibName, str) or not comLibName):
            raise ValueError("comLibName 参数必须是非空字符串或 None")
        if iGraph is not None and not isinstance(iGraph, bool):
            raise TypeError("iGraph 参数必须是布尔类型或 None")

        if token is not None:
            self.config['token'] = token
        if apiURL is not None:
            self.config['apiURL'] = apiURL
        if username is not None:
            self.config['username'] = username
        if model is not None:
            self.config['model'] = model
        if comLibName is not None:
            self.config['comLibName'] = comLibName
        if iGraph is not None:
            self.config['iGraph'] = iGraph
   
    def setInitialConditions(self):
        """
        Descriptions
        ----------
            模块初始化。需要在完成setConfig后手动调用。
        """
        logger.info("[setInitialConditions] 开始初始化")
        logger.debug(f"[setInitialConditions] 配置信息 - apiURL={self.config['apiURL']}, username={self.config['username']}, model={self.config['model']}")

        cloudpss.setToken(self.config['token'])
        os.environ['CLOUDPSS_API_URL'] = self.config['apiURL']

        logger.info(f"[setInitialConditions] 正在获取算例 'model/{self.config['username']}/{self.config['model']}'...")
        self.project = cloudpss.Model.fetch('model/'+self.config['username']+'/'+self.config['model'])

        # 获取当前脚本文件所在的目录
        dir_path = os.path.dirname(os.path.abspath(__file__))

        # 拼接完整的绝对路径
        file_path = os.path.join(dir_path, self.config['comLibName'])
        logger.info(f"[setInitialConditions] 加载组件库: {file_path}")
        with open(file_path, "r", encoding='utf-8') as f:
            self.compLib = json.load(f)
        self.compCount = {key:0 for key in self.compLib.keys()}
        logger.debug(f"[setInitialConditions] 加载了 {len(self.compLib)} 个组件定义")

        if (self.config['deleteEdges']):
            logger.info('[setInitialConditions] 正在获取拓扑信息...')
            self.refreshTopology()
            logger.info('[setInitialConditions] 正在替换引脚连接关系...')
            self.deleteEdges()

        logger.info('[setInitialConditions] 正在初始化组件字典...')
        self.setCompLabelDict()
        self.setChannelPinDict()
        self.current_canvas = self.project.revision.implements.diagram.canvas[0]['key']
        self.initCanvasPos(self.current_canvas)
        logger.debug(f"[setInitialConditions] 当前画布: {self.current_canvas}")

        if(self.config['iGraph'] == True):
            logger.info('[setInitialConditions] 正在生成 iGraph 图（耗时较长，可在 config 中设置 iGraph 为 False 以关闭该功能）...')
            self.refreshTopology()
            self.generateNetwork()
            self.NetShapeConfig = {'model/CloudPSS/_newBus_3p':{'color':'cyan','shape':'circle','size':8,'label_size':10},
                'model/CloudPSS/_newTransformer_3p2w':{'color':'darkolivegreen','shape':'triangle-up','size':8,'label_size':10},
                'model/CloudPSS/_newTransformer_3p3w':{'color':'darkolivegreen','shape':'triangle-up','size':8,'label_size':10},
                'model/CloudPSS/TranssmissionLineRouter':{'color':'gold','shape':'square-open','size':8,'label_size':10},
                'model/CloudPSS/SyncGeneratorRouter':{'color':'plum','shape':'diamond','size':8,'label_size':10},
                'model/admin/WGSource':{'color':'plum','shape':'diamond','size':8,'label_size':10},
                'model/CloudPSS/PVStation':{'color':'plum','shape':'diamond','size':8,'label_size':10},
                'model/CloudPSS/_newACVoltageSource_3p':{'color':'plum','shape':'diamond','size':8,'label_size':10},
                'model/admin/DCLine':{'color':'orange','shape':'square','size':10,'label_size':10}
                }

    def refreshTopology(self):
        """
        Descriptions
        ----------
            刷新拓扑。
        """
        logger.info("[refreshTopology] 开始刷新拓扑信息")
        try:
            revision = cloudpss.ModelRevision.create(self.project.revision)
            logger.debug(f"[refreshTopology] 创建 ModelRevision, hash={revision['hash']}")

            self.topo = cloudpss.ModelTopology.fetch(revision['hash'], 'emtp', self.project.configs[self.project.context['currentConfig']],maximumDepth = 0).toJSON()
            logger.info(f"[refreshTopology] 拓扑刷新成功, 共 {len(self.topo.get('components', {}))} 个组件")
        except Exception as e:
            logger.error(f"[refreshTopology] 刷新拓扑失败: {str(e)}", exc_info=True)
            raise

    def getEdgeTopoPinNum(self, cid: Annotated[str, Field(description="元件ID。")]) -> str:
        """
        获取边的拓扑引脚编号。

        Returns
        -------
        str
            拓扑引脚编号。
        """
        # 参数验证
        if not isinstance(cid, str) or not cid:
            raise ValueError("cid 参数必须是非空字符串")

        j = self.project.getComponentByKey(cid)
        for st in range(2):

            sourcetarget=[j.source, j.target][st]
            if('cell' not in sourcetarget.keys()):
                continue
            c0 = sourcetarget['cell']
            c = '/'+c0
            if('port' not in sourcetarget.keys()):
                return self.getEdgeTopoPinNum(c0)  # Bug修复: 移除多余的self参数
            if(c in self.topo['components'].keys()):
                return self.topo['components'][c]['pins'][sourcetarget['port']]
            return '0'            
 
    def deleteEdges(self):
        """
        Descriptions
        ----------
            删除网络中的边（shape=diagram-edges的元件），并设置引脚名称连接。
        """
        logger.info("[deleteEdges] 开始删除边并重构引脚连接")
        self.topoPinNameDict = {}
        for i,j in self.topo['components'].items():
            for p,k in j['pins'].items():
                if(k==''):
                    continue
                if(int(k) not in self.topoPinNameDict.keys()):
                    self.topoPinNameDict[int(k)] = []
                pname = self.project.getComponentByKey(i[1:]).pins[p]
                if(pname!='' and pname not in self.topoPinNameDict[int(k)]):
                    self.topoPinNameDict[int(k)].append(pname)
            for k in j['args'].values():
                if(str(k) in self.topo['mappings']['in'].keys()):
                    kk = self.topo['mappings']['in'][k]
                elif(str(k) in self.topo['mappings']['out'].keys()):
                    kk = self.topo['mappings']['out'][k]
                else:
                    continue
                if(int(kk) not in self.topoPinNameDict.keys()):
                    self.topoPinNameDict[int(kk)] = []
                    pname = self.project.getComponentByKey(i[1:]).pins[p]
                    if(pname!='' and pname not in self.topoPinNameDict[int(kk)]):
                        self.topoPinNameDict[int(kk)].append(pname)
        # print(self.topoPinNameDict))
        count = 0
        pinName0 = 'AutoAddPin'+time.strftime("%Y%m%d%H%M%S", time.localtime())+'_'
        for i,j in self.topoPinNameDict.items():
            if(j==[]):
                j.append(pinName0+str(count))
                count = count+1
        logger.debug(f'[deleteEdges] 生成了 {count} 个自动引脚名称')
        logger.info('[deleteEdges] 第一阶段完成：构建拓扑引脚名称字典')
        topoPinEdgeDict = {}
        edge_count = 0
        for i,j in self.project.getAllComponents().items():
            if(j.shape != 'diagram-edge'):
                continue
            edge_count += 1
            p = self.getEdgeTopoPinNum(i)
            if(p not in topoPinEdgeDict.keys()):
                topoPinEdgeDict[p] = []
            if(i not in topoPinEdgeDict[p]):
                topoPinEdgeDict[p].append(i)

        logger.info(f'[deleteEdges] 找到 {edge_count} 条边')
        logger.info('[deleteEdges] 第二阶段：重新设置引脚连接并删除边')

        deleted_count = 0
        for tped_ptr in topoPinEdgeDict.keys():
            for i in topoPinEdgeDict[tped_ptr]:
                j = self.project.getComponentByKey(i)
                if(j.shape != 'diagram-edge'):
                    continue
                for st in range(2):
                    sourcetarget=[j.source, j.target][st]
                    if(('cell' not in sourcetarget.keys()) or ('port' not in sourcetarget.keys())):
                        continue
                    if(self.project.getComponentByKey(sourcetarget['cell']).pins[sourcetarget['port']]==''):
                        self.project.getComponentByKey(sourcetarget['cell']).pins[sourcetarget['port']] = self.topoPinNameDict[int(tped_ptr)][0]
                self.project.revision.implements.diagram.cells.pop(i)
                deleted_count += 1

        logger.info(f'[deleteEdges] 删除边完成，共删除 {deleted_count} 条边')


    def generateNetwork(
        self,
        vid: Annotated[str, Field(description="节点的ID。")] = None,
        nn: Annotated[int, Field(description="邻居的跳数。")] = None,
        chooseRIDList: Annotated[list, Field(description="筛选邻居顶点的 RID 列表。")] = [],
        centerRID: Annotated[list, Field(description="指定中心元件的 RID 列表。")] = ['model/CloudPSS/_newBus_3p'],
        showlabel: Annotated[bool, Field(description="是否显示节点标签。")] = False,
        show: Annotated[bool, Field(description="是否显示图形。")] = True
    ) -> None:
        """
        获取网络中指定节点的邻居节点子图。

       
        """
        self.g = ig.Graph(directed = False)
        self.topoPinCompDict = {}
        for i,j in self.topo['components'].items():
            self.g.add_vertex(i,rid = j['definition'])
            for p,k in j['pins'].items():
                if(k==''):
                    continue
                if(int(k) not in self.topoPinCompDict.keys()):
                    self.topoPinCompDict[int(k)] = []
                if(i not in self.topoPinCompDict[int(k)]):
                    self.topoPinCompDict[int(k)].append(i)
            for k in j['args'].values():
                if(str(k) in self.topo['mappings']['in'].keys()):
                    kk = self.topo['mappings']['in'][k]
                elif(str(k) in self.topo['mappings']['out'].keys()):
                    kk = self.topo['mappings']['out'][k]
                else:
                    continue
                if(int(kk) not in self.topoPinCompDict.keys()):
                    self.topoPinCompDict[int(kk)] = []
                    if(i not in self.topoPinCompDict[int(kk)]):
                        self.topoPinCompDict[int(kk)].append(i)
        ess = []
        es=[]
        value = []
        for i,j in self.topoPinCompDict.items():
            if(len(j)<2):
                continue
            for centerrid in centerRID:
                if(centerrid in [self.topo['components'][k]['definition'] for k in j]):
                    index = [self.topo['components'][k]['definition'] for k in j].index(centerrid)
                    es = [(j[k],j[index]) for k in range(len(j)) if k != index]
                    break
            else:
                es = list(combinations(j, 2))
                
            ess = ess + es
            value = value + [i for k in range(len(es))]
        
        self.g.add_edges(ess,attributes= {'value':value})
        self.g.vs['label'] = [self.topo['components'][i]['label'] for i in self.g.vs['name']]
        self.g.vs['shape'] = 'circle-dot'
        self.g.vs['size'] = 2
        if vid is not None and nn is not None:
            a = self.getNetworkNeighbor(vid,nn,chooseRIDList,self.g)
            self.plotNetwork(a,showlabel, show)

    def getNetworkNeighbor(
        self,
        vid: Annotated[str, Field(description="节点的ID。")],
        nn: Annotated[int, Field(description="邻居的跳数。")],
        chooseRIDList: Annotated[list, Field(description="筛选邻居顶点的 RID 列表。")] = [],
        network: Annotated[ig.Graph, Field(description="要分析的网络。")] = None
    ) -> ig.Graph:
        """
        获取网络中指定节点的邻居节点子图。

        Returns
        -------
        igraph.Graph
            邻居节点子图。
        """
        if not vid.startswith('/'):
                vid = '/' + vid
        if(network == None):
            network = self.g
        flag = 1
        if(vid in network.vs['name']):
            a = network.vs.find(vid) 
        else:
            flag=0
            a = network.vs.find(label=vid,rid = 'model/CloudPSS/_newBus_3p') 
        b = set([a])
        for k in range(nn):
            b0 = b.copy()
            for ii in b:
                c = set(ii.neighbors())
                b0 = b0.union(c)
            b = b0
        if(chooseRIDList!=[]):
            b = set(i for i in b if i['rid'] in chooseRIDList)
        sg = network.subgraph(b)
        # sg.vs['label'] = [self.topo['components'][i]['label'] for i in sg.vs['name']]
        # sg.vs['shape'] = 'circle-dot'
        # sg.vs['size'] = 2
        
        for ii in self.NetShapeConfig.keys():
            jj = self.NetShapeConfig[ii]
            bb = sg.vs.select(rid = ii)
            bb['color'] = jj['color']
            bb['shape'] = jj['shape']
            bb['size'] = jj['size']
            bb['font'] = 'SimHei'
            bb['label_size'] = jj['label_size']

        if(vid in network.vs['name']):
            a = sg.vs.find(vid) 
        else:
            flag=0
            a = sg.vs.find(label=vid,rid = 'model/CloudPSS/_newBus_3p') 
        a['color'] = 'chocolate'
        # plotNetwork(sg)
        return sg
    def plotNetwork(
        self,  # Bug修复: 添加缺失的self参数
        a: Annotated[object, Field(description="要绘制的igraph网络")],
        showlabel: Annotated[bool, Field(description="是否显示节点标签")] = False,
        show: Annotated[bool, Field(description="是否显示图形")] = True
    ) -> object:
        """
        绘制网络图。

        Returns
        -------
        object
            Plotly图形对象。
        """
        # 参数验证
        if a is None:
            raise ValueError("a 参数不能为 None")
        if not isinstance(showlabel, bool):
            raise TypeError("showlabel 参数必须是布尔类型")
        if not isinstance(show, bool):
            raise TypeError("show 参数必须是布尔类型")
        labels=list(a.vs['label'])
        N=len(labels)
        E=[e.tuple for e in a.es]# list of edges
        layt = a.layout_kamada_kawai()
        Xn=[layt[k][0] for k in range(N)]
        Yn=[layt[k][1] for k in range(N)]
        Xe=[]
        Ye=[]
        for e in E:
            Xe+=[layt[e[0]][0],layt[e[1]][0], None]
            Ye+=[layt[e[0]][1],layt[e[1]][1], None]

        trace1=go.Scatter(x=Xe,
                    y=Ye,
                    mode='lines',
                    line= dict(color='rgb(210,210,210)', width=1),
                    hoverinfo='none'
                    )
        if(showlabel):
            mode = 'markers+text'
        else:
            mode = 'markers'
        trace2=go.Scatter(x=Xn,
                    y=Yn,
                    mode=mode,
                    name='ntw',
                    marker=dict(symbol=a.vs.get_attribute_values('shape'),
                                                size=[5 if i ==None else i for i in a.vs.get_attribute_values('size') ],
                                                color=['#6959CD' if i ==None else i for i in a.vs.get_attribute_values('color') ],
                                                line=dict(color='rgb(50,50,50)', width=0.5)
                                                ),
                    text=labels
                    )

        axis=dict(showline=False, # hide axis line, grid, ticklabels and  title
                zeroline=False,
                showgrid=False,
                showticklabels=False,
                title=''
                )

        width = DEFAULT_NETWORK_WIDTH
        height = DEFAULT_NETWORK_HEIGHT
        layout=go.Layout(
            font= dict(size=12),
            showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)',
            autosize=False,
            width=width,
            height=height,
            xaxis=go.layout.XAxis(axis),
            yaxis=go.layout.YAxis(axis),
            margin=go.layout.Margin(
                l=40,
                r=40,
                b=85,
                t=100,
            ),
            hovermode='closest',
            annotations=[
                dict(
                showarrow=False,
                    xref='paper',
                    yref='paper',
                    x=0,
                    y=-0.1,
                    xanchor='left',
                    yanchor='bottom',
                    font=dict(
                    size=14
                    )
                    )
                ]
            )

        data=[trace1, trace2]
        fig=go.Figure(data=data, layout=layout)
        if show:
            fig.show()
        return fig

    def setCompLabelDict(self):
        """
        Descriptions
        ----------
            从元件label指向元件的字典生成。
            self.compLabelDict[label]={key1:Comp1,key2:Comp2}
        """
        logger.info("[setCompLabelDict] 开始构建组件标签字典")
        self.compLabelDict = {}
        comp_count = 0

        for key in self.project.getAllComponents().keys():
            comptemp = self.project.getComponentByKey(key)
            if('diagram-component' in comptemp.shape):
                label = comptemp.label
                if(label not in self.compLabelDict.keys()):
                    self.compLabelDict[label] = {}
                self.compLabelDict[label][key] = comptemp
                comp_count += 1

        logger.info(f"[setCompLabelDict] 组件标签字典构建完成 - 共 {comp_count} 个组件, {len(self.compLabelDict)} 个不同标签")
            
    def setChannelPinDict(self):
        """
        Descriptions
        ----------
            从输出通道的pin指向通道元件的key的字典生成。
            self.channelPinDict[pin] = key;
        """
        logger.info("[setChannelPinDict] 开始构建通道引脚字典")
        self.channelPinDict = {}
        channel_count = 0

        for key in self.project.getComponentsByRid('model/CloudPSS/_newChannel').keys():
            comptemp = self.project.getComponentByKey(key)
            pin0 = comptemp.pins['0']
            self.channelPinDict[str(pin0)] = key
            channel_count += 1

        logger.info(f"[setChannelPinDict] 通道引脚字典构建完成 - 共 {channel_count} 个通道")    
    
    def addComp(
        self,
        compJson: Annotated[dict, Field(description="元件的JSON数据")],
        id1: Annotated[str, Field(description="元件的key")] = None,
        canvas: Annotated[str, Field(description="元件所在的图层（图纸）")] = None,
        position: Annotated[dict, Field(description="元件的位置")] = None,
        args: Annotated[dict, Field(description="元件的参数")] = None,
        pins: Annotated[dict, Field(description="元件的引脚")] = None,
        label: Annotated[str, Field(description="元件的标签")] = None
    ) -> None:
        """
        增加元件。

        """
        # 参数验证
        if not isinstance(compJson, dict):
            raise TypeError("compJson 参数必须是字典类型")
        if id1 is not None and not isinstance(id1, str):
            raise TypeError("id1 参数必须是字符串或 None")
        if canvas is not None and not isinstance(canvas, str):
            raise TypeError("canvas 参数必须是字符串或 None")
        if position is not None and not isinstance(position, dict):
            raise TypeError("position 参数必须是字典或 None")
        if args is not None and not isinstance(args, dict):
            raise TypeError("args 参数必须是字典或 None")
        if pins is not None and not isinstance(pins, dict):
            raise TypeError("pins 参数必须是字典或 None")
        if label is not None and not isinstance(label, str):
            raise TypeError("label 参数必须是字符串或 None")

        compJson1 = copy.deepcopy(compJson)

        if id1 is not None:
            compJson1['id'] = id1
        if position is not None:
            compJson1['position'] = position
        if canvas is not None:
            compJson1['canvas'] = canvas
        if args is not None:
            compJson1['args'].update(args)
        if pins is not None:
            compJson1['pins'].update(pins)
        if label is not None:
            compJson1['label'] = label
        comp = Component(compJson1)
        self.project.revision.implements.diagram.cells[compJson1['id']] = comp
    
    def addxPos(
        self,
        canvas: Annotated[str, Field(description="当前图纸的key")],
        compJson: Annotated[dict, Field(description="要添加的元件的JSON")],
        MaxX: Annotated[float, Field(description="最大横坐标，超过则换行")] = None
    ) -> None:
        """
        用于更新元件在 x 轴上的坐标，并检查是否需要换行。
        """
        # 参数验证
        if not isinstance(canvas, str) or not canvas:
            raise ValueError("canvas 参数必须是非空字符串")
        if not isinstance(compJson, dict):
            raise TypeError("compJson 参数必须是字典类型")
        if MaxX is not None and not isinstance(MaxX, (int, float)):
            raise TypeError("MaxX 参数必须是数字或 None")
        if 'size' not in compJson or 'width' not in compJson['size']:
            raise ValueError("compJson 必须包含 'size' 和 'width' 字段")

        self.pos[canvas]['x'] = self.pos[canvas]['x'] + compJson['size']['width']
        self.pos[canvas]['maxdy'] = max(self.pos[canvas]['maxdy'], compJson['size']['height'])
        if MaxX is not None and MaxX < self.pos[canvas]['x']:
            self.newLinePos(canvas)
        
    def newLinePos(
        self,
        canvas: Annotated[str, Field(description="当前图纸的key")]
    ) -> None:
        """
        用于在图纸中执行换行操作，即将下一个元件的坐标设置为新行的起始位置。
        """
        # 参数验证
        if not isinstance(canvas, str) or not canvas:
            raise ValueError("canvas 参数必须是非空字符串")
        if canvas not in self.pos:
            raise ValueError(f"canvas '{canvas}' 未在 pos 字典中初始化")

        self.pos[canvas]['x'] = self.pos[canvas]['x0']
        self.pos[canvas]['y'] = self.pos[canvas]['y'] + self.pos[canvas]['dy'] + self.pos[canvas]['maxdy']
        self.pos[canvas]['maxdy'] = 0
        
    def addCompInCanvas(
        self,
        compJson: Annotated[dict, Field(description="元件的定义")],
        key: Annotated[str, Field(description="元件的key前缀")],
        canvas: Annotated[str, Field(description="元件所在的画布")],
        addN: Annotated[bool, Field(description="是否自动添加后缀")] = None,
        addN_label: Annotated[bool, Field(description="是否给标签添加后缀")] = None,
        args: Annotated[dict, Field(description="元件的参数")] = None,
        pins: Annotated[dict, Field(description="元件的引脚")] = None,
        label: Annotated[str, Field(description="元件的标签")] = None,
        dX: Annotated[int, Field(description="元件之间的x轴间距")] = 10,
        MaxX: Annotated[float, Field(description="换行参数，图纸中一行元件的最大宽度")] = None
    ) -> Tuple[str, str]:
        """
        在图纸中新增元件，包括添加元件、为元件key及标签添加后缀、更新坐标位置等功能。

        Returns
        -------
        Tuple[str, str]
            返回新增元件的key和标签。
        """
        # 参数验证
        if not isinstance(compJson, dict):
            raise TypeError("compJson 参数必须是字典类型")
        if not isinstance(key, str) or not key:
            raise ValueError("key 参数必须是非空字符串")
        if not isinstance(canvas, str) or not canvas:
            raise ValueError("canvas 参数必须是非空字符串")
        if args is not None and not isinstance(args, dict):
            raise TypeError("args 参数必须是字典类型或 None")
        if pins is not None and not isinstance(pins, dict):
            raise TypeError("pins 参数必须是字典类型或 None")
        if not isinstance(dX, (int, float)):
            raise TypeError("dX 参数必须是数字类型")

        if addN is None:
            addN = True
        if addN_label is None:
            addN_label = False
        posTemp = {k: v for k, v in self.pos[canvas].items() if k in ['x','y']}


        if(key not in self.compCount.keys()):
            self.compCount[key] = 0
        if(addN):
            self.compCount[key]+=1
            id1Temp = key+'_'+str(self.compCount[key])
        else:
            id1Temp = key
        if (label is None):
            label = id1Temp
        if(addN_label):
            label = label + '_'+str(self.compCount[key])

        # Bug修复: 处理args为None的情况
        argsCopy = args.copy() if args is not None else {}
        if('Name' in argsCopy.keys() and addN_label):
            argsCopy['Name'] = argsCopy['Name'] + '_' + str(self.compCount[key])
        
        self.addComp(compJson,id1Temp,canvas, posTemp, argsCopy, pins, label)
        self.addxPos(canvas, compJson, MaxX)
        self.pos[canvas]['x'] = self.pos[canvas]['x'] + dX


        
        return id1Temp, label
    
    def createCanvas(
        self,
        canvas: Annotated[str, Field(description="图纸的key")],
        name: Annotated[str, Field(description="图纸的名称")]
    ) -> None:
        """
        新增图纸。
        """
        # 参数验证
        if not isinstance(canvas, str) or not canvas:
            raise ValueError("canvas 参数必须是非空字符串")
        if not isinstance(name, str) or not name:
            raise ValueError("name 参数必须是非空字符串")

        self.project.revision.implements.diagram.canvas.append({'key': canvas, 'name': name})
        self.initCanvasPos(canvas)
    
    def screenCompByArg(
        self,
        compRID: Annotated[str, Field(description="元件的RID")],
        conditions: Annotated[list, Field(description="筛选条件列表")],
        compList: Annotated[list, Field(description="元件列表")] = None
    ) -> dict:
        """
        通过参数筛选元件。

        Returns
        -------
        dict
            筛选后的元件字典。
        """
        # 参数验证
        if not isinstance(compRID, str) or not compRID:
            raise ValueError("compRID 参数必须是非空字符串")
        if not isinstance(conditions, (list, dict)):
            raise TypeError("conditions 参数必须是列表或字典类型")
        if compList is not None and not isinstance(compList, list):
            raise TypeError("compList 参数必须是列表类型或 None")

        logger.info(f"[screenCompByArg] 开始筛选元件 - compRID={compRID}")
        logger.debug(f"[screenCompByArg] 筛选条件: {conditions}")

        comps = self.project.getComponentsByRid(compRID)
        logger.debug(f"[screenCompByArg] 找到 {len(comps)} 个 {compRID} 类型的元件")
        screenedComps = {}
        if not isinstance(conditions,list):
            conditions = [conditions]
        
        if(compList!=None):
            ordered_keys = [key for key in compList if key in comps]
            comps = {key: comps[key] for key in ordered_keys}
            
        for k in comps.keys():
            flag = True
            for c in conditions:
                if(c['arg']=='label'):
                    a = comps[k].label
                else:
                    a = comps[k].args[c['arg']]
                

                flag = True
                Min = c['Min']
                Max = c['Max']
                Set = c['Set']
                if is_number(a) and ( Min == None or is_number(Min)) and (Max == None or is_number(Max)):
                    if(Min!=None and float(Min) > float(a)):
                        flag = False
                        break
                    if(Max!=None and float(Max) < float(a)):
                        flag = False  
                        break
                    if(Set!=None and (a not in Set)):
                        flag = False
                        break
                else:
                    if(Min!=None and Min > a):
                        flag = False
                        break
                    if(Max!=None and Max < a):
                        flag = False  
                        break
                    if(Set!=None and (a not in Set)):
                        flag = False
                        break

            if(flag):
                screenedComps[k] = comps[k]

        logger.info(f"[screenCompByArg] 筛选完成，符合条件的元件数: {len(screenedComps)}")
        return screenedComps        

    def saveProject(
        self,
        newID: Annotated[str, Field(description="新的算例ID")],
        name: Annotated[str, Field(description="算例的名称")] = None,
        desc: Annotated[str, Field(description="算例的描述")] = None
    ) -> object:
        """
        保存算例。

        Returns
        -------
        object
            保存结果。
        """
        # 参数验证
        if not isinstance(newID, str) or not newID:
            raise ValueError("newID 参数必须是非空字符串")
        if name is not None and not isinstance(name, str):
            raise TypeError("name 参数必须是字符串或 None")
        if desc is not None and not isinstance(desc, str):
            raise TypeError("desc 参数必须是字符串或 None")

        logger.info(f"[saveProject] 开始保存项目 - newID={newID}, name={name}")
        logger.debug(f"[saveProject] 项目描述: {desc}")

        try:
            if(name!=None):
                self.project.name = name
            if(desc!=None):
                self.project.description = desc

            result = self.project.save(newID)
            logger.info(f"[saveProject] 项目保存成功 - newID={newID}")
            return result
        except Exception as e:
            logger.error(f"[saveProject] 保存项目失败 - newID={newID}, error={str(e)}", exc_info=True)
            raise

    def updateCompArgs(
        self,
        args: Annotated[dict, Field(description="元件参数字典")],
        compKeys: Annotated[str, Field(description="元件的key")]
    ) -> str:
        """
        更新指定元件的参数。

        Example
        ----------
        >>> # 将comp1的功率p设置为1
        >>> updateCompArgs({'p': 1}, 'comp1')
        """
        logger.info(f"[updateCompArgs] 更新元件参数 - compKeys={compKeys}")
        logger.debug(f"[updateCompArgs] 参数详情: {args}")

        try:
            self.project.getComponentByKey(compKeys).args.update(args)
            logger.info(f"[updateCompArgs] 元件 '{compKeys}' 参数更新成功")
            return "更新成功"
        except Exception as e:
            logger.error(f"[updateCompArgs] 更新元件参数失败 - compKeys={compKeys}, error={str(e)}", exc_info=True)
            return f"[错误]：{e}"
    
    def getCurrentConfig(
        self,
        configName: Annotated[str, Field(description="参数方案名称，不指定时查询所有")] = None
    ) -> list[dict]:
        """
        获取模型中当前已有的参数方案。

        Returns
        -------
        list of dict
            当前模型中的参数方案列表，包含名称和参数配置。
        """
        logger.info(f"[getCurrentConfig] 查询参数方案 - configName={configName if configName else '全部'}")

        try:
            current_configs = []
            if configName is None:
                configs = self.project.configs
            else:
                configs = [self._get_project_config_or_raise(configName)]

            for config in configs:
                current_configs.append({"名称":config['name'],"参数配置":config['args']})

            logger.info(f"[getCurrentConfig] 找到 {len(current_configs)} 个参数方案")
            logger.debug(f"[getCurrentConfig] 参数方案列表: {current_configs}")
            return current_configs
        except Exception as e:
            logger.error(f"[getCurrentConfig] 查询参数方案失败: {str(e)}", exc_info=True)
            return []
    
    #NOTE:根据自动建模工具库的测试进行了一次更新，更新后的效果还需测试
    def getCurrentJob(
        self,
        stype: Annotated[str, Field(description="'emtps'或'power-flow'，表示电磁暂态仿真或潮流计算。")] = None,
        jobName: Annotated[str, Field(description="计算方案名称，不指定时查询所有")] = None
    ) -> list[dict]:
        """
        获取模型中当前已有的计算方案。

        Returns
        -------
        list of dict
            当前模型中的计算方案列表，包含详细配置。
        """
        logger.info(f"[getCurrentJob] 查询计算方案 - stype={stype}, jobName={jobName if jobName else '全部'}")
        emtps_mapping = {"sim_option":"仿真类型","begin_time":"开始时间","end_time":"结束时间","step_time":"积分步长","output_channels":"输出通道","solver":"求解器","init_cfg":"是否配置启动参数","snapshot_cfg":"是否配置断面参数",
        "solver_option":"计算选项","n_cpu":"核心数","n_ele_cpu":"电气核心数","ctrlparallel_option":"控制系统与电气系统并行","partition_option":"配置负载均衡策略",
        "@queue":"任务队列","@tres":"计算资源","@priority":"优先级"}
        emtps_value_mapping={
            "仿真类型":{0:"离线仿真",1:"实时仿真",2:"组网仿真"},
            "求解器":{0:"常规",1:"开关/离散事件处理增强"},
            "计算选项":{0:"常规",1:"分网并行",2:"CPU Turbo",3:"CPU Super Turbo"},
            "任务队列":{1:"默认队列",2:"超算中心",3:"Function队列"},
            "是否配置启动参数":{0:"关",1:"开"},
            "是否配置断面参数":{0:"关",1:"开"},
            "控制系统与电气系统并行":{0:"关",1:"开"},
            "配置负载均衡策略":{0:"关",1:"开"},
        }

        powerFlow_mapping = {
            'UseBusVoltageAsInit': "使用母线电压幅值",
            'UseBusAngleAsInit': "使用母线电压相角",
            'UseVoltageLimit':"考虑电压约束",
            'UseReactivePowerLimit': "考虑无功约束",
            "Method":"求解方式",
            'MaxIteration': "最大迭代次数",
            "Tolerance":"迭代容差",
            '@queue': "任务队列",
            '@tres': '计算资源',
            '@priority':"优先级"}
        powerFlow_value_mapping={
            "使用母线电压幅值":{0:"关",1:"开"},
            "使用母线电压相角":{0:"关",1:"开"},
            "考虑电压约束":{0:"关",1:"开"},
            "考虑无功约束":{0:"关",1:"开"},
            "求解方式":{"power_flow":"潮流计算","power_imbalance":"功率不平衡求解","common_format":"生成潮流文件"},
            "任务队列":{1:"默认队列",3:"Function队列"},
        }
        # 1. 定义不同类型的配置映射，方便后续扩展
        type_configs = {
            "emtps": {
                "rid": "function/CloudPSS/emtps",
                "mapping": emtps_mapping,
                "val_mapping": emtps_value_mapping,
                "name_label": "名称"
            },
            "power-flow": {
                "rid": "function/CloudPSS/power-flow",
                "mapping": powerFlow_mapping,
                "val_mapping": powerFlow_value_mapping,
                "name_label": "名称（不可修改）"
            }
        }
        current_jobs = []
        if jobName is None:
            jobs = self.project.jobs
            logger.debug(f"[getCurrentJob] 所有任务: {jobs}")
        else:
            jobs  = [self._get_project_job_or_raise(jobName)]
            logger.debug(f"[getCurrentJob] 查询到的任务: {jobs}")
        

        for job in jobs:

            rid = job.get('rid',"")
            # 识别当前Job的类型
            current_job_stype = None
            for k, config in type_configs.items():
                if rid == config['rid']:
                    current_job_stype = k
                    break
            # 过滤逻辑
            # 如果stype为空，直接跳过，不用处理；如果stype不为空，则需要获取类型为stype的计算方案,跳过其他方案
            if stype and current_job_stype != stype:
                continue
            # 如果是未知的类型且 stype 为空（即获取所有时），可以选择跳过或报错
            if not current_job_stype:
                logger.warning(f"[get_current_job] 跳过未知的计算方案类型: {rid}")
                continue
            # 执行解析逻辑
            conf = type_configs[current_job_stype]
            job_args = job.get('args', {})
            
            # 字段映射转换
            job_dict = {conf['mapping'][k]: v for k, v in job_args.items() if k in conf['mapping']}
            # 值转换 (解码)
            job_dict = decode_dict(job_dict, conf['val_mapping'])
            
            # 补充基础信息
            job_dict[conf['name_label']] = job.get('name')
            job_dict['rid'] = rid

            current_jobs.append(job_dict)

        logger.info(f"[getCurrentJob] 找到 {len(current_jobs)} 个 {stype} 类型的计算方案")
        return current_jobs
    
    def powerFlowModifyByID(
        self,
        pfresultID: Annotated[str, Field(description="潮流计算结果ID")]
    ) -> str:
        """
        获取指定ID的潮流计算结果并写回模型。
        """
        # 参数验证
        if not isinstance(pfresultID, str) or not pfresultID:
            raise ValueError("pfresultID 参数必须是非空字符串")

        logger.info(f"[powerFlowModifyByID] 开始获取潮流计算结果 - pfresultID={pfresultID}")

        try:
            r = cjob.fetch(pfresultID)
            logger.debug(f"[powerFlowModifyByID] 任务已获取，等待完成...")

            while not r.status():
                time.sleep(2)

            pfresult = r.result
            logger.info('[powerFlowModifyByID] 任务完成，正在回写潮流数据...')
            pfresult.powerFlowModify(self.project)
            logger.info('[powerFlowModifyByID] 潮流数据回写完成')
            return '潮流数据回写完成。'
        except Exception as e:
            logger.error(f"[powerFlowModifyByID] 回写潮流数据失败: {str(e)}", exc_info=True)
            return f"[错误] 回写潮流数据失败: {e}"

    def checkSimulationStatus(self) -> str:
        """
        检查当前仿真状态。
        """
        logger.info("[checkSimulationStatus] 检查仿真状态")

        if self.runner is None:
            logger.warning("[checkSimulationStatus] Runner 未初始化")
            return "仿真未开始"

        status = self.runner.status()
        logger.info(f"[checkSimulationStatus] Runner 状态: {status}")

        if status == 0:
            return "仿真正在进行中..."
        elif status == 1:
            return "仿真已完成"
        else:
            return "仿真未开始或已停止"
    def convertLabelToKey(
        self,
        labels: Annotated[list[str], Field(description="元件标签或名称列表")]
    ) -> dict:
        """
        将元件标签(或名称)转换为元件键或id。

        Returns
        -------
        dict
            返回母线标签对应的元件id列表
        """
        # 参数验证
        if not isinstance(labels, list):
            raise TypeError("labels 参数必须是列表类型")
        if not labels:
            raise ValueError("labels 列表不能为空")
        for label in labels:
            if not isinstance(label, str):
                raise TypeError("labels 列表中的所有元素必须是字符串")

        logger.info(f"[convertLabelToKey] 开始转换标签 - labels={labels}")
        keysList = []

        try:
            for label in labels:
                if label not in self.compLabelDict:
                    logger.error(f"[convertLabelToKey] 标签 '{label}' 不存在于 compLabelDict 中")
                    raise KeyError(f"[convertLabelToKey] 标签 '{label}' 不存在于 SA.compLabelDict 中。")

                for key in self.compLabelDict[label].keys():
                    keysList.append(key)
                    logger.debug(f"[convertLabelToKey] 标签 '{label}' -> key '{key}'")

            logger.info(f"[convertLabelToKey] 转换完成，共 {len(keysList)} 个组件")
            return {"busKeys":keysList}

        except KeyError as e:
            logger.error(f"[convertLabelToKey] 键错误: {str(e)}", exc_info=True)
            raise
        except Exception as e:
            logger.error(f"[convertLabelToKey] 处理标签时发生错误: {str(e)}", exc_info=True)
            raise RuntimeError(f"[convertLabelToKey] 处理标签时发生错误: {e}")
