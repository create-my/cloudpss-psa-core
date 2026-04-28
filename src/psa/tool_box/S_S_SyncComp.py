"""
调相机选址定容相关分析模块 (S_S_SyncComp)

本模块基于StabilityAnalysis模块构建，实现电网稳定问题的高级分析。
实现了新增调相机、计算电压敏感度VSI、计算故障严重程度SI等功能。
"""

from datetime import datetime
import uuid
import cloudpss
import os
import time
import json
import re
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
import pandas as pd
from .PSAToolbox import PSAToolbox

from cloudpss.job.job import Job as cjob

import math
import logging

from typing import Annotated, Optional, List, Dict, Tuple, Any

from pydantic import Field
import copy
from psa.utils.SaveToMinIO import upload_plotly_to_minio, upload_json_to_minio
from psa.utils.SaveToLocal import upload_plotly_to_local, upload_json_to_local
from scipy import optimize

from string import Template

logger = logging.getLogger(__name__)


# ==================== 常量定义 ====================
class Constants:
    """集中管理所有魔术数字和配置常量"""

    # 画布相关
    CANVAS_SYNC_ID = os.getenv('SSC_CANVAS_SYNC_ID', 'canvas_AutoSA_Sync_Compensators')
    CANVAS_DYN_Q_ID = os.getenv('SSC_CANVAS_DYN_Q_ID', 'canvas_AutoSA_Dynamic_Q')

    # 默认电压相关参数
    DEFAULT_SVC_CAPACITY_MVAR = float(os.getenv('SSC_DEFAULT_SVC_CAPACITY_MVAR', '10'))
    DEFAULT_PCS_UNIT_CAPACITY_MVAR = float(os.getenv('SSC_DEFAULT_PCS_UNIT_CAPACITY_MVAR', '0.2'))

    # 仿真时间相关参数
    DEFAULT_SIM_FAULT_TIME = float(os.getenv('SSC_DEFAULT_SIM_FAULT_TIME', '4.0'))
    DEFAULT_VOLTAGE_AVG_WINDOW = float(os.getenv('SSC_DEFAULT_VOLTAGE_AVG_WINDOW', '0.5'))

    # 电压裕度判断条件
    DEFAULT_VOLTAGE_MARGIN_CRITERIA = [[0.1, 3, 0.75, 1.25], [3, 999, 0.95, 1.05]]

    # 电压恢复比例
    STABLE_VOLTAGE_MIN_RECOVERY_RATIO = float(os.getenv('SSC_STABLE_VOLTAGE_MIN_RECOVERY_RATIO', '0.5'))
    STABLE_VOLTAGE_MAX_RECOVERY_RATIO = float(os.getenv('SSC_STABLE_VOLTAGE_MAX_RECOVERY_RATIO', '1.5'))

    # 迭代优化相关
    MAX_ITERATION_COUNT = int(os.getenv('SSC_MAX_ITERATION_COUNT', '20'))
    ITERATION_CONVERGENCE_THRESHOLD = float(os.getenv('SSC_ITERATION_CONVERGENCE_THRESHOLD', '0.5'))
    DEFAULT_ITERATION_SPEED_RATIO = float(os.getenv('SSC_DEFAULT_ITERATION_SPEED_RATIO', '0.2'))
    MIN_CAPACITY_OFFSET = float(os.getenv('SSC_MIN_CAPACITY_OFFSET', '0.1'))
    MAX_CAPACITY_LIMIT = float(os.getenv('SSC_MAX_CAPACITY_LIMIT', '800.0'))

    # AVR参数
    DEFAULT_AVR_K = int(os.getenv('SSC_DEFAULT_AVR_K', '30'))
    DEFAULT_AVR_KA = float(os.getenv('SSC_DEFAULT_AVR_KA', '14.2'))
    FIRST_BUS_AVR_K = int(os.getenv('SSC_FIRST_BUS_AVR_K', '2'))
    FIRST_BUS_AVR_KA = int(os.getenv('SSC_FIRST_BUS_AVR_KA', '10'))

    # SVC和断路器相关
    DEFAULT_BREAKER_INIT_STATE = os.getenv('SSC_DEFAULT_BREAKER_INIT_STATE', '0')
    DEFAULT_BREAKER_DROP_STATE = os.getenv('SSC_DEFAULT_BREAKER_DROP_STATE', '1')

    # 常量值
    CONSTANT_VALUE_ZERO = os.getenv('SSC_CONSTANT_VALUE_ZERO', '0')
    CONSTANT_VALUE_ONE = os.getenv('SSC_CONSTANT_VALUE_ONE', '1')

    # 变压器默认参数
    DEFAULT_TRANSFORMER_XL = os.getenv('SSC_DEFAULT_TRANSFORMER_XL', '0.1')
    DEFAULT_TRANSFORMER_RL = os.getenv('SSC_DEFAULT_TRANSFORMER_RL', '0')
    DEFAULT_TRANSFORMER_CAPACITY = os.getenv('SSC_DEFAULT_TRANSFORMER_CAPACITY', '100')

    # 增益默认值
    DEFAULT_GAIN_VALUE = os.getenv('SSC_DEFAULT_GAIN_VALUE', '1')

    # 文件和路径
    DEFAULT_COMP_LIB_FILE = os.getenv('SSC_DEFAULT_COMP_LIB_FILE', 'saSource.json')

    # 轮询相关
    POLLING_INTERVAL_SECONDS = int(os.getenv('SSC_POLLING_INTERVAL_SECONDS', '2'))
    MAX_POLLING_ATTEMPTS = int(os.getenv('SSC_MAX_POLLING_ATTEMPTS', '6000'))  

    # 极大值标记
    LARGE_POSITIVE_VALUE = int(os.getenv('SSC_LARGE_POSITIVE_VALUE', '9999999'))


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


def _generate_timestamp_path(base_path: str, file_prefix: str, file_extension: str) -> Tuple[str, datetime]:
    """
    生成带时间戳的MinIO路径

    Args:
        base_path: 基础路径
        file_prefix: 文件前缀
        file_extension: 文件扩展名

    Returns:
        (完整路径, datetime对象)
    """
    now = datetime.now()
    timestamp = time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())
    unique_id = uuid.uuid4().hex[:6]

    path = f'{base_path}/{now.year}/{now.month}/{now.day}/{file_prefix}_{timestamp}_{unique_id}.{file_extension}'
    return path, now


def _calculate_voltage_average(voltage_y: List[float], start_idx: int, end_idx: int) -> float:
    """
    计算电压平均值

    Args:
        voltage_y: 电压数据
        start_idx: 起始索引
        end_idx: 结束索引

    Returns:
        平均电压值
    """
    if end_idx <= start_idx:
        logger.warning(f"无效的索引范围: start={start_idx}, end={end_idx}")
        return 0.0

    segment = voltage_y[start_idx:end_idx]
    return sum(segment) / len(segment) if segment else 0.0


def _get_plot_channel_names(result: Any, plot_index: int) -> List[str]:
    """优先用轻量接口获取通道名称，避免直接拉取完整 traces。"""
    try:
        channel_names = result.getPlotChannelNames(plot_index)
    except Exception as exc:
        logger.debug(f"获取通道名称失败，回退到 traces: {exc}")
        channel_names = None

    if channel_names:
        return list(channel_names)

    plot = result.getPlot(plot_index)
    if plot is None:
        return []
    return [trace.get('name', f'channel_{idx}') for idx, trace in enumerate(plot.get('data', {}).get('traces', []))]


def _get_plot_channel_series(result: Any, plot_index: int, channel_name: str, fallback_trace: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """按通道读取波形；仅在缺少轻量接口时回退到已有 trace。"""
    try:
        channel_data = result.getPlotChannelData(plot_index, channel_name)
    except Exception as exc:
        logger.debug(f"按通道读取波形失败，回退到 traces: {exc}")
        if fallback_trace is None:
            raise
        channel_data = fallback_trace

    return {
        "name": channel_name,
        "x": channel_data.get("x", []),
        "y": channel_data.get("y", []),
    }


# ==================== 主类 ====================

class S_S_SyncComp(PSAToolbox):
    """调相机选址定容分析工具类"""

    def __init__(self):
        super(S_S_SyncComp, self).__init__()

        logger.info("初始化 S_S_SyncComp 工具类")

        # 组件名称映射
        self.compNames.update({
            'SyncGeneratorRouter': 'SA_同步发电机',
            '_newBus_3p': 'SA_三相母线',
            '_PSASP_AVR_11to12': 'SA_调压器11-12型',
            '_newTransformer_3p2w': 'SA_双绕组变压器',
            '_newShuntLC_3p': 'SA_注入动态无功',
            '_newGain': 'SA_Gain',
            'HW_PCS_TEST_Mask': 'SA_PCS'
        })

        # 画布ID
        self.cSyncCid = Constants.CANVAS_SYNC_ID
        self.cDynQid = Constants.CANVAS_DYN_Q_ID

        logger.debug(f"画布ID配置 - 调相机: {self.cSyncCid}, 动态无功: {self.cDynQid}")

    def createSSSCACanvas(self) -> None:
        """创建用于调相机分析和动态注入无功的 Canvas"""
        logger.info("开始创建调相机分析和动态注入无功的 Canvas")

        try:
            # 创建画布
            self.createCanvas(self.cSyncCid, '新增调相机分析')
            logger.debug(f"成功创建调相机分析Canvas: {self.cSyncCid}")

            self.createCanvas(self.cDynQid, '动态注入无功')
            logger.debug(f"成功创建动态注入无功Canvas: {self.cDynQid}")

        except Exception as e:
            logger.error(f"创建Canvas失败: {e}")
            raise

        try:
            # 添加常量组件
            self._add_constant_component('SSSCA_Const-0', Constants.CONSTANT_VALUE_ZERO)
            self._add_constant_component('SSSCA_Const-1', Constants.CONSTANT_VALUE_ONE)

            # 添加步进信号发生器
            self._add_step_generator_components()

            self.newLinePos(self.cSyncCid)
            logger.info("成功创建调相机分析Canvas及所有组件")

        except Exception as e:
            logger.error(f"添加Canvas组件失败: {e}")
            raise

    def _add_constant_component(self, name: str, value: str) -> None:
        """添加常量组件"""
        args = {'Name': name, "Value": value}
        pins = {'0': name}
        self.addCompInCanvas(
            self.compLib['_newConstant'],
            key='SSSCA_Const',
            canvas=self.cSyncCid,
            args=args,
            pins=pins,
            label=name
        )
        logger.debug(f"添加常量组件: {name}")

    def _add_step_generator_components(self) -> None:
        """添加步进信号发生器组件"""
        name_temp = 'SSSCA_S2M'
        args_temp = {
            'Name': name_temp,
            'V0': Constants.CONSTANT_VALUE_ZERO,
            'V1': Constants.CONSTANT_VALUE_ONE,
            'Time': Constants.CONSTANT_VALUE_ONE
        }

        self.addCompInCanvas(
            self.compLib['_newStepGen'],
            key='SSSCA_S2M',
            canvas=self.cSyncCid,
            args=args_temp,
            pins={'0': '@SSSCA_S2M'},
            label=name_temp
        )

        self.addCompInCanvas(
            self.compLib['_newStepGen'],
            key='SSSCA_L2N',
            canvas=self.cSyncCid,
            args=args_temp,
            pins={'0': '@SSSCA_L2N'},
            label=name_temp
        )

        logger.debug(f"添加步进信号发生器组件: {name_temp}")

    def getXInterval(
        self,
        xData: Annotated[List[float], Field(description="一维有序数据列表")],
        x: Annotated[float, Field(description="要查找的值")]
    ) -> int:
        """
        使用二分查找法获取 xData 中 x 所在区间的索引

        Args:
            xData: 一维有序数据列表
            x: 要查找的值

        Returns:
            x 所在区间的起始索引
        """
        logger.debug(f"开始二分查找 - 数据长度: {len(xData)}, 查找值: {x}")

        nsize = len(xData)
        if nsize == 0:
            return 0

        upper_limit = nsize - 1
        lower_limit = 0
        z = math.floor((upper_limit + lower_limit) / 2)

        while 0 <= z < (nsize - 1):
            if xData[z] > x:
                if z <= 0:
                    z = 0
                    break
                upper_limit = z
                z = math.floor((upper_limit + lower_limit) / 2)
            elif xData[z + 1] < x:
                if z + 1 >= (nsize - 1):
                    z = nsize - 1
                    break
                lower_limit = z + 1
                z = math.floor((upper_limit + lower_limit) / 2)
            elif xData[z] <= x <= xData[z + 1]:
                break
            else:
                z = 0
                break

        logger.debug(f"二分查找完成 - 区间索引: {z}")
        return z

    def calculateDV(
        self,
        jobName: Annotated[str, Field(description="仿真任务的名称")],
        voltageMeasureK: Annotated[int, Field(description="电压测量通道的键,默认为0")] = 0,
        result: Annotated[object, Field(description="仿真结果对象,如果为None，则使用self.runner.result")] = None,
        Ts: Annotated[float, Field(description="仿真开始时间,默认为4")] = 4,
        dT0: Annotated[float, Field(description="计算初始电压平均值的时间范围,默认为0.5")] = 0.5,
        judge: Annotated[list[list], Field(description="电压裕度判断条件,,默认为[[0.1, 3, 0.75, 1.25], [3, 999, 0.95, 1.05]]")] = [[0.1, 3, 0.75, 1.25], [3, 999, 0.95, 1.05]],
        VminR: Annotated[float, Field(description="稳定电压恢复的最小比例,默认为0.2")] = 0.2,
        VmaxR: Annotated[float, Field(description="稳定电压恢复的最大比例,默认为1.8")] = 1.8,
        ValidName: Annotated[list, Field(description="用于筛选有效通道的名称列表")] = None
    )-> Dict[str, Any]:
        """
        计算电压偏差（DV），评估电压暂态稳定性

        Returns:
            包含电压上限裕度列表、电压下限裕度列表和有效通道索引列表的字典
        """
        logger.info(f"开始计算电压偏差 - 任务: {jobName}, 通道: {voltageMeasureK}")

        if judge is None:
            judge = Constants.DEFAULT_VOLTAGE_MARGIN_CRITERIA

        try:
            job = self.project.getModelJob(jobName)[0]
            step_time = float(job['args']['step_time'])
            end_time = float(job['args']['end_time'])
            logger.debug(f"仿真参数 - 步长: {step_time}s, 结束时间: {end_time}s")

            if result is None:
                result = self.runner.result

            voltageMeasureK = int(voltageMeasureK)
            channel_names = _get_plot_channel_names(result, voltageMeasureK)
            fallback_traces = None
            if channel_names:
                total_channels = len(channel_names)
            else:
                fallback_traces = result.getPlot(voltageMeasureK)['data']['traces']
                total_channels = len(fallback_traces)
                channel_names = [trace.get('name', f'channel_{idx}') for idx, trace in enumerate(fallback_traces)]

            logger.debug(f"获取到 {total_channels} 个电压测量通道")

            dVUj = []
            dVLj = []
            ValidNum = list(range(total_channels))

            for k, name in enumerate(channel_names):
                fallback_trace = fallback_traces[k] if fallback_traces is not None else None
                trace = _get_plot_channel_series(result, voltageMeasureK, name, fallback_trace)
                vx = trace['x']
                vy = trace['y']
                name = trace['name']

                # 计算初始平均电压
                ts = Ts - dT0
                te = Ts
                msV = self.getXInterval(vx, ts)
                meV = self.getXInterval(vx, te)
                Vaverage = _calculate_voltage_average(vy, msV, meV)

                # 初始化裕度为极大值
                dVUj_temp = Constants.LARGE_POSITIVE_VALUE
                dVLj_temp = Constants.LARGE_POSITIVE_VALUE

                # 遍历判断条件
                for j in judge:
                    ts = min(Ts + j[0], end_time)
                    te = min(Ts + j[1], end_time)

                    msV = self.getXInterval(vx, ts)
                    meV = self.getXInterval(vx, te)

                    voltage_segment = vy[msV:meV]
                    dVUj_temp = min(dVUj_temp, j[3] * Vaverage - max(voltage_segment))
                    dVLj_temp = min(dVLj_temp, min(voltage_segment) - j[2] * Vaverage)

                dVUj.append(dVUj_temp)
                dVLj.append(dVLj_temp)

                # 检查电压恢复情况
                ts = end_time - dT0
                te = end_time
                msV = self.getXInterval(vx, ts)
                meV = self.getXInterval(vx, te)

                final_voltage_segment = vy[msV:meV]
                max_final_voltage = max(final_voltage_segment)
                min_final_voltage = min(final_voltage_segment)

                if (max_final_voltage < VminR * Vaverage or
                    min_final_voltage > VmaxR * Vaverage):
                    if k in ValidNum:
                        ValidNum.remove(k)
                    logger.debug(f"通道 {k} ({name}) 电压恢复不满足要求，已移除")

                # 检查名称筛选
                if ValidName is not None:
                    is_valid_name = any(valid_name in name for valid_name in ValidName)
                    if not is_valid_name and k in ValidNum:
                        ValidNum.remove(k)
                        logger.debug(f"通道 {k} ({name}) 名称不在有效列表中，已移除")

            logger.info(f"电压偏差计算完成 - 有效通道数: {len(ValidNum)}/{total_channels}")
            return {
                "电压上限裕度": dVUj,
                "电压下限裕度": dVLj,
                "有效通道索引": ValidNum
            }

        except Exception as e:
            logger.error(f"计算电压偏差失败: {e}", exc_info=True)
            raise

    def calculateSI(
        self,
        jobName: Annotated[str, Field(description="仿真任务的名称")],
        voltageMeasureK: Annotated[int, Field(description="电压测量通道的键")],
        result: Annotated[object, Field(description="仿真结果对象,如果为None，则使用self.runner.result")] = None,
        Ts: Annotated[float, Field(description="扰动发生时间,默认为4")] = 4,
        dT0: Annotated[float, Field(description="计算初始电压平均值的时间范围,默认为0.5")] = 0.5,
        Tinterval: Annotated[float, Field(description="故障清除后，计算积分开始的时间偏移,默认为0.11")] = 0.11,
        T1: Annotated[float, Field(description="计算 SI 时，积分时间窗的长度,默认为3")] = 3,
        dV1: Annotated[float, Field(description="第一阶段电压偏差阈值,默认为0.25")] = 0.25,
        dV2: Annotated[float, Field(description="第二阶段电压偏差阈值,默认为0.1")] = 0.1,
        VminR: Annotated[float, Field(description="稳定电压恢复的最小比例,默认为0.2")] = 0.2,
        VmaxR: Annotated[float, Field(description="稳定电压恢复的最大比例,默认为1.8")] = 1.8
    )-> Dict[str, Any]:
        """
        计算故障严重程度指标（SI）

        Returns:
            包含故障严重程度指标 SI 和有效通道索引列表的字典
        """
        logger.info(f"开始计算故障严重程度指标SI - 任务: {jobName}")

        try:
            job = self.project.getModelJob(jobName)[0]
            step_time = float(job['args']['step_time'])
            end_time = float(job['args']['end_time'])

            if result is None:
                result = self.runner.result

            voltageMeasureK = int(voltageMeasureK)
            channel_names = _get_plot_channel_names(result, voltageMeasureK)
            fallback_traces = None
            if channel_names:
                total_channels = len(channel_names)
            else:
                fallback_traces = result.getPlot(voltageMeasureK)['data']['traces']
                total_channels = len(fallback_traces)
                channel_names = [trace.get('name', f'channel_{idx}') for idx, trace in enumerate(fallback_traces)]

            logger.debug(f"获取到 {total_channels} 个电压测量通道")

            ValidNum = list(range(total_channels))
            SI = 0.0

            for k, name in enumerate(channel_names):
                fallback_trace = fallback_traces[k] if fallback_traces is not None else None
                trace = _get_plot_channel_series(result, voltageMeasureK, name, fallback_trace)
                vx = trace['x']
                vy = trace['y']

                # 计算初始平均电压
                ts = Ts - dT0
                te = Ts
                msV = self.getXInterval(vx, ts)
                meV = self.getXInterval(vx, te)
                Vaverage = _calculate_voltage_average(vy, msV, meV)

                # 检查电压恢复情况
                ts = end_time - dT0
                te = end_time
                msV = self.getXInterval(vx, ts)
                meV = self.getXInterval(vx, te)

                final_voltage_segment = vy[msV:meV]
                max_final_voltage = max(final_voltage_segment)
                min_final_voltage = min(final_voltage_segment)

                if (max_final_voltage < VminR * Vaverage or
                    min_final_voltage > VmaxR * Vaverage):
                    if k in ValidNum:
                        ValidNum.remove(k)
                    logger.debug(f"通道 {k} 电压恢复不满足要求，从SI计算中移除")
                    continue

                # 计算SI
                ts = Ts + Tinterval
                te = Ts + Tinterval + T1
                msV = self.getXInterval(vx, ts)
                meV = self.getXInterval(vx, te)

                # 第一阶段：积分窗口内的电压偏差
                voltage_threshold_1_lower = (1 - dV1) * Vaverage
                voltage_threshold_1_upper = (1 + dV1) * Vaverage
                segment_1 = vy[msV:meV]
                violation_count_1 = sum(
                    1 for v in segment_1
                    if v < voltage_threshold_1_lower or v > voltage_threshold_1_upper
                )
                SI += violation_count_1 / len(segment_1) if segment_1 else 0

                # 第二阶段：积分窗口后的电压偏差
                voltage_threshold_2_lower = (1 - dV2) * Vaverage
                voltage_threshold_2_upper = (1 + dV2) * Vaverage
                segment_2 = vy[meV:]
                violation_count_2 = sum(
                    1 for v in segment_2
                    if v < voltage_threshold_2_lower or v > voltage_threshold_2_upper
                )
                SI += violation_count_2 / len(segment_2) if segment_2 else 0

            # 计算平均SI
            if len(ValidNum) > 0:
                SI = SI / len(ValidNum)
            else:
                logger.warning("没有有效通道用于SI计算，SI设为0")
                SI = 0.0

            logger.info(f"SI计算完成 - SI值: {SI:.4f}, 有效通道数: {len(ValidNum)}")
            return {"SI": SI, "ValidNum": ValidNum}

        except Exception as e:
            logger.error(f"计算故障严重程度指标SI失败: {e}", exc_info=True)
            raise

    def draw_DUDV(
        self,
        dVUj: Annotated[List[float], Field(description="电压上限裕度列表")],
        dVLj: Annotated[List[float], Field(description="电压下限裕度列表")]
    ) -> Dict[str, str]:
        """
        绘制DUDV折线图

        Returns:
            包含电压裕度折线图MinIO路径的字典
        """
        logger.info("开始绘制DUDV折线图")

        try:
            projectKey = self.project.rid.split('/')[-1]
            bucket_name = _safe_get_env('MINIO_BUCKET_NAME') if self.save_to_minio else None

            voltage_upper_violations = [i for i in range(len(dVUj)) if dVUj[i] < 0]
            voltage_lower_violations = [i for i in range(len(dVLj)) if dVLj[i] < 0]
            logger.debug(f"电压上限违规通道索引: {voltage_upper_violations}")
            logger.debug(f"电压下限违规通道索引: {voltage_lower_violations}")

            # 创建图表
            fig = go.Figure()
            channel_index = 0
            SSresult = self.runner.result
            channel_names = _get_plot_channel_names(SSresult, channel_index)

            # 添加违规通道的波形
            for channel_key in [channel_names[i] for i in voltage_upper_violations]:
                channel_data = _get_plot_channel_series(SSresult, channel_index, channel_key)
                x = channel_data['x']
                y = channel_data['y']
                fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name=channel_key))

            # 生成MinIO路径
            base_path = f'{projectKey}/VSIResult/Waveform'
            png_path, now = _generate_timestamp_path(base_path, '电压裕度折线图', 'png')
            html_path, _ = _generate_timestamp_path(base_path, '电压裕度折线图', 'html')

            current_path = None
            # 上传到MinIO
            if self.save_to_minio:
                current_path = upload_plotly_to_minio(fig, self.minio_client, bucket_name, png_path)
            # minio_html_path = upload_plotly_html_to_minio(fig, self.minio_client, bucket_name, html_path)
            if self.save_to_local:
                local_path = upload_plotly_to_local(fig, png_path)
            if not current_path:
                current_path = local_path
            logger.info(f"DUDV折线图已保存到MinIO: {current_path}")
            return {"电压裕度折线图": current_path}

        except Exception as e:
            logger.error(f"绘制DUDV折线图失败: {e}", exc_info=True)
            raise

    def _fetch_result_by_id(self, resultID: str) -> Any:
        """
        获取仿真/潮流计算结果（通用方法）

        Args:
            resultID: 仿真/潮流计算结果ID

        Returns:
            仿真/潮流计算结果对象

        Raises:
            RuntimeError: 获取失败或超时
        """
        logger.debug(f"获取仿真/潮流计算结果: {resultID}")

        try:
            r = cjob.fetch(resultID)
            attempt = 0

            while not r.status():
                if attempt >= Constants.MAX_POLLING_ATTEMPTS:
                    raise RuntimeError(f"获取仿真/潮流计算结果超时，超过{Constants.MAX_POLLING_ATTEMPTS}次轮询")
                time.sleep(Constants.POLLING_INTERVAL_SECONDS)
                attempt += 1

            logger.debug("仿真/潮流计算结果获取成功")
            return r.result

        except Exception as e:
            error_msg = f"仿真/获取潮流计算结果失败: {e}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)

    def _load_vsi_result_from_minio(self, vsi_result_path: str) -> Dict[str, Any]:
        """
        从MinIO加载VSI结果（通用方法）

        Args:
            vsi_result_path: VSI结果文件路径

        Returns:
            VSI结果字典

        Raises:
            RuntimeError: 加载失败
        """
        logger.debug(f"从MinIO加载VSI结果: {vsi_result_path}")

        local_path = Path(vsi_result_path)
        if local_path.exists():
            with local_path.open('r', encoding='utf-8') as file:
                vsi_result_dict = json.load(file)
            logger.debug('VSI result loaded from local path')
            return vsi_result_dict

        path_parts = vsi_result_path.split('/')
        response = None

        try:
            response = self.minio_client.get_object(path_parts[0], path_parts[1])
            json_data = response.read().decode('utf-8')
            vsi_result_dict = json.loads(json_data)
            logger.debug("VSI结果加载成功")
            return vsi_result_dict

        except Exception as e:
            logger.error(f"加载VSI结果失败: {e}", exc_info=True)
            raise RuntimeError(f"加载VSI结果失败: {e}")

        finally:
            if response is not None:
                response.close()
                response.release_conn()

    def calculateVSI(
        self,
        jobName: Annotated[str, Field(description="仿真任务的名称")],
        voltageMeasureK: Annotated[int, Field(description="电压测量通道的键")],
        dQMeasureK: Annotated[int, Field(description="无功功率测量通道的键")],
        busLabels: Annotated[list, Field(description="母线标签列表,如果为None，表示所有母线")] = None,
        result: Annotated[object, Field(description="仿真结果对象,如果为None，则使用self.runner.result")] = None,
        busNum: Annotated[int, Field(description="母线数量,如果为None，将根据仿真结束时间计算")] = None,
        Ts: Annotated[float, Field(description="仿真开始时间,默认为8")] = 8,
        dT: Annotated[float, Field(description="每个母线测试所占用的仿真时长,默认为1.5")] = 1.5,
        ddT: Annotated[float, Field(description="无功注入持续时间,默认为0.5")] = 0.5
    )-> Dict[str, Any]:
        """
        计算电压敏感度指标（VSI）

        Returns:
            包含 VSIi（每个母线的平均 VSI）和 VSIij（每个母线对其他所有母线的 VSI）的字典
        """
        logger.info(f"开始计算电压敏感度指标VSI - 任务: {jobName}")

        if not busLabels:
            busLabels = list(self.project.getComponentsByRid('model/CloudPSS/_newBus_3p').keys())

        logger.debug(f"母线数量: {len(busLabels)}, 电压通道: {voltageMeasureK}, 无功通道: {dQMeasureK}")

        voltageMeasureK = int(voltageMeasureK)
        dQMeasureK = int(dQMeasureK)

        job = self.project.getModelJob(jobName)[0]
        step_time = float(job['args']['step_time'])

        if result is None:
            result = self.runner.result
        
        if isinstance(result, str):
            result = self._fetch_result_by_id(result)

        Vresults = result.getPlot(voltageMeasureK)['data']['traces']
        logger.debug(f"获取到 {len(Vresults)} 个电压测量通道")

        if busNum is None:
            busNum = int((float(job['args']['end_time']) - Ts) / dT)
        else:
            busNum = int(busNum)
        logger.debug(f"计算母线数量: {busNum}")

        Qresults = result.getPlot(dQMeasureK)['data']['traces']
        logger.debug(f"获取到 {len(Qresults)} 个无功功率测量通道")

        # 构建无功功率通道映射
        QChannelNames = [
            self.project.getComponentByKey(i).pins['0']
            for i in self.project.getModelJob(jobName)[0]['args']['output_channels'][dQMeasureK]['4']
        ]
        QMap1 = [
            int(re.search(r'#SA_VSI_DQ_(.*?)$', QChannelNames[i]).group(1))
            for i in range(busNum)
        ]
        QMap = [QMap1.index(i) for i in range(busNum)]

        VSIij = []
        VSIi = []

        # 计算初始电压
        ts = float(job['args']['end_time']) - dT + ddT
        te = float(job['args']['end_time'])
        V0 = []

        for k in range(len(Vresults)):
            vx = Vresults[k]['x']
            vy = Vresults[k]['y']

            # 处理无效数据
            if vy[0] is None:
                vy = [0.0 for _ in range(len(vy))]

            msV = self.getXInterval(vx, ts)
            meV = self.getXInterval(vx, te)
            Vaverage = _calculate_voltage_average(vy, msV, meV)
            V0.append(Vaverage)

        Mnames = result.getPlotChannelNames(voltageMeasureK)

        # 对每个母线计算VSI
        for n in range(busNum):
            ts = Ts + dT * n
            te = Ts + dT * n + ddT
            ts0 = Ts + dT * n - ddT
            te0 = Ts + dT * n

            Qx = Qresults[QMap[n]]['x']
            Qy = Qresults[QMap[n]]['y']

            msQ = self.getXInterval(Qx, ts)
            meQ = self.getXInterval(Qx, te)

            Qaverage = Qy[meQ - 1]

            V1 = []

            for k in range(len(Vresults)):
                vx = Vresults[k]['x']
                vy = Vresults[k]['y']

                # 处理无效数据
                if vy[0] is None:
                    vy = [0.0 for _ in range(len(vy))]

                msV = self.getXInterval(vx, ts)
                meV = self.getXInterval(vx, te)
                msV0 = self.getXInterval(vx, ts0)
                meV0 = self.getXInterval(vx, te0)

                V_before = _calculate_voltage_average(vy, msV0, meV0)
                V_after = _calculate_voltage_average(vy, msV, meV)

                Vtemp = (V_before - V_after) / Qaverage if Qaverage != 0 else 0
                V1.append(Vtemp)

            VSIij.append(V1)
            VSIi.append(sum(V1) / len(V1) if V1 else 0)

        # 构建结果字典
        VSIiDict = {busLabels[i]: VSIi[i] for i in range(len(busLabels))}
        VSIijDict = {
            busLabels[i]: {
                Mnames[j]: VSIij[i][j] for j in range(len(Mnames))
            }
            for i in range(len(busLabels))
        }
        VSIresultDict = {'VSIi': VSIiDict, 'VSIij': VSIijDict}

        logger.info(f"VSI计算完成 - 母线数量: {len(busLabels)}")

        # 保存结果到MinIO
        projectKey = self.project.rid.split('/')[-1]
        bucket_name = _safe_get_env('MINIO_BUCKET_NAME') if self.save_to_minio else None

        base_path = f'{projectKey}/VSIResult'
        vsi_result_path, now = _generate_timestamp_path(base_path, 'VSIresultDict', 'json')

        logger.debug(f"准备上传VSI结果到MinIO - 项目: {projectKey}")
        VSIresult_path = None
        if self.save_to_minio:
            VSIresult_path = upload_json_to_minio(
                VSIresultDict,
                self.minio_client,
                bucket_name,
                vsi_result_path
            )
        if self.save_to_local:
            local_path = upload_json_to_local(VSIresultDict, vsi_result_path)
        if not VSIresult_path:
            VSIresult_path = local_path
        logger.debug(f"VSI结果已保存到: {VSIresult_path}")

        # 绘制VSI折线图
        logger.debug("开始绘制VSI折线图")
        fig = go.Figure()
        k = 1

        VSIresult = self.runner.result
        ckeytemp = VSIresult.getPlotChannelNames(k)

        for pk in ckeytemp:
            channel_data = VSIresult.getPlotChannelData(k, pk)
            x = channel_data['x']
            y = channel_data['y']
            fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name=pk))

        waveform_base_path = f'{projectKey}/VSIResult/Waveform'
        png_path, _ = _generate_timestamp_path(waveform_base_path, 'VSI母线无功功率波形图', 'png')
        html_path, _ = _generate_timestamp_path(waveform_base_path, 'VSI母线无功功率波形图', 'html')

        current_path1 = None
        if self.save_to_minio:
            current_path1 = upload_plotly_to_minio(fig, self.minio_client, bucket_name, png_path)
        if self.save_to_local:
            local_path1 = upload_plotly_to_local(fig, png_path)
        if not current_path1:
            current_path1 = local_path1

        # minio_html_path1 = upload_plotly_html_to_minio(fig, self.minio_client, bucket_name, html_path)
        logger.debug(f"VSI母线无功功率波形图已保存到: {current_path1}")

        # 绘制VSI柱状图
        logger.debug("开始绘制VSI柱状图")

        busNames = list(VSIresultDict["VSIi"].keys())
        busVSIis = [VSIresultDict["VSIi"][i] for i in busNames]

        trace = go.Bar(x=busNames, y=busVSIis)
        fig = go.Figure(data=trace, layout=go.Layout(title='VSIi'))

        bar_png_path, _ = _generate_timestamp_path(waveform_base_path, 'VSI柱状图', 'png')
        bar_html_path, _ = _generate_timestamp_path(waveform_base_path, 'VSI柱状图', 'html')

        current_path2 = None
        if self.save_to_minio:
            current_path2 = upload_plotly_to_minio(fig, self.minio_client, bucket_name, bar_png_path)
        # minio_html_path2 = upload_plotly_html_to_minio(fig, self.minio_client, bucket_name, bar_html_path)
        if self.save_to_local:
            local_path2 = upload_plotly_to_local(fig, bar_png_path)
        if not current_path2:
            current_path2 = local_path2
        logger.debug(f"VSI柱状图已保存到: {current_path2}")

        logger.info("VSI计算及图表生成全部完成")
        return {
            "VSIresultDict": VSIresultDict['VSIi'],
            "VSI计算结果文件保存位置": VSIresult_path,
            "母线无功功率波形图": current_path1,
            "VSI柱状图": current_path2
        }

    def addVSIMeasure(
        self,
        jobName: Annotated[str, Field(description="仿真任务的名称")],
        VSIQkeys: Annotated[list, Field(description="VSI 无功源组件的键列表")],
        VMin: Annotated[float, Field(description="筛选电压量测母线的最小电压,默认为0.6")] = 0.6,
        VMax: Annotated[float, Field(description="筛选电压量测母线的最大电压,默认为300")] = 300,
        NameSet: Annotated[set, Field(description="筛选电压量测母线的名称集合")] = None,
        NameKeys: Annotated[list, Field(description="筛选电压量测母线的名称关键字列表")] = None,
        freq: Annotated[float, Field(description="输出通道的测量频率,默认为100")] = 100,
        Nbus: Annotated[int, Field(description="要添加 VSI 测量功能的母线数量")] = None,
        dT: Annotated[float, Field(description="每个母线测试所占用的仿真时长,默认为1.5")] = 1.5,
        Ts: Annotated[float, Field(description="仿真开始时间,默认为8")] = 8
    ) -> Dict[str, int]:
        """
        在仿真 Job 中添加 VSI 相关的量测，包括电压量测和无功功率量测

        Returns:
            包含电压量测的输出通道索引和无功量测的输出通道索引的字典
        """
        logger.info(f"开始添加VSI测量 - 任务: {jobName}, 无功源数量: {len(VSIQkeys)}")

        try:
            job = self.project.getModelJob(jobName)[0]

            Nbus = len(VSIQkeys)
            logger.debug(f"母线数量: {Nbus}, 测量频率: {freq}Hz")

            screenedBus = self.addVoltageMeasures(
                jobName, VMin, VMax, NameSet, NameKeys, freq,
                PlotName='VSI_节点电压量测'
            )
            voltageMeasureK = len(job['args']['output_channels']) - 1
            logger.debug(f"电压量测通道索引: {voltageMeasureK}")

            job['args']['end_time'] = Nbus * dT + Ts
            logger.debug(f"仿真结束时间设置为: {job['args']['end_time']}s")

            self.addComponentOutputMeasures(
                jobName,
                'model/CloudPSS/_newShuntLC_3p',
                'Q',
                [],
                compList=VSIQkeys,
                dim=1,
                plotName='VSI_动态注入无功量测',
                freq=freq
            )

            dQMeasureK = voltageMeasureK + 1
            logger.debug(f"无功量测通道索引: {dQMeasureK}")

            logger.info(f"VSI测量添加完成 - 电压通道: {voltageMeasureK}, 无功通道: {dQMeasureK}")
            return {"voltageMeasureK": voltageMeasureK, "dQMeasureK": dQMeasureK}

        except Exception as e:
            logger.error(f"添加VSI测量失败: {e}", exc_info=True)
            raise

    def addVSIQSource(
        self,
        V: Annotated[float, Field(description="动态注入无功源的基准电压（kV）,默认为220")] = 220,
        S: Annotated[float, Field(description="动态注入无功源的基准无功（MVar）,默认为100")] = 100,
        Ts: Annotated[float, Field(description="仿真开始时间,默认为8")] = 8,
        dT: Annotated[float, Field(description="对每个母线测试时所占用的仿真时长（s）,默认为1.5")] = 1.5,
        ddT: Annotated[float, Field(description="无功注入持续时间,默认为0.5")] = 0.5,
        busKeys: Annotated[list, Field(description="需要添加无功源的母线键列表,如果为None，表示为所有的母线添加无功源")] = None
    ) -> Dict[str, List[str]]:
        """
        为电压敏感度分析添加动态注入无功源（shuntLC 组件和断路器）

        Returns:
            VSI 无功源的组件 ID 列表字典
        """
        logger.info(f"开始添加VSI动态无功源 - 基准电压: {V}kV, 基准无功: {S}MVar")

        VSIQKeys = []

        if busKeys is None:
            busKeys = list(self.project.getComponentsByRid('model/CloudPSS/_newBus_3p').keys())

        logger.info(f"将为 {len(busKeys)} 个母线添加动态无功源")

        try:
            for k in range(len(busKeys)):
                busK = busKeys[k]
                logger.debug(f"处理母线 {k+1}/{len(busKeys)}: {busK}")

                # 添加shuntLC
                tempID = f'SA_newShuntLC_3p_{k}'
                nameTemp = f'{self.compNames["_newShuntLC_3p"]}{k}'

                bus_component = self.project.getComponentByKey(busK)
                bus_voltage = float(bus_component.args['V']) * float(bus_component.args['VBase'])

                argsTemp = {
                    'Name': nameTemp,
                    'Dim': '3',
                    'v': str(bus_voltage),
                    's': str(-S),
                    "Q": f'#SA_VSI_DQ_{k}'
                }
                pinsTemp = {"0": f'SA_VSI_C_{k}'}

                id1, label = self.addCompInCanvas(
                    self.compLib['_newShuntLC_3p'],
                    key=tempID,
                    canvas=self.cDynQid,
                    args=argsTemp,
                    pins=pinsTemp,
                    label=nameTemp,
                    MaxX=500
                )
                VSIQKeys.append(id1)
                logger.debug(f"添加无功源组件: {nameTemp}, ID: {id1}")

                # 添加断路器
                tempID = f'SA_VSI_Breaker_{k}'
                nameTemp = f'SA_VSI分析_断路器_{k}'
                ctrlSigName = f'@SA_VSI分析_断路器_{k}'

                argsTemp = {
                    'Name': nameTemp,
                    'ctrlsignal': ctrlSigName,
                    'Init': Constants.DEFAULT_BREAKER_INIT_STATE
                }

                pinName = self.project.getComponentByKey(busK).pins['0']
                pinsTemp = {"0": pinName, "1": f'SA_VSI_C_{k}'}

                id1, label = self.addCompInCanvas(
                    self.compLib['_newBreaker_3p'],
                    key=tempID,
                    canvas=self.cDynQid,
                    args=argsTemp,
                    pins=pinsTemp,
                    label=nameTemp,
                    MaxX=500
                )
                logger.debug(f"添加断路器: {nameTemp}")

                # 添加开关信号源
                nameTemp = 'SA_VSI分析_断路器_信号'
                argsTemp = {
                    'Name': nameTemp,
                    'INIT': Constants.DEFAULT_BREAKER_INIT_STATE,
                    'Drop': Constants.DEFAULT_BREAKER_DROP_STATE,
                    'T1': str(Ts + k * dT),
                    'T2': str(Ts + k * dT + ddT)
                }

                ids, labes = self.addCompInCanvas(
                    self.compLib['_newDropGen'],
                    key='SA_VSI_Breaker_Sig',
                    canvas=self.cDynQid,
                    args=argsTemp,
                    pins={'0': ctrlSigName},
                    label=nameTemp,
                    MaxX=500
                )

            self.newLinePos(self.cDynQid)
            logger.info(f"成功添加 {len(VSIQKeys)} 个VSI动态无功源")
            return {'VSIQkeys': VSIQKeys}

        except Exception as e:
            logger.error(f"添加VSI动态无功源失败: {e}", exc_info=True)
            raise

    def addSVC(
        self,
        busKey: Annotated[str, Field(description="SVC 将要连接的母线键")],
        S: Annotated[float, Field(description="SVC 的额定视在功率（MVar）,默认为1")] = 1,
        Ts: Annotated[float, Field(description="SVC 启用时间（s）,默认为4")] = 4,
        Te: Annotated[float, Field(description="SVC 禁用时间（s）,默认为999")] = 999
    ) -> Dict[str, str]:
        """
        添加静态无功补偿器（SVC）到指定母线

        Returns:
            添加的 SVC 相关组件（shuntLC、断路器、信号发生器）的 ID 字典
        """
        logger.info(f"开始添加SVC - 母线: {busKey}, 容量: {S}MVar, 启用时间: {Ts}s, 禁用时间: {Te}s")

        try:
            bus_component = self.project.getComponentByKey(busKey)
            V = float(bus_component.args['VBase'])
            busPin = bus_component.pins['0']
            busName = bus_component.label
            switchPin = f'SVC_Switch_{busName}'

            logger.debug(f"母线名称: {busName}, 基准电压: {V}kV")

            # 添加shuntLC
            tempID = 'SA_SVC'
            nameTemp = f'SA_SVC{busName}'
            argsTemp = {
                'Name': nameTemp,
                'Dim': '3',
                'v': str(V),
                's': str(S)
            }
            pinsTemp = {"0": switchPin}

            id1, label = self.addCompInCanvas(
                self.compLib['_newShuntLC_3p'],
                key=tempID,
                canvas=self.cDynQid,
                args=argsTemp,
                pins=pinsTemp,
                label=nameTemp,
                MaxX=500
            )
            logger.debug(f"添加ShuntLC组件: {nameTemp}, ID: {id1}")

            self.newLinePos(self.cDynQid)

            # 添加开关
            tempID = 'SA_SVC_Breaker'
            nameTemp = f'SA_SVC_Breaker{busName}'
            ctrlSigName = f'@SVC_{busName}'
            argsTemp = {
                'Name': nameTemp,
                'ctrlsignal': ctrlSigName,
                'Init': Constants.DEFAULT_BREAKER_INIT_STATE
            }
            pinsTemp = {"0": busPin, "1": switchPin}

            id2, label = self.addCompInCanvas(
                self.compLib['_newBreaker_3p'],
                key=tempID,
                canvas=self.cDynQid,
                args=argsTemp,
                pins=pinsTemp,
                label=nameTemp,
                MaxX=500
            )
            logger.debug(f"添加断路器组件: {nameTemp}, ID: {id2}")

            # 添加开关信号源
            nameTemp = 'SA_VSI分析_断路器_信号'
            argsTemp = {
                'Name': nameTemp,
                'INIT': Constants.DEFAULT_BREAKER_INIT_STATE,
                'Drop': Constants.DEFAULT_BREAKER_DROP_STATE,
                'T1': str(Ts),
                'T2': str(Te)
            }
            ids, labes = self.addCompInCanvas(
                self.compLib['_newDropGen'],
                key='SA_SVC_Breaker_Sig',
                canvas=self.cDynQid,
                args=argsTemp,
                pins={'0': ctrlSigName},
                label=nameTemp,
                MaxX=500
            )
            logger.debug(f"添加信号发生器: {nameTemp}, IDs: {ids}")

            self.newLinePos(self.cDynQid)

            logger.info(f"SVC添加完成 - ShuntLC: {id1}, 断路器: {id2}")
            return {"id1": id1, "id2": id2, "ids": ids}

        except Exception as e:
            logger.error(f"添加SVC失败: {e}", exc_info=True)
            raise

    def batchAddSVC(
        self,
        busKeys: Annotated[List[str], Field(description="母线key列表")],
        pfresultID: Annotated[str, Field(description="潮流计算结果ID")],
        Q: Annotated[list[float], Field(description="每个母线SVC的初始容量，默认10")] = None
    ) -> Dict[str, Any]:
        """
        批量添加静止无功补偿器元件到指定母线

        Returns:
            SVC元件id列表及容量字典
        """
        logger.info(f"开始批量添加SVC - 母线数量: {len(busKeys)}, 潮流结果ID: {pfresultID}")

        try:
            if Q is None:
                Q = [Constants.DEFAULT_SVC_CAPACITY_MVAR for _ in range(len(busKeys))]
                logger.debug(f"使用默认容量: {Constants.DEFAULT_SVC_CAPACITY_MVAR}MVar")
            elif len(Q) != len(busKeys):
                error_msg = "busKeys 与 Q 的长度不一致，请确认每个母线对应一个初始容量"
                logger.error(error_msg)
                raise ValueError(error_msg)

            logger.debug(f"容量列表: {Q}")

            # 获取潮流结果
            pfresult = self._fetch_result_by_id(pfresultID)

            Syncids = []
            for bPtr in range(len(busKeys)):
                logger.debug(f"添加SVC {bPtr+1}/{len(busKeys)} - 母线: {busKeys[bPtr]}, 容量: {Q[bPtr]}MVar")
                try:
                    ids = self.addSyncComp(
                        busKeys[bPtr],
                        pfresult,
                        syncArgs={"Smva": str(Q[bPtr])}
                    )
                    Syncids.append(ids["Syncid1"])
                except Exception as e:
                    error_msg = f"在母线 {busKeys[bPtr]} 添加SVC失败: {e}"
                    logger.error(error_msg)
                    raise RuntimeError(error_msg)

            logger.info(f"成功批量添加 {len(Syncids)} 个SVC")
            return {"Syncids": Syncids, "Q": Q}

        except Exception as e:
            error_msg = f"批量添加静止无功补偿器失败: {str(e)}"
            logger.error(error_msg, exc_info=True)
            raise

    def addPCSComp(
        self,
        busKey: Annotated[str, Field(description="PCS 将要连接的母线键")],
        S: Annotated[float, Field(description="PCS 的额定功率（MVar）,默认为10")] = 10,
        PCSArgs: Annotated[dict, Field(description="PCS 组件的详细参数字典，用于覆盖默认参数")] = None
    ) -> Dict[str, List[str]]:
        """
        添加 PCS (Power Conversion System) 组件到指定母线

        Returns:
            添加的 PCS 组件的 ID 列表字典
        """
        logger.info(f"开始添加PCS组件 - 母线: {busKey}, 额定功率: {S}MVar")

        try:
            bus_component = self.project.getComponentByKey(busKey)
            V = float(bus_component.args['VBase']) * float(bus_component.args['V'])
            busPin = bus_component.pins['0']
            busName = bus_component.label

            logger.debug(f"母线名称: {busName}, 电压: {V}kV")

            pinsTemp = {
                "AC": busPin,
                "P": f"{busPin}.SA_PCS_P",
                "Q": f"{busPin}.SA_PCS_Q"
            }

            tempID = 'SA_HW_PCS'
            nameTemp = self.compNames['HW_PCS_TEST_Mask']

            argsTemp = copy.deepcopy(self.compLib['HW_PCS_TEST_Mask'])
            if PCSArgs is not None:
                argsTemp.update(PCSArgs)
                logger.debug(f"使用自定义PCS参数: {PCSArgs}")

            argsTemp['Num'] = str(S / Constants.DEFAULT_PCS_UNIT_CAPACITY_MVAR)
            argsTemp['Vpcc'] = str(V)
            logger.debug(f"PCS单元数量: {argsTemp['Num']}, PCC电压: {argsTemp['Vpcc']}kV")

            ids, labes = self.addCompInCanvas(
                self.compLib['HW_PCS_TEST_Mask'],
                key=tempID,
                canvas=self.cDynQid,
                args=argsTemp,
                pins=pinsTemp,
                label=nameTemp,
                MaxX=500
            )
            logger.debug(f"添加PCS组件: {nameTemp}, IDs: {ids}")

            self.newLinePos(self.cDynQid)

            logger.info(f"PCS组件添加完成 - IDs: {ids}")
            return {"ids": ids}

        except Exception as e:
            logger.error(f"添加PCS组件失败: {e}", exc_info=True)
            raise

    def addSyncComp(
        self,
        busKey: Annotated[str, Field(description="调相机将要连接的母线键")],
        pfResult: Annotated[object, Field(description="潮流计算结果对象，用于获取母线的电压幅值和相角")],
        syncArgs: Annotated[dict, Field(description="同步发电机组件的详细参数字典")] = None,
        transArgs: Annotated[dict, Field(description="变压器组件的详细参数字典,例如 `{\"Smva\": \"额定容量\",\"X1\": \"正序漏电抗\",\"Rl\": \"正序漏电阻\"}`")] = None,
        busArgs: Annotated[dict, Field(description="新增母线组件的详细参数字典")] = None,
        AVRComp: Annotated[dict, Field(description="AVR 组件的定义字典,如果为None，使用默认的 PSASP 11-12 型 AVR")] = None,
        AVRArgs: Annotated[dict, Field(description="AVR 组件的详细参数字典")] = None
    ) -> Dict[str, str]:
        """
        在指定母线处添加同步调相机及其相关组件（母线、变压器、AVR、增益模块）

        Returns:
            新增所有组件的 ID 字典
        """
        logger.info(f"开始添加同步调相机 - 母线键: {busKey}")

        try:
            # 获取潮流计算结果
            pfBusResult = pfResult.getBuses()
            pfBusIndex = pfBusResult[0]['data']['columns'][0]['data'].index(busKey)
            vm = pfBusResult[0]['data']['columns'][2]['data'][pfBusIndex]
            va = pfBusResult[0]['data']['columns'][3]['data'][pfBusIndex]
            VB = float(self.project.getComponentByKey(busKey).args['VBase'])

            logger.debug(f"潮流计算结果 - 电压幅值: {vm}, 电压相角: {va}, 基准电压: {VB}kV")

            # 处理同步电机
            tempID = 'SA_Sync'
            nameTemp = self.compNames['SyncGeneratorRouter']

            if tempID not in self.compCount.keys():
                self.compCount[tempID] = 0
            count = self.compCount[tempID] + 1
            nameCount = f"{nameTemp}_{count}"
            syncName = nameCount

            logger.debug(f"创建同步调相机: {syncName}")

            # 添加L2N步进信号
            argsTemp = {
                'Name': f'{syncName}.L2N',
                'V0': Constants.CONSTANT_VALUE_ZERO,
                'V1': Constants.CONSTANT_VALUE_ONE,
                'Time': '2'
            }
            self.addCompInCanvas(
                self.compLib['_newStepGen'],
                key=f'{tempID}_L2N',
                canvas=self.cSyncCid,
                args=argsTemp,
                pins={'0': f'@{syncName}.L2N'},
                label=f'{syncName}.L2N'
            )

            # 添加S2M步进信号
            argsTemp = {
                'Name': f'{syncName}.S2M',
                'V0': Constants.CONSTANT_VALUE_ZERO,
                'V1': Constants.CONSTANT_VALUE_ONE,
                'Time': Constants.CONSTANT_VALUE_ONE
            }
            self.addCompInCanvas(
                self.compLib['_newStepGen'],
                key=f'{tempID}_S2M',
                canvas=self.cSyncCid,
                args=argsTemp,
                pins={'0': f'@{syncName}.S2M'},
                label=f'{syncName}.S2M'
            )

            # 添加同步发电机
            argsTemp = {
                'Name': nameTemp,
                'pf_P': '0',
                'pf_Q': '0',
                'pf_V': str(vm),
                'pf_Theta': str(va),
                "V_mag": str(vm),
                "V_ph": str(va),
                "AP": "0",
                "RP": "0",
                "s2m_o": "",
                "l2n_o": "",
                "Tm0_o": "",
                "wr_o": "",
                "theta_o": "",
                "loadangle_o": "",
                "loadangle_so": "",
                "IT_o": "",
                "PT_o": "",
                "QT_o": "",
                "IT_inst": "",
                "VT_o": f'#{syncName}.VT',
                "Ef0_o": f'#{syncName}.Ef0',
                'StartupType': '4',
                's2m': f'@{syncName}.S2M',
                'l2n': f'@{syncName}.L2N',
                'BusType': '0'
            }

            if syncArgs is not None:
                argsTemp.update(syncArgs)

            pinsTemp = {
                "0": syncName,
                "1": "",
                "2": "SSSCA_Const-0",
                "3": f"{syncName}.Te",
                "4": f"{syncName}.Ef",
                "5": f"{syncName}.If"
            }

            Syncid1, label = self.addCompInCanvas(
                self.compLib['SyncGeneratorRouter'],
                key=tempID,
                canvas=self.cSyncCid,
                args=argsTemp,
                pins=pinsTemp,
                label=syncName,
                MaxX=500
            )
            logger.debug(f"同步发电机组件ID: {Syncid1}")

            # 获取同步机电压基准
            sync_component = self.project.getComponentByKey(Syncid1)
            v_value = sync_component.args['V']
            VBSync = float(v_value['source'] if isinstance(v_value, dict) else v_value) * math.sqrt(3)

            # 处理母线
            tempID = 'SA_Sync_Bus'
            nameTemp = self.compNames['_newBus_3p']
            argsTemp = {
                'Name': nameTemp,
                'Freq': '50',
                'VBase': str(VBSync),
                'V': str(vm),
                'Theta': str(va),
                "Vabc": "",
                "Vrms": ""
            }

            if busArgs is not None:
                argsTemp.update(busArgs)

            pinsTemp = {"0": syncName}
            Busid1, label = self.addCompInCanvas(
                self.compLib['_newBus_3p'],
                key=tempID,
                canvas=self.cSyncCid,
                args=argsTemp,
                pins=pinsTemp,
                label=f"{nameTemp}_{count}",
                MaxX=500
            )
            logger.debug(f"新增母线ID: {Busid1}")

            # 处理变压器
            tempID = 'SA_Transformer_3p2w'
            nameTemp = self.compNames['_newTransformer_3p2w']
            argsTemp = {
                'Name': nameTemp,
                'V1': str(VBSync),
                'V2': str(VB),
                'Xl': Constants.DEFAULT_TRANSFORMER_XL,
                'Rl': Constants.DEFAULT_TRANSFORMER_RL,
                'Tmva': Constants.DEFAULT_TRANSFORMER_CAPACITY
            }

            if transArgs is not None:
                argsTemp.update(transArgs)

            busName = self.project.getComponentByKey(busKey).pins['0']
            pinsTemp = {"0": syncName, "1": busName}
            Transid1, label = self.addCompInCanvas(
                self.compLib['_newTransformer_3p2w'],
                key=tempID,
                canvas=self.cSyncCid,
                args=argsTemp,
                pins=pinsTemp,
                label=f"{nameTemp}_{count}",
                MaxX=500
            )
            logger.debug(f"变压器ID: {Transid1}")

            # 处理AVR
            tempID = 'SA_PSASP_AVR_11to12'
            if AVRComp is None:
                AVRComp = self.compLib['_PSASP_AVR_11to12']
                nameTemp = self.compNames['_PSASP_AVR_11to12']
                pinsTemp = {
                    "0": f"{syncName}.Vref",
                    "1": "SSSCA_Const-0",
                    "2": f'#{syncName}.VT',
                    "3": f'#{syncName}.Ef0',
                    "4": f"{syncName}.If",
                    "5": f'@{syncName}.S2M',
                    "6": f"{syncName}.Vref0",
                    "7": f"{syncName}.Ef"
                }
            else:
                definition = AVRComp["definition"]
                nameTemp = definition.split('/')[-1]

            argsTemp = {}
            if AVRArgs is not None:
                argsTemp.update(AVRArgs)

            AVRid1, label = self.addCompInCanvas(
                AVRComp,
                key=tempID,
                canvas=self.cSyncCid,
                args=argsTemp,
                pins=pinsTemp,
                label=nameTemp,
                MaxX=500
            )
            logger.debug(f"AVR组件ID: {AVRid1}")

            # 处理newGain
            tempID = 'SA_newGain'
            nameTemp = self.compNames['_newGain']
            argsTemp = {'G': Constants.DEFAULT_GAIN_VALUE}
            pinsTemp = {
                "0": f"{syncName}.Vref0",
                "1": f"{syncName}.Vref"
            }
            Gainid1, label = self.addCompInCanvas(
                self.compLib['_newGain'],
                key=tempID,
                canvas=self.cSyncCid,
                args=argsTemp,
                pins=pinsTemp,
                label=nameTemp,
                MaxX=500
            )
            logger.debug(f"增益模块ID: {Gainid1}")

            self.newLinePos(self.cSyncCid)

            logger.info(f"成功添加同步调相机 - 同步机: {Syncid1}, 母线: {Busid1}, 变压器: {Transid1}")
            return {
                "Syncid1": Syncid1,
                "Busid1": Busid1,
                "Transid1": Transid1,
                "AVRid1": AVRid1,
                "Gainid1": Gainid1
            }

        except Exception as e:
            logger.error(f"添加同步调相机失败: {e}", exc_info=True)
            raise

    def batchAddSyncComp(
        self,
        busKeys: Annotated[List[str], Field(description="母线key列表")],
        pfresultID: Annotated[str, Field(description="潮流计算结果ID")],
        Q: Annotated[Optional[List[float]], Field(description="每个母线调相机的初始容量")] = None
    ) -> Dict[str, Any]:
        """
        批量添加同步电压控制器元件到指定母线

        Returns:
            调相机和变压器id列表及相关信息字典
        """
        logger.info(f"开始批量添加同步调相机 - 母线数量: {len(busKeys)}")

        try:
            if Q is None:
                Q = [Constants.DEFAULT_SVC_CAPACITY_MVAR for _ in range(len(busKeys))]
                logger.debug(f"使用默认容量: {Constants.DEFAULT_SVC_CAPACITY_MVAR}MVar")
            elif len(Q) != len(busKeys):
                error_msg = "busKeys 与 Q 的长度不一致，请确认每个母线对应一个初始容量"
                logger.error(error_msg)
                raise ValueError(error_msg)

            Syncids = []  # 调相机id列表
            Tranids = []  # 变压器id列表

            # 获取潮流结果
            pfresult = self._fetch_result_by_id(pfresultID)

            for bPtr in range(len(busKeys)):
                # 根据索引设置不同的AVR参数
                K = Constants.FIRST_BUS_AVR_K if bPtr == 0 else Constants.DEFAULT_AVR_K
                KA = Constants.FIRST_BUS_AVR_KA if bPtr == 0 else Constants.DEFAULT_AVR_KA

                logger.debug(f"添加调相机 {bPtr+1}/{len(busKeys)} - 母线: {busKeys[bPtr]}, "
                           f"容量: {Q[bPtr]}MVar, K: {K}, KA: {KA}")

                try:
                    ids = self.addSyncComp(
                        busKeys[bPtr],
                        pfresult,
                        syncArgs={"Smva": str(Q[bPtr])},
                        AVRArgs={"K": str(K), "KA": str(KA)}
                    )
                    Syncids.append(ids["Syncid1"])
                    Tranids.append(ids["Transid1"])
                except Exception as e:
                    error_msg = f"在母线 {busKeys[bPtr]} 添加调相机失败: {e}"
                    logger.error(error_msg)
                    raise RuntimeError(error_msg)

            try:
                nameTemp = self.compLib['SyncGeneratorRouter']
                definition = nameTemp['definition']
            except KeyError:
                error_msg = "无法从 compLib 中获取 'SyncGeneratorRouter' 或其定义字段"
                logger.error(error_msg)
                raise KeyError(error_msg)

            logger.info(f"成功批量添加 {len(Syncids)} 个同步调相机")

            return {
                "Syncids": Syncids,
                "Tranids": Tranids,
                "compRID": definition,
                "Q": Q,
                '调相机元件各量测信号对应的key': {
                    "s2m_o": "电压源切换信号",
                    "l2n_o": "转子解锁信号",
                    "Ef0_o": "开路电势信号",
                    "Tm0_o": "机械转矩信号",
                    "wr_o": "转子转速信号",
                    "theta_o": "转子角度信号",
                    "loadangle_o": "Q轴与电压夹角",
                    "loadangle_so": "Q轴与同步角夹角",
                    "VT_o": "电压有效值信号",
                    "IT_o": "电流有效值信号",
                    "PT_o": "有功功率信号",
                    "QT_o": "无功功率信号",
                    "IT_inst": "三相电流信号"
                }
            }

        except Exception as e:
            error_msg = f"批量添加同步电压控制器失败: {e}"
            logger.error(error_msg, exc_info=True)
            raise

    def iterativeSolutionQ(
        self,
        jobName: Annotated[str, Field(description="仿真任务名称")],
        configName: Annotated[str, Field(description="仿真配置名称")],
        VSIresult_path: Annotated[str, Field(description="VSI计算结果文件路径")],
        Syncids: Annotated[List[str], Field(description="调相机元件的id列表")],
        Tranids: Annotated[List[str], Field(description="变压器元件的id列表")],
        Q: Annotated[List[float], Field(description="每个母线调相机的初始容量")],
        Speed: Annotated[float, Field(description="迭代加速比")] = Constants.DEFAULT_ITERATION_SPEED_RATIO,
        judgement: Annotated[Optional[List[List[float]]], Field(description="电压裕度判断条件")] = None
    ) -> Dict[str, Any]:
        """
        迭代求解调相机容量，调整容量以满足电压裕度要求

        Returns:
            调相机容量信息、调整量及任务ID列表字典
        """
        logger.info(f"开始迭代求解调相机容量 - 初始容量: {Q}, 加速比: {Speed}")

        if judgement is None:
            judgement = Constants.DEFAULT_VOLTAGE_MARGIN_CRITERIA

        # 加载VSI结果
        VSIresultDict = self._load_vsi_result_from_minio(VSIresult_path)

        VSIi = VSIresultDict['VSIi']
        busLabels = list(VSIi.keys())
        VSIij = VSIresultDict['VSIij']

        Qhistory = {}
        QDict = {busLabels[i]: Q[i] for i in range(len(busLabels))}
        Qhistory[0] = QDict
        taskIDs = []

        ValidNum = None

        logger.info(f"开始迭代优化，最多{Constants.MAX_ITERATION_COUNT}次迭代，母线数量: {len(busLabels)}")

        for Iter in range(Constants.MAX_ITERATION_COUNT):
            logger.info(f"========== 迭代 {Iter+1}/{Constants.MAX_ITERATION_COUNT} ==========")

            try:
                self.runProject(jobName, configName)
                taskIDs.append(self.runner.id)
                SSresult = self.runner.result
                logger.info(f'仿真完成 - 任务ID: {self.runner.id}')
            except Exception as e:
                logger.error(f"仿真运行失败: {e}", exc_info=True)
                break

            try:
                DVResult = self.calculateDV(
                    jobName,
                    0,
                    result=SSresult,
                    Ts=Constants.DEFAULT_SIM_FAULT_TIME,
                    dT0=Constants.DEFAULT_VOLTAGE_AVG_WINDOW,
                    judge=judgement,
                    VminR=Constants.STABLE_VOLTAGE_MIN_RECOVERY_RATIO,
                    VmaxR=Constants.STABLE_VOLTAGE_MAX_RECOVERY_RATIO
                )
                dVUj = DVResult['电压上限裕度']
                dVLj = DVResult['电压下限裕度']
                ValidNumI = DVResult['有效通道索引']

                if Iter == 0:
                    ValidNum = ValidNumI

                upper_violations = sum(1 for v in dVUj if v < 0)
                lower_violations = sum(1 for v in dVLj if v < 0)
                logger.info(f"电压裕度计算完成 - 上限违规: {upper_violations}, 下限违规: {lower_violations}")

            except Exception as e:
                logger.error(f"电压裕度计算失败: {e}", exc_info=True)
                break

            # 线性规划优化
            channels = SSresult.getPlotChannelNames(0)

            SSNames = busLabels
            c = [1.0 for _ in range(len(SSNames))]
            A = []
            b = []
            bounds = [
                (-Q[i] + Constants.MIN_CAPACITY_OFFSET, -Q[i] + Constants.MAX_CAPACITY_LIMIT)
                for i in range(len(SSNames))
            ]

            for i in ValidNum:
                busName = channels[i]
                if busName not in VSIij[SSNames[0]].keys():
                    continue

                Ai = [-VSIij[k][busName] / Speed for k in SSNames]
                A.append(Ai)
                b.append(min(dVLj[i], dVUj[i]))

            if not A:
                logger.warning('No valid optimization constraints were generated; returning current capacities.')
                return {
                    '?????': str(Q),
                    '????????': '???????',
                    'TaskIDs': taskIDs
                }

            logger.debug(f"线性规划约束数量: {len(A)}, 变量数量: {len(c)}")

            try:
                res = optimize.linprog(c, A, b, bounds=bounds)
                Q = (np.array(Q) + res.x).tolist()

                # 更新组件容量
                for i in range(len(Q)):
                    self.project.getComponentByKey(Syncids[i]).args['Smva'] = str(Q[i])
                    self.project.getComponentByKey(Tranids[i]).args['Tmva'] = str(Q[i])

                adjustment_magnitude = max(abs(res.x))
                logger.info(f'迭代 {Iter+1} - 优化结果: {res.message}')
                logger.info(f'新容量: {[f"{q:.2f}" for q in Q]}')
                logger.info(f'调整量: {[f"{dx:.2f}" for dx in res.x.tolist()]}')
                logger.info(f'最大调整幅度: {adjustment_magnitude:.4f}MVar')

                QDict = {busLabels[i]: Q[i] for i in range(len(busLabels))}
                Qhistory[Iter + 1] = QDict

                # 检查收敛
                if adjustment_magnitude < Constants.ITERATION_CONVERGENCE_THRESHOLD:
                    logger.info(f'迭代已收敛（最大调整 < {Constants.ITERATION_CONVERGENCE_THRESHOLD}MVar），'
                              f'总迭代次数: {Iter+1}')
                    return {
                        "调相机容量": str(Q),
                        '调相机容量调整量': str(res.x.tolist()),
                        "TaskIDs": taskIDs
                    }

                voltage_upper_violations = [i for i in range(len(dVUj)) if dVUj[i] < 0]
                voltage_lower_violations = [i for i in range(len(dVLj)) if dVLj[i] < 0]
                logger.debug(f"电压上限违规通道索引: {voltage_upper_violations}")
                logger.debug(f"电压下限违规通道索引: {voltage_lower_violations}")

            except Exception as e:
                logger.error(f"优化求解或参数更新失败: {e}", exc_info=True)
                raise RuntimeError(f"设置元件容量失败: {e}")

        logger.warning(f"达到最大迭代次数({Constants.MAX_ITERATION_COUNT})但未收敛")
        return {
            "调相机容量": str(Q),
            '调相机容量调整量': "未收敛",
            "TaskIDs": taskIDs
        }


# ==================== 工具函数 ====================

def getCompLib(
    tk: str,
    apiURL: str,
    spr: str,
    compDefLib: Optional[Dict[str, str]] = None,
    name: Optional[str] = None
) -> Dict[str, Any]:
    """
    获取组件库

    Args:
        tk: Token
        apiURL: API URL
        spr: 项目标识
        compDefLib: 组件定义库
        name: 保存文件名

    Returns:
        组件库字典
    """
    logger.info(f"开始获取组件库 - 项目: {spr}")

    try:
        cloudpss.setToken(tk)
        os.environ['CLOUDPSS_API_URL'] = apiURL
        logger.debug(f"API URL设置为: {apiURL}")

        sproject = cloudpss.Model.fetch(spr)
        logger.debug("成功获取项目模型")

        compLib = {}
        if compDefLib is None:
            compDefLib = {
                'GND': 'model/CloudPSS/GND',
                '_newChannel': 'model/CloudPSS/_newChannel',
                '_newBreaker_3p': 'model/CloudPSS/_newBreaker_3p',
                '_newShuntLC_3p': 'model/CloudPSS/_newShuntLC_3p',
                'newCapacitorRouter': 'model/CloudPSS/newCapacitorRouter',
                '_newFaultResistor_3p': 'model/CloudPSS/_newFaultResistor_3p',
                'SyncGeneratorRouter': 'model/CloudPSS/SyncGeneratorRouter',
                '_newBus_3p': 'model/CloudPSS/_newBus_3p',
                '_PSASP_AVR_11to12': 'model/CloudPSS/_PSASP_AVR_11to12',
                '_newTransformer_3p2w': 'model/CloudPSS/_newTransformer_3p2w',
                '_newStepGen': 'model/CloudPSS/_newStepGen',
                '_newConstant': 'model/CloudPSS/_newConstant',
                '_newGain': 'model/CloudPSS/_newGain',
                '_newDropGen': 'model/CloudPSS/_newDropGen'
            }
            logger.debug(f"使用默认组件定义库，包含 {len(compDefLib)} 个组件定义")

        compDefLib_inv = {v: k for k, v in compDefLib.items()}

        component_count = 0
        for i in sproject.getAllComponents().keys():
            comp = sproject.getAllComponents()[i].toJSON()
            if 'diagram-component' in comp['shape']:
                compcp = copy.deepcopy(comp)
                compcp['style'] = {}
                if comp['definition'] not in compDefLib_inv.keys():
                    pattern = r'[^/]*/[^/]*/([^/]*)$'
                    zone = re.search(pattern, comp['definition'])
                    if zone:
                        compLib[zone.group(1)] = compcp
                else:
                    compLib[compDefLib_inv[comp['definition']]] = compcp
                component_count += 1

        logger.debug(f"处理了 {component_count} 个组件")

        if name is None:
            name = Constants.DEFAULT_COMP_LIB_FILE

        with open(name, "w", encoding='utf-8') as f:
            json.dump(compLib, f, indent=4)

        logger.info(f"组件库已保存到文件: {name}, 包含 {len(compLib)} 个组件")
        return compLib

    except Exception as e:
        logger.error(f"获取组件库失败: {e}", exc_info=True)
        raise


MODE_TEMPLATE = Template("""${model}:model(input:{ rid: "${rid}" }) {
                rid,
                name,
                description,
                tags,
                revision {
                    parameters
                    pins
                    documentation
                }
            }""")


def fetchCompData(rids: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    获取组件数据

    Args:
        rids: 组件RID列表

    Returns:
        组件数据字典
    """
    logger.info("开始获取组件数据")

    if rids is None:
        logger.error("rids参数不能为空")
        raise ValueError('rids must be specified')

    logger.debug(f"要获取的组件数量: {len(rids)}")

    try:
        models = []
        for i, rid in enumerate(rids, start=1):
            models.append(MODE_TEMPLATE.safe_substitute(model=f'model{i}', rid=rid))

        query = "query { %s }" % ' '.join(models)
        logger.debug(f"构建GraphQL查询，包含 {len(models)} 个模型")

        data = cloudpss.utils.graphql_request(query, {})

        logger.info(f"成功获取 {len(data['data'])} 个组件的数据")
        return data['data']

    except Exception as e:
        logger.error(f"获取组件数据失败: {e}", exc_info=True)
        raise


def genParaDict(
    zdmToken: str,
    internalapiurl: str,
    projName: str
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    生成参数字典

    Args:
        zdmToken: Token
        internalapiurl: 内部API URL
        projName: 项目名称

    Returns:
        (参数字典, 引脚字典)
    """
    logger.info(f"开始生成参数字典 - 项目: {projName}")

    try:
        ParaDict = {}
        PinDict = {}

        cloudpss.setToken(zdmToken)
        os.environ['CLOUDPSS_API_URL'] = internalapiurl
        logger.debug(f"API URL设置为: {internalapiurl}")

        prjtmp = cloudpss.Model.fetch(projName)
        logger.debug("成功获取项目模型")

        allcomp = prjtmp.getAllComponents()
        allcompList = []

        for cmp in allcomp.keys():
            cmpJSN = allcomp[cmp].toJSON()
            allcompList.append(cmpJSN['definition'])

        logger.debug(f"获取到 {len(allcompList)} 个组件定义")

        RawDataList = fetchCompData(allcompList)
        logger.debug(f"成功获取 {len(RawDataList)} 个组件的原始数据")

        for rawData in RawDataList.values():
            ParaDict[rawData['rid']] = {}
            ParaDict[rawData['rid']]['DiscriptName'] = rawData['name']
            PinDict[rawData['rid']] = {}

            param_count = 0
            for item0 in rawData['revision']['parameters']:
                for item1 in item0['items']:
                    ParaDict[rawData['rid']][item1['key']] = item1
                    param_count += 1

            pin_count = 0
            for item0 in rawData['revision']['pins']:
                PinDict[rawData['rid']][item0['key']] = item0
                pin_count += 1

            logger.debug(f"处理组件 {rawData['rid']} - 参数数量: {param_count}, 引脚数量: {pin_count}")

        logger.info(f"参数字典生成完成 - 组件数量: {len(ParaDict)}")
        return ParaDict, PinDict

    except Exception as e:
        logger.error(f"生成参数字典失败: {e}", exc_info=True)
        raise
