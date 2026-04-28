
import io
import sys
from typing import Union,Annotated
import time
import logging
import ast

from .CaseEditToolbox import CaseEditToolbox

from pydantic import Field


import math

import os
import random
import copy
from cloudpss.model.implements.component import Component

# 获取当前模块的 logger
logger = logging.getLogger(__name__)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


# 故障相关常量
FAULT_PERMANENT_END_TIME = int(os.getenv('PSAT_FAULT_PERMANENT_END_TIME', '99999'))  # 永久故障结束时间(秒)

# 组件位置偏移常量
FAULT_COMP_OFFSET_X = int(os.getenv('PSAT_FAULT_COMP_OFFSET_X', '10'))  # 故障组件X方向偏移
FAULT_COMP_OFFSET_Y = int(os.getenv('PSAT_FAULT_COMP_OFFSET_Y', '-10'))  # 故障组件Y方向偏移

# 数值精度常量
POSITION_TOLERANCE = float(os.getenv('PSAT_POSITION_TOLERANCE', '1e-10'))  # 位置判断容差

# 默认频率常量
DEFAULT_SAMPLE_FREQ = int(os.getenv('PSAT_DEFAULT_SAMPLE_FREQ', '200'))  # 默认采样频率(Hz)

# 输出通道最大宽度
OUTPUT_CANVAS_MAX_X = int(os.getenv('PSAT_OUTPUT_CANVAS_MAX_X', '500'))  # 输出画布最大X坐标


def is_number(s):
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

class PSAToolbox(CaseEditToolbox):


    def __init__(self):
        super(PSAToolbox,self).__init__()
        logger.info("[PSAToolbox] 初始化 PSAToolbox 实例")

        self.cFid = 'canvas_AutoSA_Fault'
        self.cPSAid = 'canvas_AutoSA_PSA'
        self.cOid = 'canvas_AutoSA_ExtraOutput'
        self.compNames = {'_newFaultResistor_3p':'SA_接地故障',  '_newBreaker_3p':'SA_三相断路器', 'GND':'接地点(用于稳定分析)','_newStepGen':'阶跃信号'}

        logger.info("[PSAToolbox] 初始化完成")

    def createSACanvas(self):
        """
        Descriptions
        ----------
            创建或初始化用于安全分析相关的画布，包括故障设置画布、安控策略画布和额外输出画布，并在故障画布上添加接地点组件。

        Parameters
        ----------
            无

        Output
        ----------
            无
        """
        logger.info("[createSACanvas] 开始创建安全分析画布")

        canvas0 = [i['key'] for i in self.project.revision.implements.diagram.canvas]
        logger.debug(f"[createSACanvas] 现有画布: {canvas0}")

        if(self.cFid not in canvas0):
            self.createCanvas(self.cFid,'故障相关设置')
            logger.info(f"[createSACanvas] 创建故障画布: {self.cFid}")
        else:
            self.initCanvasPos(self.cFid)
            logger.debug(f"[createSACanvas] 故障画布已存在，初始化位置")

        if(self.cOid not in canvas0):
            self.createCanvas(self.cOid,'暂态分析所需输出通道')
            logger.info(f"[createSACanvas] 创建输出画布: {self.cOid}")
        else:
            self.initCanvasPos(self.cOid)
            logger.debug(f"[createSACanvas] 输出画布已存在，初始化位置")

        if(self.cPSAid not in canvas0):
            self.createCanvas(self.cPSAid,'安控策略新增元件')
            logger.info(f"[createSACanvas] 创建安控策略画布: {self.cPSAid}")
        else:
            self.initCanvasPos(self.cPSAid)
            logger.debug(f"[createSACanvas] 安控策略画布已存在，初始化位置")

        nameTemp = self.compNames['GND']
        self.addCompInCanvas(self.compLib['GND'], key = 'AutoSA_GND',canvas = self.cFid,                     args = {'Name':nameTemp}, pins = {'0':'GND'},label = nameTemp)
        self.newLinePos(self.cFid)
        logger.info("[createSACanvas] 安全分析画布创建完成")

    def setGroundFault(
        self,
        pinName: Annotated[str, Field(description="发生故障的引脚名称")],
        fault_start_time: Annotated[float, Field(description="故障开始时间,默认4")] = 4,
        fault_end_time: Annotated[float, Field(description="故障结束时间,默认4.09")] = 4.09,
        fault_type_index: Annotated[int, Field(description="故障类型索引，默认7")] = 7,
        OtherParas: Annotated[dict, Field(description="其他故障参数字典，可选的key为Init、chg、fct、I、V，分别表示初始电阻、故障期间电阻、故障清除时刻、三相电阻故障电流、三相电阻故障电压。")] = None,
        Inductor: Annotated[float, Field(description="故障接地电感值")] = None
    ) -> dict[str, str]:
        """
        在指定引脚设置接地故障，并可选择添加故障电阻和电感。


        Returns
        -------
        dict
            包含接地故障电阻组件的 ID 和标签。

        Examples
        ----------
        >>> # 在 'PinA' 上设置一个从 0.1s 到 0.5s 的接地故障
        >>> setGroundFault(pinName='PinA',fault_start_time=0.1,fault_end_time=0.5)
        """
        logger.info(f"[setGroundFault] 设置接地故障 - pinName={pinName}, start={fault_start_time}s, end={fault_end_time}s, type={fault_type_index}")
        logger.debug(f"[setGroundFault] Inductor={Inductor}, OtherParas={OtherParas}")

        try:
            nameTemp = self.compNames['_newFaultResistor_3p']
            argsTemp = {'Name':nameTemp, 'fs':str(fault_start_time), 'fe':str(fault_end_time),'ft':str(fault_type_index)}
            if(OtherParas != None):
                argsTemp.update(OtherParas)

            if(Inductor == None):
                id1, label = self.addCompInCanvas(self.compLib['_newFaultResistor_3p'], key = 'SA_Ground_Fault',canvas = self.cFid, args = argsTemp, pins = {'0':pinName,'1':'GND'},label = nameTemp)
                logger.info(f"[setGroundFault] 接地故障创建成功 - id={id1}")
            else:
                id1, label = self.addCompInCanvas(self.compLib['_newFaultResistor_3p'], key = 'SA_Ground_Fault',canvas = self.cFid, args = argsTemp, pins = {'0':pinName,'1':pinName+'IndTemp'},label = nameTemp)
                nameTempInd = self.compNames['newInductorRouter']
                argsTempInd = {
                    "Dim": "3",
                    "I": "",
                    "L": str(Inductor),
                    "NIM": "1",
                    "Name": nameTempInd,
                    "V": ""
                }
                id2, label2 = self.addCompInCanvas(self.compLib['newInductorRouter'], key = 'SA_Ground_Ind',canvas = self.cFid, args = argsTempInd, pins = {'0':pinName+'IndTemp','1':'GND'},label = nameTempInd)
                logger.info(f"[setGroundFault] 接地故障（含电感）创建成功 - id={id1}, inductor_id={id2}, L={Inductor}H")

            return {"id1":id1, "label":label}
        except Exception as e:
            logger.error(f"[setGroundFault] 设置接地故障失败: {str(e)}", exc_info=True)
            raise
        
    def setBreaker_3p(
        self,
        busPinName1: Annotated[str, Field(description="第一个母线的名称")],
        busPinName2: Annotated[str, Field(description="第二个母线的名称")],
        ctrlSigName: Annotated[str, Field(description="控制断路器状态的信号名称")] = None,
        OtherParas: Annotated[dict, Field(description="其他断路器参数字典")] = None
    ) -> dict[str, str]:
        """
        在两个母线之间设置三相断路器。

        Returns
        -------
        dict
            包含断路器组件的 ID 和标签。
        """
        logger.info(f"[setBreaker_3p] 设置三相断路器 - bus1={busPinName1}, bus2={busPinName2}, ctrl={ctrlSigName}")

        try:
            nameTemp = self.compNames['_newBreaker_3p']
            argsTemp = {'Name':nameTemp, 'ctrlsignal':ctrlSigName, 'Init': '1', 'Status': ''}
            if(OtherParas != None):
                argsTemp.update(OtherParas)
                logger.debug(f"[setBreaker_3p] 更新断路器参数: {OtherParas}")

            id1, label = self.addCompInCanvas(self.compLib['_newBreaker_3p'], key = 'SA_Breaker_3p',canvas = self.cFid, args = argsTemp, pins = {'0':busPinName1,'1': busPinName2},label = nameTemp)
            logger.info(f"[setBreaker_3p] 三相断路器创建成功 - id={id1}")

            return {"id1":id1, "label":label}
        except Exception as e:
            logger.error(f"[setBreaker_3p] 设置断路器失败: {str(e)}", exc_info=True)
            raise

    def setN_1(
        self,
        transKey: Annotated[str, Field(description="传输元件（如线路）的 Key")],
        cut_time: Annotated[Union[list[float], float], Field(description="切除时间，可以是单个时间点或包含两个时间点的列表（用于两端切除）")],
        OtherBreakerParas: Annotated[dict, Field(description="其他断路器参数字典")] = None
    ) -> None:
        """
        设置N-1故障，即切除一条传输元件（如线路）通过添加受控断路器。
        """
        logger.info(f"[setN_1] 设置N-1故障 - transKey={transKey}, cut_time={cut_time}")
        logger.debug(f"[setN_1] OtherBreakerParas={OtherBreakerParas}")

        try:
            transComp = self.project.getComponentByKey(transKey)
            transPin = transComp.pins.copy()
            transName = transComp.args['Name']
            transComp.pins['0'] = 'BreakerPin_'+ transName + '_0'
            transComp.pins['1'] = 'BreakerPin_'+ transName + '_1'
            SigName = '@Sig_Breaker_'+transName
            logger.debug(f"[setN_1] 线路名称: {transName}, 信号名: {SigName}")

            if(not isinstance(cut_time,list)):
                logger.info(f"[setN_1] 单点切除模式 - 时间={cut_time}s")
                self.setBreaker_3p(transComp.pins['0'], transPin['0'], ctrlSigName = SigName, OtherParas = OtherBreakerParas)
                self.setBreaker_3p(transComp.pins['1'], transPin['1'], ctrlSigName = SigName, OtherParas = OtherBreakerParas)
                nameTemp = self.compNames['_newStepGen']
                argsTemp = {'Name':nameTemp, 'V0':'1', 'V1':'0', 'Time':str(cut_time)}
                ids, labes = self.addCompInCanvas(self.compLib['_newStepGen'], key = 'Sig',canvas = self.cFid, args = argsTemp, pins = {'0':SigName},label = nameTemp)
            else:
                logger.info(f"[setN_1] 两端切除模式 - 时间={cut_time[0]}s 和 {cut_time[1]}s")
                self.setBreaker_3p(transComp.pins['0'], transPin['0'], ctrlSigName = SigName + '1', OtherParas = OtherBreakerParas)
                self.setBreaker_3p(transComp.pins['1'], transPin['1'], ctrlSigName = SigName + '2', OtherParas = OtherBreakerParas)
                nameTemp = self.compNames['_newStepGen']
                argsTemp = {'Name':nameTemp, 'V0':'1', 'V1':'0', 'Time':str(cut_time[0])}
                ids, labes = self.addCompInCanvas(self.compLib['_newStepGen'], key = 'Sig',canvas = self.cFid, args = argsTemp, pins = {'0':SigName + '1'},label = nameTemp)

                argsTemp = {'Name':nameTemp, 'V0':'1', 'V1':'0', 'Time':str(cut_time[1])}
                ids, labes = self.addCompInCanvas(self.compLib['_newStepGen'], key = 'Sig',canvas = self.cFid, args = argsTemp, pins = {'0':SigName + '2'},label = nameTemp)

            self.newLinePos(self.cFid)
            logger.info(f"[setN_1] N-1故障设置完成 - transKey={transKey}")
        except Exception as e:
            logger.error(f"[setN_1] 设置N-1故障失败: {str(e)}", exc_info=True)
            raise

    # wangyongkang
    def setN_k(
        self,
        transKeys: Annotated[Union[str, list[str]], Field(description="传输元件（如线路）的 Key 列表，可以是字符串形式的列表或直接是列表")],
        cut_time: Annotated[float, Field(description="切除时间")],
        OtherBreakerParas: Annotated[dict, Field(description="其他断路器参数字典")] = None
    ) -> dict[str, str]:
        """
        设置N-k故障，即同时切除 k 条传输元件（如线路）通过添加受控断路器。

        Returns
        -------
        dict
            存储 N-k 切除线路信息，键为 transKey，值为共同的控制信号名称。
        """
        logger.info(f"[setN_k] 设置N-k故障 - transKeys={transKeys}, cut_time={cut_time}s")
        logger.debug(f"[setN_k] OtherBreakerParas={OtherBreakerParas}")

        try:
            # 参数验证：转换 transKeys 为列表
            if(not isinstance(transKeys,list)):
                try:
                    transKeys = ast.literal_eval(transKeys)
                    logger.debug(f"[setN_k] 转换字符串为列表: {transKeys}")
                except (ValueError, SyntaxError) as e:
                    logger.error(f"[setN_k] transKeys 格式错误: {e}")
                    raise ValueError(f"无法解析 transKeys: {transKeys}") from e

            # 参数验证：检查 transKeys 是否为空
            if not transKeys:
                logger.error("[setN_k] transKeys 不能为空")
                raise ValueError("参数 transKeys 不能为空列表")

            # 参数验证：检查 cut_time 是否有效
            if cut_time < 0:
                logger.error(f"[setN_k] cut_time 不能为负数: {cut_time}")
                raise ValueError(f"参数 cut_time 必须为非负数，当前值: {cut_time}")

            SigName = '@Sig_Breaker_N_k'+ transKeys[0]
            N_k_CutLine = {}
            logger.info(f"[setN_k] 开始处理 {len(transKeys)} 条线路")

            for i in range(len(transKeys)):
                transComp = self.project.getComponentByKey(transKeys[i])
                transPin = transComp.pins.copy()
                transName = transComp.args['Name']
                transComp.pins['0'] = 'BreakerPin_'+ transName + '_0'
                transComp.pins['1'] = 'BreakerPin_'+ transName + '_1'
                self.setBreaker_3p(transComp.pins['0'], transPin['0'], ctrlSigName = SigName, OtherParas = OtherBreakerParas)
                self.setBreaker_3p(transComp.pins['1'], transPin['1'], ctrlSigName = SigName, OtherParas = OtherBreakerParas)
                N_k_CutLine.update({transKeys[i] : SigName})
                logger.debug(f"[setN_k] 处理线路 {i+1}/{len(transKeys)}: {transName}")

            nameTemp = self.compNames['_newStepGen']
            argsTemp = {'Name':nameTemp, 'V0':'1', 'V1':'0', 'Time':str(cut_time)}
            ids, labes = self.addCompInCanvas(self.compLib['_newStepGen'], key = 'Sig_N_k',canvas = self.cFid, args = argsTemp, pins = {'0':SigName},label = nameTemp)

            logger.info(f"[setN_k] N-k故障设置完成 - 共切除 {len(transKeys)} 条线路")
            return N_k_CutLine
        except Exception as e:
            logger.error(f"[setN_k] 设置N-k故障失败: {str(e)}", exc_info=True)
            raise

    def _addGroundFaultAtPosition(
        self,
        transComp,
        side: float,
        fault_start_time: float,
        fault_type_index: int,
        OtherFaultParas: dict = None
    ) -> None:
        """
        内部方法：在线路指定位置添加接地故障。

        Parameters
        ----------
        transComp : Component
            线路组件对象
        side : float
            故障位置 (0=首端, 1=末端, 0~1=中间比例)
        fault_start_time : float
            故障开始时间
        fault_type_index : int
            故障类型索引
        OtherFaultParas : dict, optional
            其他故障参数
        """
        if(side > POSITION_TOLERANCE and side < 1 - POSITION_TOLERANCE):
            # 线路中间故障：需要将线路分段
            logger.info(f"[_addGroundFaultAtPosition] 线路中间故障 - 位置比例={side}")

            # 创建对侧线路段
            compCopy = copy.deepcopy(transComp.toJSON())
            comp = Component(compCopy)
            comp.position['x'] += FAULT_COMP_OFFSET_X
            comp.position['y'] += FAULT_COMP_OFFSET_Y
            comp.id = comp.id + '_addFault'
            comp.pins['0'] = comp.pins['1']
            comp.pins['1'] = comp.id + '_TempPin'
            comp.args['Length'] = str(float(transComp.args['Length']['source'] if isinstance(transComp.args['Length'],dict) else transComp.args['Length']) * (1-side))
            comp.args['ModelType'] = '0'
            comp.args['Decoupled'] = '0'
            comp.label = comp.label + '_Opp'
            self.project.revision.implements.diagram.cells[comp.id] = comp
            logger.debug(f"[_addGroundFaultAtPosition] 创建对侧线路段 - id={comp.id}, Length={comp.args['Length']}")

            # 更新原线路段
            transComp.args['Length'] = str(float(transComp.args['Length']['source'] if isinstance(transComp.args['Length'],dict) else transComp.args['Length']) * side)
            transComp.pins['1'] = comp.id + '_TempPin'
            transComp.args['ModelType'] = '0'
            transComp.args['Decoupled'] = '0'
            logger.debug(f"[_addGroundFaultAtPosition] 更新原线路段 - Length={transComp.args['Length']}")

            # 在分段点设置接地故障
            self.setGroundFault(transComp.pins['1'], fault_start_time, FAULT_PERMANENT_END_TIME, fault_type_index, OtherParas = OtherFaultParas)

        elif(int(side) == 0 or int(side) == 1):
            # 线路端点故障
            logger.info(f"[_addGroundFaultAtPosition] 端点故障 - side={int(side)}")
            self.setGroundFault(transComp.pins[str(int(side))], fault_start_time, FAULT_PERMANENT_END_TIME, fault_type_index, OtherParas = OtherFaultParas)

    def setCutFault(
        self,
        compKey: Annotated[str, Field(description="组件的 Key")],
        cut_time: Annotated[float, Field(description="切除时间")],
        pin: Annotated[str, Field(description="要切除的组件引脚名称，默认'0'")] = '0',
        OtherBreakerParas: Annotated[dict, Field(description="其他断路器参数字典")] = None
    ) -> None:
        """
        设置切除故障，即切除任意指定组件的某个引脚，通过添加受控断路器。

        Examples
        --------
        >>> # 在4.06秒时切除元件"comp1"
        >>> setCutFault(compKey='comp1', cut_time=4.06)
        """
        logger.info(f"[setCutFault] 设置切除故障 - compKey={compKey}, cut_time={cut_time}s, pin={pin}")
        logger.debug(f"[setCutFault] OtherBreakerParas={OtherBreakerParas}")

        try:
            compComp = self.project.getComponentByKey(compKey)
            compPin = compComp.pins.copy()
            if('Name' in compComp.args.keys()):
                compName = compComp.args['Name']
            else:
                compName = compComp.label
            logger.debug(f"[setCutFault] 组件名称: {compName}")

            compComp.pins[pin] = 'BreakerPin_'+ compName + '_0'
            SigName = '@Sig_Cutoff_'+compName
            self.setBreaker_3p(compComp.pins[pin], compPin[pin], ctrlSigName = SigName, OtherParas = OtherBreakerParas)

            nameTemp = self.compNames['_newStepGen']
            argsTemp = {'Name':nameTemp, 'V0':'1', 'V1':'0', 'Time':str(cut_time)}
            ids, labes = self.addCompInCanvas(self.compLib['_newStepGen'], key = 'Sig',canvas = self.cFid, args = argsTemp, pins = {'0':SigName},label = nameTemp)
            self.newLinePos(self.cFid)

            logger.info(f"[setCutFault] 切除故障设置完成 - compKey={compKey}, 信号名={SigName}")
        except Exception as e:
            logger.error(f"[setCutFault] 设置切除故障失败: {str(e)}", exc_info=True)
            raise
        
    def batchSetCutFault(
        self,
        compKey: Annotated[list[str], Field(description="要切除的元件key列表")],
        cut_time: Annotated[float, Field(description="断开时间，单位秒，默认4.06")] = 4.06,
        pin: Annotated[str, Field(description="切除元件的引脚，默认'0'")] = '0',
        OtherBreakerParas: Annotated[dict, Field(description="其他断路器参数，默认None")] = None
    ) -> str:
        """
        批量切除元件。

        Returns
        -------
        str
            操作结果消息

        Examples
        ----------
        >>> # 在4.06秒时切除元件"comp1"
        >>> batchSetCutFault(compKey=['comp1'],cut_time=4.06)
        """
        logger.info(f"[batchSetCutFault] 开始批量切除元件 - 数量={len(compKey)}, cut_time={cut_time}s")
        logger.debug(f"[batchSetCutFault] 元件列表: {compKey}")

        try:
            # 参数验证
            if not compKey:
                logger.error("[batchSetCutFault] compKey 不能为空")
                raise ValueError("参数 compKey 不能为空列表")

            if cut_time < 0:
                logger.error(f"[batchSetCutFault] cut_time 不能为负数: {cut_time}")
                raise ValueError(f"参数 cut_time 必须为非负数，当前值: {cut_time}")

            for i in range(len(compKey)):
                logger.debug(f"[batchSetCutFault] 切除元件 {i+1}/{len(compKey)}: {compKey[i]}")
                self.setCutFault(compKey[i], cut_time)
            logger.info(f"[batchSetCutFault] 批量切除完成 - 共切除 {len(compKey)} 个元件")
            return "批量切除完成"
        except Exception as e:
            logger.error(f"[batchSetCutFault] 批量切除元件失败: {str(e)}", exc_info=True)
            return f"[错误] 批量切除元件失败: {e}"

    def setN_1_GroundFault(
        self,
        transLabel: Annotated[str, Field(description="传输元件（如线路）的 标签")],
        side: Annotated[float, Field(description="故障发生在线路上的位置：0 首端，1 末端，(0,1) 中间比例，默认0", ge=0, le=1)] = 0.0,
        fault_start_time: Annotated[float, Field(description="故障开始时间，默认4", ge=0)] = 4.0,
        cut_time: Annotated[float, Field(description="线路切除时间，默认4.06", ge=0)] = 4.06,
        fault_type_index: Annotated[int, Field(description="故障类型索引：0 无故障，1-7 分别对应 A、B、C、AB、BC、AC、ABC 相故障,默认7", ge=0, le=7)] = 7,
        OtherBreakerParas: Annotated[dict, Field(description="其他故障参数字典。默认为 `None`，字典可选的key为Init、chg、fct、I、V，分别表示初始电阻、故障期间电阻、故障清除时刻、三相电阻故障电流、三相电阻故障电压。")] = None,
        OtherFaultParas: Annotated[dict, Field(description="其他断路器参数字典")] = None,
    ) -> str:
        """
        设置 N-1 接地故障：切除一条线路，并在其指定位置发生接地故障。

        Returns:
            "故障设置完成"
        """
        logger.info(f"[setN_1_GroundFault] 设置N-1接地故障 - transLabel={transLabel}, side={side}, fault_start={fault_start_time}s, cut_time={cut_time}s, type={fault_type_index}")
        logger.debug(f"[setN_1_GroundFault] OtherBreakerParas={OtherBreakerParas}, OtherFaultParas={OtherFaultParas}")

        try:
            if transLabel in self.compLabelDict.keys():
                transKey = list(self.compLabelDict[transLabel].keys())[0]
                logger.debug(f"[setN_1_GroundFault] 通过标签找到组件 - transKey={transKey}")
            else:
                transKey = transLabel
                logger.debug(f"[setN_1_GroundFault] 直接使用 transKey={transKey}")

            self.setN_1(transKey, cut_time, OtherBreakerParas)
            transComp = self.project.getComponentByKey(transKey)

            # 使用私有方法添加接地故障
            self._addGroundFaultAtPosition(transComp, side, fault_start_time, fault_type_index, OtherFaultParas)

            logger.info("[setN_1_GroundFault] 故障设置完成")
            
            return {"result": "故障设置完成","transKey": transKey, "side": side, "fault_start_time": fault_start_time, "cut_time": cut_time, "fault_type_index": fault_type_index}
        except Exception as e:
            logger.error(f"[setN_1_GroundFault] 设置N-1接地故障失败: {str(e)}", exc_info=True)
            raise
    def setN_2_GroundFault(
        self,
        transLabel1: Annotated[str, Field(description="第一条传输元件的 标签")],
        transLabel2: Annotated[str, Field(description="第二条传输元件的 标签")],
        side: Annotated[float, Field(description="故障发生在线路上的位置（0表示一端，1表示另一端，0到1之间表示在线路中间）默认0", ge=0, le=1)] = 0,
        fault_start_time: Annotated[float, Field(description="故障开始时间，默认4", ge=0)] = 4,
        cut_time: Annotated[float, Field(description="线路切除时间，默认4.06", ge=0)] = 4.06,
        fault_type_index: Annotated[int, Field(description="故障类型索引，默认7")] = 7,
        OtherFaultParas: Annotated[dict, Field(description="其他故障参数字典。可选的 Key 为 'Init', 'chg', 'fct', 'I', 'V'")] = None,
        OtherBreakerParas: Annotated[dict, Field(description="其他断路器参数字典")] = None
    ):
        """

        设置 N-2 接地故障，即同时切除两条线路，并在其中一条线路的某个位置发生接地故障。


        Returns
        -------
        str
            故障设置完成
        """
        logger.info(f"[setN_2_GroundFault] 设置N-2接地故障 - transLabel1={transLabel1}, transLabel2={transLabel2}, side={side}, type={fault_type_index}")
        logger.debug(f"[setN_2_GroundFault] fault_start={fault_start_time}s, cut_time={cut_time}s, OtherFaultParas={OtherFaultParas}")

        try:
            if transLabel1 in self.compLabelDict.keys():
                transKey1 = list(self.compLabelDict[transLabel1].keys())[0]
                logger.debug(f"[setN_2_GroundFault] 线路1: 标签转Key - {transLabel1} -> {transKey1}")
            else:
                transKey1 = transLabel1
                logger.debug(f"[setN_2_GroundFault] 线路1: 直接使用Key - {transKey1}")

            if transLabel2 in self.compLabelDict.keys():
                transKey2 = list(self.compLabelDict[transLabel2].keys())[0]
                logger.debug(f"[setN_2_GroundFault] 线路2: 标签转Key - {transLabel2} -> {transKey2}")
            else:
                transKey2 = transLabel2
                logger.debug(f"[setN_2_GroundFault] 线路2: 直接使用Key - {transKey2}")

            logger.info(f"[setN_2_GroundFault] 切除两条线路...")
            self.setN_1(transKey1, cut_time, OtherBreakerParas)
            self.setN_1(transKey2, cut_time, OtherBreakerParas)

            # 在第一条线路上添加接地故障
            transComp = self.project.getComponentByKey(transKey1)
            self._addGroundFaultAtPosition(transComp, side, fault_start_time, fault_type_index, OtherFaultParas)

            logger.info("[setN_2_GroundFault] 故障设置完成")
            return "故障设置完成"
        except Exception as e:
            logger.error(f"[setN_2_GroundFault] 设置N-2接地故障失败: {str(e)}", exc_info=True)
            raise
    def setN_k_GroundFault(
        self,
        transLabels: Annotated[list[str], Field(description="传输元件（如线路）的 Key 列表")],
        side: Annotated[float, Field(description="故障发生在线路上的位置（0表示一端，1表示另一端，0到1之间表示在线路中间）默认0", ge=0, le=1)] = 0,
        fault_start_time: Annotated[float, Field(description="故障开始时间，默认4", ge=0)] = 4,
        cut_time: Annotated[float, Field(description="线路切除时间，默认4.06", ge=0)] = 4.06,
        fault_type_index: Annotated[int, Field(description="故障类型索引。0 表示无故障，1-7 分别表示 A, B, C, AB, BC, AC, ABC 相故障，默认7")] = 7,
        OtherFaultParas: Annotated[dict, Field(description="其他故障参数字典。可选的 Key 为 'Init', 'chg', 'fct', 'I', 'V'")] = None,
        OtherBreakerParas: Annotated[dict, Field(description="其他断路器参数字典")] = None
    ):
        """

        设置 N-k 接地故障，即同时切除 k 条线路，并在第一条被切除线路的某个位置发生接地故障。

        Returns
        -------
        str
            故障设置完成
        """
        logger.info(f"[setN_k_GroundFault] 设置N-k接地故障 - 线路数={len(transLabels)}, side={side}, type={fault_type_index}")
        logger.debug(f"[setN_k_GroundFault] transLabels={transLabels}, fault_start={fault_start_time}s, cut_time={cut_time}s")

        try:


            transKeys = self.convertLabelToKey(transLabels)
            logger.debug(f"[setN_k_GroundFault] 标签转Key完成 - 共{len(transKeys)}条线路")

            logger.info(f"[setN_k_GroundFault] 开始切除{len(transKeys)}条线路...")
            for i in range(len(transKeys)):
                self.setN_1(transKeys[i], cut_time, OtherBreakerParas)
                logger.debug(f"[setN_k_GroundFault] 切除线路 {i+1}/{len(transKeys)}")

            # 在第一条线路上添加接地故障
            transComp = self.project.getComponentByKey(transKeys[0])
            self._addGroundFaultAtPosition(transComp, side, fault_start_time, fault_type_index, OtherFaultParas)

            logger.info("[setN_k_GroundFault] 故障设置完成")
            return "故障设置完成"
        except Exception as e:
            logger.error(f"[setN_k_GroundFault] 设置N-k接地故障失败: {str(e)}", exc_info=True)
            raise
    def addChannel(
        self,
        pinName: Annotated[str, Field(description="需要添加输出通道的引脚名称")],
        dim: Annotated[int, Field(description="输出通道的维度（例如，1代表单相，3代表三相），默认1")] = 1,
        channelName: Annotated[str, Field(description="输出通道的名称。如果为 `None`，则使用 `pinName`")] = None
    ) -> Annotated[str, Field(description="包含通道组件的 ID 和标签的元组")]:
        """
        为指定的引脚添加输出通道，用于在仿真过程中监测和输出该引脚上的信号。

        Returns
        -------
        tuple
            包含通道组件的 ID (`str`) 和标签 (`str`) 的元组。
        """
        logger.info(f"[addChannel] 添加输出通道 - pinName={pinName}, dim={dim}, channelName={channelName}")

        try:
            if pinName not in self.channelPinDict.keys():
                if(channelName == None):
                    channelName = pinName
                channelID = 'SA_outputChannel'

                argsTemp = {'Name':channelName, 'Dim':dim}
                id1, label = self.addCompInCanvas(self.compLib['_newChannel'], key = channelID, canvas = self.cOid, args = argsTemp, pins = {'0':pinName},label = channelName,addN_label=False, MaxX = OUTPUT_CANVAS_MAX_X)
                self.channelPinDict[pinName] = id1
                logger.info(f"[addChannel] 创建新通道 - id={id1}, label={label}")
            else:
                channelComp = self.project.getComponentByKey(self.channelPinDict[pinName])
                if(channelName != None):
                    channelComp.args['Name'] = channelName
                    channelComp.label = channelName
                    logger.debug(f"[addChannel] 更新通道名称 - {channelName}")
                id1 = channelComp.id
                label = channelComp.label
                logger.info(f"[addChannel] 通道已存在 - id={id1}")

            return id1, label
        except Exception as e:
            logger.error(f"[addChannel] 添加输出通道失败: {str(e)}", exc_info=True)
            raise
    
    def addVoltageMeasures(
        self,
        jobName: Annotated[str, Field(description="关联的仿真任务名称")],
        VMin: Annotated[float, Field(description="筛选母线的最小电压值")] = None,
        VMax: Annotated[float, Field(description="筛选母线的最大电压值")] = None,
        NameSet: Annotated[list[str], Field(description="筛选母线的名称集合")] = None,
        Keys: Annotated[list[str], Field(description="预筛选的母线 Key 列表")] = None,
        freq: Annotated[int, Field(description="采样频率，单位为 Hz,默认200")] = 200,
        PlotName: Annotated[str, Field(description="绘图名称")] = None,
        MaxCount: Annotated[int, Field(description="最多保留的母线数量，用于限制输出通道规模")] = None,
        ReplaceExistingOutputs: Annotated[bool, Field(description="是否先清空该任务已有输出通道，再写入新的电压测量")] = False,
    ) -> Annotated[dict, Field(description="筛选出的母线组件字典，键为组件 Key，值为 `Component` 对象")]:
        """

        增加对母线电压的量测配置，可根据电压范围、名称集合或指定 Key 筛选母线。

        Returns
        -------
        dict
            筛选出的母线组件字典，键为组件 Key，值为 `Component` 对象。

        示例
        --------
        >>> # 量测 220kV 以上母线的电压
        >>> addVoltageMeasures('SA_电磁暂态仿真', VMin = 220, PlotName = '220kV 以上电压曲线')

        >>> # 量测 110kV 母线的电压
        >>> addVoltageMeasures('SA_电磁暂态仿真', VMin = 110, VMax = 120, PlotName = '110kV 电压曲线')

        >>> # 量测 10kV 以下的母线电压
        >>> addVoltageMeasures('SA_电磁暂态仿真', VMin = 0.01, Vmax = 10, PlotName = '10kV 以下电压曲线')

        """
        logger.info(f"[addVoltageMeasures] 添加电压测量 - jobName={jobName}, VMin={VMin}, VMax={VMax}, freq={freq}")
        logger.debug(
            f"[addVoltageMeasures] NameSet={NameSet}, Keys={Keys}, PlotName={PlotName}, "
            f"MaxCount={MaxCount}, ReplaceExistingOutputs={ReplaceExistingOutputs}"
        )

        try:
            VCondition = {'arg':'VBase','Min':None,'Max':None,'Set':None}
            plotName = 'Voltage:'
            if VMin!=None:
                VCondition['Min'] = VMin
                plotName = plotName+str(VMin)+'-'
            else:
                plotName = plotName+'0-'
            if VMax!=None:
                VCondition['Max'] = VMax
                plotName = plotName+str(VMax)
            else:
                plotName = plotName+'Inf'

            if(PlotName!= None):
                plotName = PlotName

            NCondition = {'arg':'Name','Min':None,'Max':None,'Set':None}
            if NameSet!=None:
                NCondition['Set'] = NameSet

            logger.debug(f"[addVoltageMeasures] 筛选条件 - VCondition={VCondition}, NCondition={NCondition}")
            screenedBus = self.screenCompByArg('model/CloudPSS/_newBus_3p', [VCondition,NCondition], compList = Keys)

            if MaxCount is not None:
                if MaxCount < 0:
                    raise ValueError("MaxCount 不能小于 0")
                if len(screenedBus) > MaxCount:
                    screened_items = list(screenedBus.items())[:MaxCount]
                    screenedBus = dict(screened_items)
                    logger.info(f"[addVoltageMeasures] 已按 MaxCount={MaxCount} 限制输出母线数量")

            logger.info(f"[addVoltageMeasures] 筛选到 {len(screenedBus)} 个母线")

            outputChannels = []
            for k in screenedBus.keys():
                p = screenedBus[k].args['Vrms']
                if(p==''):
                    p = '#'+screenedBus[k].label+'.Vrms'
                    screenedBus[k].args['Vrms'] = p

                id1, label = self.addChannel(p,1)
                outputChannels.append(id1)
                logger.debug(f"[addVoltageMeasures] 添加电压通道 - 母线={screenedBus[k].label}, channel_id={id1}")

            if(freq == None):
                freq = DEFAULT_SAMPLE_FREQ
            if ReplaceExistingOutputs:
                job = self._get_project_job_or_raise(jobName)
                job['args']['output_channels'] = []
                logger.info(f"[addVoltageMeasures] 已清空任务 {jobName} 的已有输出通道")
            self.addOutputs(jobName, {'0':plotName, '1':freq, '2':'compressed', '3':1, '4':outputChannels})
            logger.info(f"[addVoltageMeasures] 电压测量配置完成 - 共{len(outputChannels)}个通道, plotName={plotName}")

            return {
                "screenedBus": list(screenedBus.keys()),
                "screenedBusCount": len(screenedBus),
            }
        except Exception as e:
            logger.error(f"[addVoltageMeasures] 添加电压测量失败: {str(e)}", exc_info=True)
            raise

    def _generateTimestamp(self) -> str:
        """
        生成唯一时间戳用于组件命名。

        Returns
        -------
        str
            时间戳字符串（格式：YYYYMMDDHHMMSSxxx，xxx为随机数）
        """
        return time.strftime("%Y%m%d%H%M%S", time.localtime()) + str(random.randint(100, 999))

    def _getBusLabel(self, busKey: str) -> str:
        """
        获取母线的标签名称。

        Parameters
        ----------
        busKey : str
            母线组件的 Key

        Returns
        -------
        str
            母线的标签名称（优先级：pins['0'] > args['Name'] > label）
        """
        busComp = self.project.getComponentByKey(busKey)
        blabel = busComp.pins.get('0', '')
        if not blabel:
            blabel = busComp.args.get('Name', '')
        if not blabel:
            blabel = busComp.label
        return blabel

    def _addPLLComponent(
        self,
        busKey: str,
        busLabel: str,
        tempTime: str,
        index: int
    ) -> tuple[str, dict]:
        """
        为母线添加PLL（锁相环）组件。

        Parameters
        ----------
        busKey : str
            母线组件的 Key
        busLabel : str
            母线的标签名称
        tempTime : str
            时间戳字符串
        index : int
            索引编号

        Returns
        -------
        tuple[str, dict]
            返回PLL组件ID和引脚字典
        """
        tempID = '_newPLL_' + tempTime + '_' + str(index)
        nameTemp = tempID
        busComp = self.project.getComponentByKey(busKey)

        argsTemp = {
            'Name': nameTemp,
            'Dim': '3',
            'Voltage': str(float(busComp.args['V']) * float(busComp.args['VBase']) * math.sqrt(2/3)),
            'F': busComp.args['Freq'],
            'Fo': "#" + busKey + tempID + '.Freq'
        }
        PLLpinsTemp = {
            "0": busKey + tempID + '.a',
            "1": busKey + tempID + '.b',
            "2": busKey + tempID + '.c',
            "3": busLabel + '.Theta'
        }

        id1, label = self.addCompInCanvas(
            self.compLib['_newPLL'],
            key=tempID,
            canvas=self.cPSAid,
            args=argsTemp,
            pins=PLLpinsTemp,
            label=nameTemp,
            MaxX=OUTPUT_CANVAS_MAX_X
        )

        logger.debug(f"[_addPLLComponent] 添加PLL组件 - id={id1}, 母线={busLabel}")
        return id1, PLLpinsTemp

    def _addDeMergeComponent(
        self,
        busKey: str,
        PLLpins: dict,
        tempTime: str,
        index: int
    ) -> str:
        """
        为母线添加ChannelDeMerge（分线器）组件。

        Parameters
        ----------
        busKey : str
            母线组件的 Key
        PLLpins : dict
            PLL组件的引脚字典
        tempTime : str
            时间戳字符串
        index : int
            索引编号

        Returns
        -------
        str
            分线器组件的ID
        """
        tempID = 'SA_DeMerge_' + tempTime + str(index)
        nameTemp = 'SA_DeMerge_' + tempTime + str(index)

        argsTemp = {
            "Out": [
                {"0": "Out[1]", "1": "0", "2": "0", "3": "1", "4": "1", "ɵid": 1},
                {"0": "Out[2]", "1": "1", "2": "0", "3": "1", "4": "1", "ɵid": 2},
                {"0": "Out[3]", "1": "2", "2": "0", "3": "1", "4": "1", "ɵid": 3}
            ]
        }

        busComp = self.project.getComponentByKey(busKey)
        if busComp.args['Vabc'] == '':
            busComp.args['Vabc'] = '#' + busKey + '.Vabc'
        pinName = busComp.args['Vabc']

        pinsTemp = {
            "InName": pinName,
            "id-1": PLLpins['0'],
            "id-2": PLLpins['1'],
            "id-3": PLLpins['2']
        }

        id1, label = self.addCompInCanvas(
            self.compLib['_ChannelDeMerge'],
            key=tempID,
            canvas=self.cPSAid,
            args=argsTemp,
            pins=pinsTemp,
            label=nameTemp,
            MaxX=OUTPUT_CANVAS_MAX_X
        )

        logger.debug(f"[_addDeMergeComponent] 添加分线器组件 - id={id1}")
        return id1

    def addBusFrequencyMonitors(
        self,
        busKeys: Annotated[list[str], Field(description="需要监测频率的母线 Key 列表")]
    ) -> Annotated[dict[str, list[str]], Field(description="包含添加的 PLL 组件 Key 列表的字典")]:
        """
        为指定的母线增加频率监测功能，通过添加 PLL（锁相环）和 ChannelDeMerge（分线器）组件。

        Returns
        -------
        dict
            包含添加的 PLL 组件的 Key 列表的字典。

        """
        logger.info(f"[addBusFrequencyMonitors] 添加母线频率监测 - 母线数量={len(busKeys)}")
        logger.debug(f"[addBusFrequencyMonitors] busKeys={busKeys}")

        try:
            # 参数验证
            if not busKeys:
                logger.error("[addBusFrequencyMonitors] busKeys 不能为空")
                raise ValueError("参数 busKeys 不能为空列表")

            PLLKeys = []
            tempTime = self._generateTimestamp()
            logger.debug(f"[addBusFrequencyMonitors] 生成时间戳: {tempTime}")

            for k, busK in enumerate(busKeys):
                logger.debug(f"[addBusFrequencyMonitors] 处理母线 {k+1}/{len(busKeys)}")

                # 获取母线标签
                blabel = self._getBusLabel(busK)
                logger.debug(f"[addBusFrequencyMonitors] 母线标签: {blabel}")

                # 添加PLL组件
                pll_id, PLLpinsTemp = self._addPLLComponent(busK, blabel, tempTime, k)
                PLLKeys.append(pll_id)

                # 添加分线器组件
                self._addDeMergeComponent(busK, PLLpinsTemp, tempTime, k)

            logger.info(f"[addBusFrequencyMonitors] 频率监测配置完成 - 共添加 {len(PLLKeys)} 个PLL组件")
            return {"PLLKeys": PLLKeys}
        except Exception as e:
            logger.error(f"[addBusFrequencyMonitors] 添加频率监测失败: {str(e)}", exc_info=True)
            raise
    def addComponentOutputMeasures_relative(
        self,
        jobName: Annotated[str, Field(description="与输出关联的任务名称")],
        compRID: Annotated[str, Field(description="要筛选的组件的 RID")],
        measuredKey: Annotated[str, Field(description="要评估的量测的 Key")],
        reference: Annotated[str, Field(description="参考组件的 Key")],
        conditions: Annotated[dict, Field(description="用于筛选组件的条件字典")],
        compList: Annotated[list, Field(description="要筛选的组件列表。默认为 None")] = None,
        type: Annotated[str, Field(description="量测类型（'arg' 用于参数，'pin' 用于引脚）")] = 'arg',
        angle: Annotated[tuple, Field(description="指定角度转换的元组（输入单位，输出单位）")] = None,
        dim: Annotated[int, Field(description="输出通道的维度")] = 1,
        curveName: Annotated[str, Field(description="要使用的曲线名称。默认为 None")] = None,
        plotName: Annotated[str, Field(description="要创建的绘图名称。默认为 None")] = None,
        freq: Annotated[int, Field(description="输出通道的频率，单位为 Hz")] = 200
    ) -> Annotated[dict, Field(description="符合指定条件的已筛选组件字典")]:
        """
        根据参考组件和指定条件，添加组件输出量测。此方法根据组件相对于参考组件的量测值创建输出通道。它支持基于参数和引脚的量测，并允许可选的角度转换。

        Returns
        -------
        dict
            符合指定条件的已筛选组件字典。
        """
        refComp = self.project.getComponentByKey(reference)
        if(type=='arg'):
            screenedComps = self.screenCompByArg(compRID, conditions, compList = compList)
            p = refComp.args[measuredKey]
            if(p==''):
                p = '#ABS_'+refComp.label+'.' + curveName
                refComp.args[measuredKey] = p
        elif(type=='pin'):
            screenedComps = self.screenCompByArg(compRID, conditions, compList = compList)
            p = refComp.pins[measuredKey]
            if(p==''):
                p = '#ABS_'+refComp.label+'.' + curveName
                refComp.pins[measuredKey] = p
        
        
        
        SumKeys = []
        tempTime = time.strftime("%Y%m%d%H%M%S", time.localtime())+str(random.randint(100,999))

        outputChannels = []
        if(curveName == None):
            curveName = measuredKey
        for k in screenedComps.keys():
            p = screenedComps[k].args[measuredKey]
            if(p==''):
                p = '#ABS_'+screenedComps[k].label+'.' + curveName
                screenedComps[k].args[measuredKey] = p
            # 添加减法器
            tempID = '_newSum_'+tempTime+'_'+str(k)
            nameTemp = tempID
            argsTemp = {}
            if(angle!=None):
                ptemp = '#REL_'+screenedComps[k].label+'.' + curveName
            else:
                ptemp = '#'+screenedComps[k].label+'.' + curveName
            pfinal = '#'+screenedComps[k].label+'.' + curveName
            if(type=='arg'):
                sumPinsTemp = {
                    "3": screenedComps[k].args[measuredKey],
                    "5": refComp.args[measuredKey],
                    "7": ptemp
                }
            elif(type=='pin'):
                sumPinsTemp = {
                    "3": screenedComps[k].pins[measuredKey],
                    "5": refComp.pins[measuredKey],
                    "7": ptemp
                }
            
            id1, label = self.addCompInCanvas(self.compLib['_newSum'], key = tempID, canvas = self.cPSAid, args = argsTemp, pins = sumPinsTemp, label = nameTemp, MaxX = OUTPUT_CANVAS_MAX_X)
            SumKeys.append(id1)

            # 添加角度转换
            if(angle!=None):
                tempID = '_newAngRes_'+tempTime+'_'+str(k)
                nameTemp = tempID
                argsTemp = {"IPUnit": str(angle[0]),
                            "OPUnit": str(angle[1]),
                            "Range": "0"}
                angPinsTemp = {
                    "0": ptemp,
                    "1": pfinal
                }

                id1, label = self.addCompInCanvas(self.compLib['_newAngleResolver'], key = tempID, canvas = self.cPSAid,
                                                   args = argsTemp, pins = angPinsTemp, label = nameTemp, MaxX = OUTPUT_CANVAS_MAX_X)
                SumKeys.append(id1)


            id1, label = self.addChannel(pfinal,dim, channelName=screenedComps[k].label+'.' + curveName)
            outputChannels.append(id1)

        if(freq == None):
            freq = DEFAULT_SAMPLE_FREQ
        self.addOutputs(jobName, {'0':plotName, '1':freq, '2':'compressed', '3':1, '4':outputChannels}) 

        return {"screenedComps":list(screenedComps.keys())}

    def addComponentOutputMeasures(
        self,
        jobName: Annotated[str, Field(description="仿真任务名称")],
        compRID: Annotated[str, Field(description="组件类型RID，如'model/CloudPSS/_newBus_3p'")],
        measuredKey: Annotated[str, Field(description="【component.args的键】如'Vrms'/'P'/'Freq'等组件内部计算参数(非pins)，批量筛选组件添加量测")],
        conditions: Annotated[list, Field(description="筛选条件列表")] = [],
        compList: Annotated[list, Field(description="预筛选组件Key列表")] = None,
        dim: Annotated[int, Field(description="输出通道的维度,默认都是1")] = 1,
        curveName: Annotated[str, Field(description="曲线名")] = None,
        plotName: Annotated[str, Field(description="绘图名")] = None,
        freq: Annotated[int, Field(description="采样频率Hz")] = 200
    ) -> Annotated[dict, Field(description="筛选出的组件字典，键为组件 Key，值为 `Component` 对象")]:
        """
        根据组件的参数条件，增加对特定组件输出的量测配置。

        Returns
        -------
        dict
            符筛选出的组件字典，键为组件 Key，值为 `Component` 对象。

        """
        logger.info(f"[addComponentOutputMeasures] 添加组件输出测量 - jobName={jobName}, compRID={compRID}, measuredKey={measuredKey}")
        logger.debug(f"[addComponentOutputMeasures] conditions={conditions}, dim={dim}, freq={freq}, plotName={plotName}")

        try:
            screenedComps = self.screenCompByArg(compRID, conditions, compList = compList)
            logger.info(f"[addComponentOutputMeasures] 筛选到 {len(screenedComps)} 个组件")

            outputChannels = []
            if(curveName == None):
                curveName = measuredKey

            for k in screenedComps.keys():
                p = screenedComps[k].args[measuredKey]
                if(p==''):
                    p = '#'+screenedComps[k].label+'.' + curveName
                    screenedComps[k].args[measuredKey] = p

                id1, label = self.addChannel(p,dim)
                logger.debug(f"[addComponentOutputMeasures] 添加通道 - id={id1}, label={label}, 组件={screenedComps[k].label}")
                outputChannels.append(id1)

            if(freq == None):
                freq = DEFAULT_SAMPLE_FREQ
            a = self.addOutputs(jobName, {'0':plotName, '1':freq, '2':'compressed', '3':1, '4':outputChannels})
            logger.info(f"[addComponentOutputMeasures] 输出配置完成 - 共{len(outputChannels)}个通道, output_index={a}")
            logger.debug(f"[addComponentOutputMeasures] plotName={plotName}, freq={freq}")

            return {"screenedComps":list(screenedComps.keys())}
        except Exception as e:
            logger.error(f"[addComponentOutputMeasures] 添加组件输出测量失败: {str(e)}", exc_info=True)
            raise

    def addComponentPinOutputMeasures(
        self,
        jobName: Annotated[str, Field(description="仿真任务名称")],
        compRID: Annotated[str, Field(description="组件类型RID，如'model/admin/HW_PCS_TEST_Mask'")],
        measuredKey: Annotated[str, Field(description="【component.pins的键】如'P'/'Q'/'0'等引脚键名(非args)，批量筛选组件添加量测")],
        conditions: Annotated[list, Field(description="筛选条件列表")],
        compList: Annotated[list, Field(description="预筛选组件Key列表")] = None,
        dim: Annotated[int, Field(description="维度：1=单相，3=三相")] = 1,
        curveName: Annotated[str, Field(description="曲线名")] = None,
        plotName: Annotated[str, Field(description="绘图名")] = None,
        freq: Annotated[int, Field(description="采样频率Hz")] = 200
    ) -> Annotated[dict, Field(description="筛选出的组件字典，键为组件 Key，值为 `Component` 对象")]:
        """
        根据组件的引脚参数条件，增加对特定组件引脚输出的量测配置。

        Returns
        -------
        dict
            符筛选出的组件字典，键为组件 Key，值为 `Component` 对象。

        Examples
        --------
        >>> addComponentPinOutputMeasures('SA_电磁暂态仿真', 'model/admin/HW_PCS_TEST_Mask', 'P', [], plotName = '储能有功功率曲线', freq = 200)

        """
        logger.info(f"[addComponentPinOutputMeasures] 添加组件引脚输出测量 - jobName={jobName}, compRID={compRID}, measuredKey={measuredKey}")
        logger.debug(f"[addComponentPinOutputMeasures] conditions={conditions}, dim={dim}, freq={freq}, plotName={plotName}")

        try:
            screenedComps = self.screenCompByArg(compRID, conditions, compList = compList)
            logger.info(f"[addComponentPinOutputMeasures] 筛选到 {len(screenedComps)} 个组件")

            outputChannels = []
            if(curveName == None):
                curveName = measuredKey

            for k in screenedComps.keys():
                try:
                    p = screenedComps[k].pins[measuredKey]
                except KeyError:
                    logger.error(f"[addComponentPinOutputMeasures] 组件 {k} 缺少引脚 '{measuredKey}'")
                    logger.error(f"[addComponentPinOutputMeasures] 组件信息: {screenedComps[k]}")
                    logger.error(f"[addComponentPinOutputMeasures] 可用引脚: {screenedComps[k].pins}")
                    raise

                if(p==''):
                    p = screenedComps[k].label+'.' + curveName
                    screenedComps[k].pins[measuredKey] = p

                id1, label = self.addChannel(p,dim)
                logger.debug(f"[addComponentPinOutputMeasures] 添加通道 - id={id1}, label={label}, 组件={screenedComps[k].label}")
                outputChannels.append(id1)

            if(freq == None):
                freq = DEFAULT_SAMPLE_FREQ
            self.addOutputs(jobName, {'0':plotName, '1':freq, '2':'compressed', '3':1, '4':outputChannels})
            logger.info(f"[addComponentPinOutputMeasures] 引脚输出配置完成 - 共{len(outputChannels)}个通道")
            logger.debug(f"[addComponentPinOutputMeasures] plotName={plotName}, freq={freq}")

            return {"screenedComps":list(screenedComps.keys())}
        except Exception as e:
            logger.error(f"[addComponentPinOutputMeasures] 添加组件引脚输出测量失败: {str(e)}", exc_info=True)
            raise
    
