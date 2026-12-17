# 数据结构。定义任务、观测、子目标、视觉决策和安全运动在模块之间的传递格式。
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np


# 无人机位姿，包含三维位置和 xyzw 四元数。
@dataclass
class PoseState:
    # 三维位置，单位为米，使用仿真世界坐标。
    position: tuple[float, float, float]
    # AirSim 四元数按 x、y、z、w 顺序存储。
    # 四元数姿态，分量顺序为 x、y、z、w。
    orientation: tuple[float, float, float, float]

    # 转换为可写入 JSON 的字典，供结果记录或模块通信使用。
    def as_dict(self) -> dict[str, Any]:
        return {"position": list(self.position), "orientation_xyzw": list(self.orientation)}


# 一条完整导航任务，包含指令、起终点和评测参考路径。
@dataclass
class Episode:
    # 场景编号，例如 1 对应 env_1。
    scene_id: int
    # 任务在数据集列表中的序号，从 0 开始。
    task_index: int
    # 数据集任务标识，用于追溯实验。
    task_id: str
    # 自然语言路线指令。
    instruction: str
    # 数据集规定的初始位姿。
    start_pose: PoseState
    # 评测终点位姿，仅用于计算指标。
    end_pose: PoseState
    # 数据集参考轨迹，用于长度评测。
    reference_path: list[tuple[float, float, float]] = field(default_factory=list)
    # 参考路径长度，单位为米。
    reference_length_m: float = 0.0
    # 参考地标信息，保留以供记录。
    reference_landmarks: list[str] = field(default_factory=list)


# 一次感知结果，包含 RGB、米制深度、位姿和时间戳。
@dataclass
class Observation:
    # 彩色图数组，形状为高度×宽度×3。
    rgb: np.ndarray
    # 平面深度数组，单位为米。
    depth_m: np.ndarray
    # 当前无人机位姿。
    pose: PoseState
    # 采图时相机在世界坐标中的位置。
    camera_position: tuple[float, float, float]
    # 采图时相机的 xyzw 四元数。
    camera_orientation: tuple[float, float, float, float]
    # 采集时间戳，单位为秒。
    timestamp: float
    # 本轮是否新采集了 RGB；EGO 高频循环可只更新深度，沿用最近一次语义图像。
    rgb_fresh: bool = True


# 路线中的一个地标子目标，包含空间关系和完成判据。
@dataclass
class Subgoal:
    # 子目标文字名称。
    label: str
    # 应遵循的空间关系，如沿道路向前。
    spatial_constraint: str = ""
    # 用于判断子目标完成的视觉线索。
    completion_cue: str = ""
    goal_type: str = "visual"
    clearance_m: float | None = None
    search_direction: str = 'unspecified'
    heading_deg: float | None = None
    heading_reference: str = 'relative'
    hover_duration_s: float | None = None
    arrival_radius_m: float | None = None


# 模型输出的图像航点、前进距离、完成信号和置信度。
@dataclass
class WaypointDecision:
    # 归一化图像横坐标，范围 0～1。
    u_norm: float
    # 归一化图像纵坐标，范围 0～1。
    v_norm: float
    # 模型建议的前进距离，单位为米。
    lookahead_m: float
    # 模型判断当前子目标是否已到达。
    subgoal_reached: bool
    # 模型给出的整条路线完成信号，主循环仍按子目标进度推进。
    finished: bool
    # 当前观测区域的地标标签。
    landmark_label: str
    # 模型自报置信度，范围 0～1。
    confidence: float
    # 模型决策或安全检查的文字原因。
    reason: str
    grounding: dict[str, Any] | None = None


# 局部规划结果，包含是否放行、目标位姿、轨迹预览和拒绝原因。
@dataclass
class SafeMotion:
    # 局部安全检查是否放行。
    accepted: bool
    # 放行后的目标位姿，拒绝时为空。
    target: PoseState | None
    # 本步直线轨迹采样点，供预览和记录。
    trajectory: list[tuple[float, float, float]]
    # 估计的障碍距离，单位为米。
    clearance_m: float | None
    # 模型决策或安全检查的文字原因。
    reason: str
    # 候选航点的整数像素坐标。
    pixel_uv: tuple[int, int] | None = None
