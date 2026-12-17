# 几何计算。处理四元数、像素射线、深度点云和三维距离。坐标符号沿用当前实现，仍需实测校准。
from __future__ import annotations

import math
import numpy as np


# 将四元数转成 xyzw 顺序并归一化，零长度时回退为单位姿态。
def quat_xyzw(q) -> np.ndarray:
    if hasattr(q, "x_val"):
        a = np.array([q.x_val, q.y_val, q.z_val, q.w_val], dtype=np.float64)
    else:
        a = np.asarray(q, dtype=np.float64).reshape(4)
    n = np.linalg.norm(a)
    return a / n if n > 1e-9 else np.array([0.0, 0.0, 0.0, 1.0])


# 利用单位四元数旋转三维向量，将局部方向转换到另一坐标系。
def rotate_vector(q_xyzw, vector) -> np.ndarray:
    q = quat_xyzw(q_xyzw)
    xyz, w = q[:3], q[3]
    v = np.asarray(vector, dtype=np.float64)
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


# 根据像素和视场角计算单位射线，同时返回归一化前的长度供深度换算使用。
def camera_ray(u: float, v: float, width: int, height: int, horizontal_fov_deg: float) -> tuple[np.ndarray, float]:
    hfov = math.radians(float(horizontal_fov_deg))
    vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * height / width)
    # 用水平视场角和图像宽度计算等效焦距，单位为像素。
    fx = width / (2.0 * math.tan(hfov / 2.0))
    fy = height / (2.0 * math.tan(vfov / 2.0))
    x = (u - (width - 1) / 2.0) / fx
    y = (v - (height - 1) / 2.0) / fy
    # AirSim相机局部轴：前为+x、图像右为+y、图像下为+z。
    ray = np.array([1.0, x, y], dtype=np.float64)
    norm = float(np.linalg.norm(ray))
    return ray / max(norm, 1e-9), norm


# 间隔采样深度像素，过滤无效深度，投影成局部点云，再变换到世界坐标。
def depth_cloud_world(depth_m: np.ndarray, camera_position, camera_orientation, horizontal_fov_deg: float, stride: int = 24, max_depth_m: float = 80.0) -> np.ndarray:
    h, w = depth_m.shape[:2]
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth_m[::stride, ::stride].astype(np.float64)
    # 去掉无穷值、无效深度及过远点。
    valid = np.isfinite(z) & (z > 0.25) & (z < max_depth_m)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)
    hfov = math.radians(float(horizontal_fov_deg))
    vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * h / w)
    fx = w / (2.0 * math.tan(hfov / 2.0))
    fy = h / (2.0 * math.tan(vfov / 2.0))
    x_opt = (u - (w - 1) / 2.0) * z / fx
    y_opt = (v - (h - 1) / 2.0) * z / fy
    # 将光学像素坐标映射到前/右/下相机坐标，随后旋转到世界坐标。
    local = np.stack((z, x_opt, y_opt), axis=-1)[valid]
    # np.cross 支持逐行广播，整帧只需归一化一次相机姿态。
    return rotate_vector(camera_orientation, local) + np.asarray(camera_position, dtype=np.float64)


# 计算两个坐标之间的欧氏距离。
def distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def pixel_to_world(u, v, depth_planar_m, observation, horizontal_fov_deg=90.0):
    """平面深度乘未归一化射线；使用相机外参而不是无人机机身位姿。"""
    h, w = observation.depth_m.shape
    ray, norm = camera_ray(u, v, w, h, horizontal_fov_deg)
    return (np.asarray(observation.camera_position, dtype=float)
            + rotate_vector(observation.camera_orientation, ray * norm * float(depth_planar_m)))


def world_to_pixel(point, observation, horizontal_fov_deg=90.0):
    """世界点投影回当前相机；返回(u,v,相机前向平面深度)，背后点返回None。"""
    q = quat_xyzw(observation.camera_orientation).copy()
    q[:3] *= -1
    p = rotate_vector(q, np.asarray(point) - np.asarray(observation.camera_position))
    if p[0] <= .05:
        return None
    h, w = observation.depth_m.shape
    focal = w / (2 * math.tan(math.radians(horizontal_fov_deg) / 2))
    return ((w - 1) / 2 + focal * p[1] / p[0],
            (h - 1) / 2 + focal * p[2] / p[0], float(p[0]))
