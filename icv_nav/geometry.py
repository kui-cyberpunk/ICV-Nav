"""Quaternion, ray, point-cloud and distance operations. Verify axis signs when calibrating a new camera."""
from __future__ import annotations

import math
import numpy as np


# Normalize in xyzw order and use identity for a zero-length quaternion.
def quat_xyzw(q) -> np.ndarray:
    if hasattr(q, "x_val"):
        a = np.array([q.x_val, q.y_val, q.z_val, q.w_val], dtype=np.float64)
    else:
        a = np.asarray(q, dtype=np.float64).reshape(4)
    n = np.linalg.norm(a)
    return a / n if n > 1e-9 else np.array([0.0, 0.0, 0.0, 1.0])


# Rotate the local vector using a unit quaternion.
def rotate_vector(q_xyzw, vector) -> np.ndarray:
    q = quat_xyzw(q_xyzw)
    xyz, w = q[:3], q[3]
    v = np.asarray(vector, dtype=np.float64)
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


# Keep the original ray length for planar depth conversion.
def camera_ray(u: float, v: float, width: int, height: int, horizontal_fov_deg: float) -> tuple[np.ndarray, float]:
    hfov = math.radians(float(horizontal_fov_deg))
    vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * height / width)
    # Focal length in pixels from the horizontal field of view.
    fx = width / (2.0 * math.tan(hfov / 2.0))
    fy = height / (2.0 * math.tan(vfov / 2.0))
    x = (u - (width - 1) / 2.0) / fx
    y = (v - (height - 1) / 2.0) / fy
    # AirSim camera coordinates use +x forward, +y right and +z down.
    ray = np.array([1.0, x, y], dtype=np.float64)
    norm = float(np.linalg.norm(ray))
    return ray / max(norm, 1e-9), norm


# Sample depth pixels and transform the resulting point cloud into world coordinates.
def depth_cloud_world(depth_m: np.ndarray, camera_position, camera_orientation, horizontal_fov_deg: float, stride: int = 24, max_depth_m: float = 80.0) -> np.ndarray:
    h, w = depth_m.shape[:2]
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth_m[::stride, ::stride].astype(np.float64)
    valid = np.isfinite(z) & (z > 0.25) & (z < max_depth_m)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)
    hfov = math.radians(float(horizontal_fov_deg))
    vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * h / w)
    fx = w / (2.0 * math.tan(hfov / 2.0))
    fy = h / (2.0 * math.tan(vfov / 2.0))
    x_opt = (u - (w - 1) / 2.0) * z / fx
    y_opt = (v - (h - 1) / 2.0) * z / fy
    # Convert pixel offsets to camera forward, right and down before rotating to world axes.
    local = np.stack((z, x_opt, y_opt), axis=-1)[valid]
    # Broadcasting across the frame requires only one camera quaternion normalization.
    return rotate_vector(camera_orientation, local) + np.asarray(camera_position, dtype=np.float64)


def distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def pixel_to_world(u, v, depth_planar_m, observation, horizontal_fov_deg=90.0):
    """Scale the unnormalized ray by planar depth and apply the camera extrinsics."""
    h, w = observation.depth_m.shape
    ray, norm = camera_ray(u, v, w, h, horizontal_fov_deg)
    return (np.asarray(observation.camera_position, dtype=float)
            + rotate_vector(observation.camera_orientation, ray * norm * float(depth_planar_m)))


def world_to_pixel(point, observation, horizontal_fov_deg=90.0):
    """Return (u, v, forward depth) in the camera frame, or None for a point behind the camera."""
    q = quat_xyzw(observation.camera_orientation).copy()
    q[:3] *= -1
    p = rotate_vector(q, np.asarray(point) - np.asarray(observation.camera_position))
    if p[0] <= .05:
        return None
    h, w = observation.depth_m.shape
    focal = w / (2 * math.tan(math.radians(horizontal_fov_deg) / 2))
    return ((w - 1) / 2 + focal * p[1] / p[0],
            (h - 1) / 2 + focal * p[2] / p[0], float(p[0]))
