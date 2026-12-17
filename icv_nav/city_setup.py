"""CityEnviron 只在起飞前摆放无人机，导航不读取评测目标。"""
import math
import time

from .direct_backend import create_backend
from .experiment_sheet import city_tasks


def place_start(simulator_cfg, sheet_task):
    task = city_tasks()[sheet_task]
    ned, yaw = task["ned"], task["yaw"]
    backend = create_backend(simulator_cfg)
    try:
        backend.open()
        client, air, name = backend.client, backend.airsim, backend.vehicle_name
        if not client.simListSceneObjects("CityEnviron_NPCVehicleManager"):
            raise RuntimeError("当前地图不是 CityEnviron，未重置仿真。")
        if client.isApiControlEnabled(vehicle_name=name):
            raise RuntimeError("当前有程序正在控制无人机，请先结束上一趟实验。")
        client.reset()
        # 略高于校准地面释放，等模拟器落稳后回读真实起点。
        x, y, z = ned
        pose = air.Pose(air.Vector3r(x, y, z - 0.5), air.to_quaternion(0, 0, math.radians(yaw)))
        client.simSetVehiclePose(pose, True, vehicle_name=name)
        time.sleep(1.2)
        actual = backend._pose_state()
        heading = backend.heading(actual)
        state = client.getMultirotorState(vehicle_name=name)
        if (state.landed_state != air.LandedState.Landed
                or math.dist(actual.position, ned) > simulator_cfg["pose_tolerance_m"]
                or abs((heading - yaw + 180) % 360 - 180) > 1):
            raise RuntimeError(f"起点 {task['start']} 未落稳或位姿偏差过大，实测 {actual.position}，航向 {heading:.1f}°")
        print(f"已核对起点 {task['start']}，NED {tuple(round(v, 2) for v in actual.position)} 米，航向 {heading:.1f}°。", flush=True)
        return {"start": task["start"], "ned": list(actual.position), "yaw": heading}
    finally:
        backend.close()
