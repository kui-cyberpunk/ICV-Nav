"""Set the CityEnviron pose before takeoff without loading target annotations."""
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
            raise RuntimeError("The active scene is not CityEnviron. Simulator not reset.")
        if client.isApiControlEnabled(vehicle_name=name):
            raise RuntimeError("Another client controls the vehicle. End the previous run first.")
        client.reset()
        # Release just above the calibrated ground and verify the pose after settling.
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
            raise RuntimeError(f"Start {task['start']} unstable or pose error too large. Measured {actual.position}, heading {heading:.1f} deg")
        print(f"Verified start {task['start']}, NED {tuple(round(v, 2) for v in actual.position)} m, heading {heading:.1f} deg.", flush=True)
        return {"start": task["start"], "ned": list(actual.position), "yaw": heading}
    finally:
        backend.close()
