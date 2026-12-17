# EGO-Planner bridge

The [uav_vln_ego_bridge](uav_vln_ego_bridge/) catkin package connects the [Python controller](../icv_nav/ego_planner_client.py) to ROS 1. The controller sends odometry, a local point cloud and a goal over TCP. The bridge publishes the corresponding ROS messages and returns trajectory samples.

## Simulation environment

The flight harness uses Ubuntu 20.04 under WSL, ROS Noetic, a catkin workspace at `/opt/uav/ego_ws`, EGO-Planner, and its message packages including `quadrotor_msgs`. The original planner integration uses a rolling cloud map and a goal acknowledgement on `/uav_vln/ego_goal_ack` of type `std_msgs/UInt32`. The external planner modifications and simulator assets are not bundled. Check these interfaces before attempting a live reproduction with another planner build.

1. Place `uav_vln_ego_bridge` in the workspace's `src/` directory alongside the compatible planner and build with catkin.
2. Source `/opt/ros/noetic/setup.bash` and `/opt/uav/ego_ws/devel/setup.bash`. Verify that `rospack find uav_vln_ego_bridge` locates this package.
3. Check the planner options in [ue_ego.yaml](../configs/ue_ego.yaml) or [cityenviron_ego.yaml](../configs/cityenviron_ego.yaml). With `auto_start` enabled, the Python client sources both setup files and runs [ego_uav.launch](uav_vln_ego_bridge/launch/ego_uav.launch). The default TCP port is 8765.

On Windows the launchers expect a sibling `UAV/` directory containing the simulator installations and `AirSim/{Cosys-AirSim,Microsoft-AirSim}/PythonClient`. Edit the launcher paths and the YAML `simulator.client_source` fields if your layout differs. The [local tests](../README.md#quick-start) run independently of this setup.
