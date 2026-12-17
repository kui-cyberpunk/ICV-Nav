#!/usr/bin/env python3
"""TCP/ROS1 bridge for RGB-D point clouds, AirSim odometry, and EGO waypoints."""
import base64
import json
import socket
import threading
import time
import zlib

import numpy as np
import rospy
from ego_planner.msg import Bspline
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from quadrotor_msgs.msg import PositionCommand
from sensor_msgs import point_cloud2
from sensor_msgs.msg import PointField, PointCloud2
from std_msgs.msg import Header, UInt32


class EgoTcpBridge:
    def __init__(self):
        self.port = int(rospy.get_param("~port", 8765))
        self.token = str(rospy.get_param("~auth_token"))
        self.bind_address = str(rospy.get_param("~bind_address", "0.0.0.0"))
        self.plan_lock = threading.Lock()
        self.condition = threading.Condition()
        self.latest_trajectory_id = None
        self.latest_goal_ack = None
        self.request_sequence = 0
        self.commands = []
        self.tracking_id = None
        self.tracking_baseline = None
        self.odom_pub = rospy.Publisher(rospy.get_param("~odom_topic", "/grid_map/odom"), Odometry, queue_size=1)
        self.cloud_pub = rospy.Publisher(rospy.get_param("~cloud_topic", "/grid_map/cloud"), PointCloud2, queue_size=1)
        self.goal_pub = rospy.Publisher(rospy.get_param("~goal_topic", "/waypoint_generator/waypoints"), Path, queue_size=1)
        rospy.Subscriber(rospy.get_param("~bspline_topic", "/planning/bspline"), Bspline, self._on_bspline, queue_size=10)
        rospy.Subscriber(rospy.get_param("~position_command_topic", "/position_cmd"), PositionCommand, self._on_command, queue_size=100)
        self.goal_ack_sub = rospy.Subscriber("/uav_vln/ego_goal_ack", UInt32, self._on_goal_ack, queue_size=10)
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((self.bind_address, self.port))
        self.server.listen(4)
        self.server.settimeout(0.5)
        self.thread = threading.Thread(target=self._serve, name="ego-tcp-accept", daemon=True)
        self.thread.start()
        rospy.loginfo("UAV-VLN EGO TCP bridge listening on %s:%d", self.bind_address, self.port)
        rospy.on_shutdown(self.close)

    def _on_bspline(self, msg):
        with self.condition:
            self.latest_trajectory_id = int(msg.traj_id)
            self.condition.notify_all()

    def _on_goal_ack(self, msg):
        with self.condition:
            self.latest_goal_ack = int(msg.data)
            self.condition.notify_all()

    def _on_command(self, msg):
        with self.condition:
            self.commands.append({
                "trajectory_id": int(msg.trajectory_id),
                "flag": int(msg.trajectory_flag),
                "received_at": time.monotonic(),
                "position": [float(msg.position.x), float(msg.position.y), float(msg.position.z)],
            })
            if len(self.commands) > 400:
                self.commands = self.commands[-200:]
            self.condition.notify_all()

    def _serve(self):
        while not rospy.is_shutdown():
            try:
                conn, _ = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        with conn:
            conn.settimeout(15.0)
            try:
                with conn.makefile("rb") as stream:
                    raw = stream.readline(96 * 1024 * 1024)
                if not raw:
                    return
                request = json.loads(raw.decode("utf-8"))
                if request.get("token") != self.token:
                    self._reply(conn, {"ok": False, "error": "bridge token mismatch"})
                    return
                op = request.get("op")
                if op == "ping":
                    self._reply(conn, {"ok": True, "service": "uav_vln_ego_bridge", "protocol": 2})
                    return
                if op == "shutdown":
                    self._reply(conn, {"ok": True, "stopping": True})
                    threading.Timer(0.2, lambda: rospy.signal_shutdown("requested by owning loop")).start()
                    return
                if op not in {"plan", "track"}:
                    self._reply(conn, {"ok": False, "error": "unsupported operation"})
                    return
                with self.plan_lock:
                    response = self._plan(request)
                self._reply(conn, response)
            except Exception as exc:  # transport errors are returned to the Windows loop
                try:
                    self._reply(conn, {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})
                except Exception:
                    pass

    @staticmethod
    def _reply(conn, payload):
        conn.sendall((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))

    def _plan(self, request):
        request_id = str(request.get("request_id", ""))
        position = np.asarray(request["position_enu"], dtype=np.float64).reshape(3)
        orientation = np.asarray(request["orientation_xyzw"], dtype=np.float64).reshape(4)
        target = np.asarray(request["target_enu"], dtype=np.float64).reshape(3)
        point_bytes = zlib.decompress(base64.b64decode(request["cloud_zlib_b64"]))
        cloud = np.frombuffer(point_bytes, dtype="<f4")
        if cloud.size % 3:
            raise ValueError("point cloud byte length is not Nx3 float32")
        cloud = cloud.reshape((-1, 3))
        if not len(cloud) or not np.isfinite(cloud).all():
            raise ValueError("no finite RGB-D points received")
        if not np.isfinite(position).all() or not np.isfinite(target).all() or not np.isfinite(orientation).all():
            raise ValueError("pose or target contains a non-finite value")

        tracking_id = request.get("tracking_id") if request.get("op") == "track" else None
        if request.get("op") == "track" and not tracking_id:
            raise ValueError("tracking_id is required")
        now = rospy.Time.now()
        odom = Odometry()
        odom.header = Header(stamp=now, frame_id="world")
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = map(float, position)
        (odom.pose.pose.orientation.x, odom.pose.pose.orientation.y,
         odom.pose.pose.orientation.z, odom.pose.pose.orientation.w) = map(float, orientation)
        if tracking_id:
            velocity = np.asarray(request["velocity_enu"], dtype=float).reshape(3)
            if not np.isfinite(velocity).all():
                raise ValueError("velocity must be finite")
            odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z = map(float, velocity)
        cloud_header = Header(stamp=now, frame_id="world")
        fields = [PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                  PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                  PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1)]
        cloud_msg = point_cloud2.create_cloud(cloud_header, fields, cloud.tolist())
        # The first TCP request can arrive before ROS subscribers finish connecting.
        # Wait for odometry, cloud and goal subscribers before publishing the snapshot.
        connection_deadline = time.monotonic() + 5.0
        while (time.monotonic() < connection_deadline and not rospy.is_shutdown()
               and (self.odom_pub.get_num_connections() == 0
                    or self.cloud_pub.get_num_connections() == 0
                    or self.goal_pub.get_num_connections() == 0
                    or self.goal_ack_sub.get_num_connections() == 0)):
            time.sleep(0.05)
        if (self.odom_pub.get_num_connections() == 0
                or self.cloud_pub.get_num_connections() == 0
                or self.goal_pub.get_num_connections() == 0
                or self.goal_ack_sub.get_num_connections() == 0):
            return {"ok": False, "request_id": request_id,
                    "error": "EGO ROS goal, acknowledgement, odometry, or cloud topics are not connected"}
        if tracking_id:
            self.odom_pub.publish(odom)
            self.cloud_pub.publish(cloud_msg)
            return self._track(request_id, tracking_id, target, len(cloud))
        self.tracking_id = None
        for _ in range(6):
            odom.header.stamp = rospy.Time.now()
            cloud_msg.header.stamp = odom.header.stamp
            self.odom_pub.publish(odom)
            self.cloud_pub.publish(cloud_msg)
            time.sleep(0.08)
        # Let the occupancy map consume this cloud before submitting the goal.
        time.sleep(0.20)

        # Record the trajectory baseline and wait for the FSM to acknowledge this goal.
        with self.condition:
            before_id = self.latest_trajectory_id
            self.commands.clear()
            self.request_sequence = (self.request_sequence + 1) & 0xFFFFFFFF
            request_sequence = self.request_sequence
            self.latest_goal_ack = None

        goal = Path()
        goal.header = Header(seq=request_sequence, stamp=rospy.Time.now(), frame_id="world")
        pose = PoseStamped()
        pose.header = goal.header
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, target)
        pose.pose.orientation.w = 1.0
        goal.poses = [pose]
        timeout = min(30.0, max(2.0, float(request.get("timeout_s", 10.0))))
        deadline = time.monotonic() + timeout
        self.goal_pub.publish(goal)

        with self.condition:
            while (self.latest_goal_ack != request_sequence and not rospy.is_shutdown()
                   and time.monotonic() < deadline):
                self.condition.wait(timeout=0.05)
            if self.latest_goal_ack != request_sequence:
                return {"ok": False, "request_id": request_id,
                        "error": "EGO FSM did not acknowledge this goal sequence before timeout"}

        min_lookahead = max(0.25, float(request.get("min_lookahead_m", 3.0)))
        min_lookahead = min(min_lookahead, max(0.25, float(np.linalg.norm(target - position))))
        short_sample_since = None
        max_step = max(min_lookahead, float(request.get("max_step_m", 5.0)))
        new_id = None
        selected = None
        seen = 0
        while time.monotonic() < deadline and not rospy.is_shutdown():
            with self.condition:
                if self.latest_trajectory_id is not None and self.latest_trajectory_id != before_id:
                    new_id = self.latest_trajectory_id
                    commands = [c for c in self.commands if c["trajectory_id"] == new_id]
                    seen = len(commands)
                    valid = [c for c in commands if c["flag"] == 1]
                    distances = [(float(np.linalg.norm(np.asarray(c["position"]) - position)), c) for c in valid]
                    in_range = [(d, c) for d, c in distances if min_lookahead <= d <= max_step]
                    if in_range:
                        selected = min(in_range, key=lambda item: item[0])[1]
                        break
                    # If the target or local horizon is shorter, use the furthest actual spline sample
                    # between 0.5 m and the configured single-command limit.
                    shorter = [(d, c) for d, c in distances if 0.5 <= d < min_lookahead and d <= max_step]
                    if shorter and short_sample_since is None:
                        short_sample_since = time.monotonic()
                    if not shorter:
                        short_sample_since = None
                    if shorter and (time.monotonic() - short_sample_since >= 0.25
                                    or time.monotonic() + 0.05 >= deadline):
                        selected = max(shorter, key=lambda item: item[0])[1]
                        break
                self.condition.wait(timeout=0.05)

        if selected is None:
            return {"ok": False, "request_id": request_id,
                    "error": "EGO did not publish a fresh feasible trajectory waypoint before timeout",
                    "trajectory_id": new_id, "position_commands_seen": seen}
        waypoint = selected["position"]
        step_distance = float(np.linalg.norm(np.asarray(waypoint) - position))
        return {"ok": True, "request_id": request_id, "trajectory_id": new_id,
                "waypoint_enu": waypoint, "step_distance_m": step_distance,
                "target_enu": target.tolist(), "point_count": int(len(cloud)),
                "position_commands_seen": seen}

    def _track(self, request_id, tracking_id, target, point_count):
        if tracking_id != self.tracking_id:
            with self.condition:
                self.tracking_baseline = self.latest_trajectory_id
                self.commands.clear()
                self.request_sequence = (self.request_sequence + 1) & 0xFFFFFFFF
                self.latest_goal_ack = None
                self.tracking_id = tracking_id
            goal = Path()
            goal.header = Header(seq=self.request_sequence, stamp=rospy.Time.now(), frame_id="world")
            pose = PoseStamped()
            pose.header = goal.header
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, target)
            pose.pose.orientation.w = 1.0
            goal.poses = [pose]
            # Refresh the cloud without resubmitting the same goal.
            time.sleep(0.12)
            self.goal_pub.publish(goal)

        with self.condition:
            command = next((item for item in reversed(self.commands)
                            if item["trajectory_id"] == self.latest_trajectory_id), None)
            if (self.latest_goal_ack != self.request_sequence or command is None
                    or command["trajectory_id"] == self.tracking_baseline
                    or command["flag"] != 1 or time.monotonic() - command["received_at"] > 0.35):
                return {"ok": False, "request_id": request_id,
                        "status": "tracking_pending", "error": "Waiting for a fresh EGO trajectory setpoint"}
            return {"ok": True, "request_id": request_id,
                    "trajectory_id": command["trajectory_id"], "waypoint_enu": command["position"],
                    "point_count": point_count, "position_commands_seen": 1}

    def close(self):
        try:
            self.server.close()
        except Exception:
            pass


if __name__ == "__main__":
    rospy.init_node("ego_tcp_bridge")
    bridge = EgoTcpBridge()
    rospy.spin()
