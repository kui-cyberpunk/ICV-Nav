"""Check coordinate transforms independently of the simulator and planner."""
import unittest

import numpy as np

from icv_nav.ego_planner_client import (
    airsim_frd_ned_to_ros_flu_enu,
    enu_to_ned_position,
    ned_to_enu_position,
)
from icv_nav.ego_planner_client import _quat_to_matrix


class EGOCoordinateTests(unittest.TestCase):
    def test_position_round_trip(self):
        ned = np.array([12.5, -3.0, -4.2])
        np.testing.assert_allclose(enu_to_ned_position(ned_to_enu_position(ned)), ned)

    def test_identity_frd_ned_becomes_north_facing_flu_enu(self):
        q = airsim_frd_ned_to_ros_flu_enu((0.0, 0.0, 0.0, 1.0))
        rotation = _quat_to_matrix(q)
        # ROS body-forward points north (+ENU y); body-left points west (-ENU x); up stays up.
        np.testing.assert_allclose(rotation[:, 0], [0.0, 1.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(rotation[:, 1], [-1.0, 0.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, 1.0], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
