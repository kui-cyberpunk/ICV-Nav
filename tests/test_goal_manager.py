"""Test goal geometry with synthetic data independently of the model and simulator."""
import unittest
from dataclasses import replace
import numpy as np
from icv_nav.types import PoseState, Observation, Subgoal, WaypointDecision
from icv_nav.goal_manager import GoalManager, crown_point
from icv_nav.geometry import pixel_to_world, world_to_pixel
from icv_nav.safety import SafeLocalPlanner


def observation(position=(0,0,0), depth=10):
    return Observation(np.ones((61,81,3),dtype=np.uint8)*80,
        np.ones((61,81),dtype=np.float32)*depth,
        PoseState(position,(0,0,0,1)), position,(0,0,0,1),0)


def decision(**kw):
    args=dict(u_norm=.5,v_norm=.5,lookahead_m=6,subgoal_reached=False,
              finished=False,landmark_label='tree',confidence=.9,reason='test double')
    args.update(kw)
    return WaypointDecision(**args)


class GoalTests(unittest.TestCase):
    def test_projection_roundtrip_with_camera_extrinsics(self):
        obs=replace(observation(),camera_position=(2,3,4),camera_orientation=(0,0,.70710678,.70710678))
        p=pixel_to_world(50,20,10,obs)
        u,v,z=world_to_pixel(p,obs)
        np.testing.assert_allclose([u,v,z],[50,20,10],atol=1e-6)
        self.assertGreater(p[1],12)

    def test_world_goal_does_not_follow_drone_or_reuse_pixel(self):
        g=GoalManager()
        locked=g.acquire(observation(),decision(),Subgoal('road'),0,0)
        moved=observation((2,0,0))
        self.assertEqual(g.reuse(moved,0,1).position,locked.position)
        self.assertIsNone(g.reuse(moved,1,1))
        self.assertIsNone(g.reuse(moved,0,3))
        self.assertEqual(g.last_reason,'goal_expired')

    def test_top_plus_five_metres_uses_ned_and_rejects_clipped_top(self):
        g=GoalManager()
        sub=Subgoal('first tree',goal_type='above_object',clearance_m=5)
        grounding=dict(target_visible=True,top_visible=True,bbox_norm=[.2,.2,.8,.8],anchor_uv=[.5,.22])
        d=decision(grounding=grounding)
        goal=g.acquire(observation(),d,sub,0,0)
        self.assertIsNotNone(goal)
        self.assertAlmostEqual(goal.position[2],goal.anchor_position[2]-5)
        bad=dict(grounding,bbox_norm=[.2,0,.8,.8])
        self.assertIsNone(g.acquire(observation(),decision(grounding=bad),sub,0,1))
        self.assertIn('truncated',g.last_reason)
        self.assertIsNone(g.acquire(observation(depth=4000),d,sub,0,1))
        self.assertIn('insufficient depth',g.last_reason)

    def test_inside_radius_below_confirmed_crown_is_insufficient(self):
        manager = GoalManager()
        sub = Subgoal("above the treetop", goal_type="above_object")
        grounding = dict(target_visible=True, top_visible=True,
                         bbox_norm=[.2,.2,.8,.8], anchor_uv=[.5,.22])
        goal = manager.acquire(observation(), decision(grounding=grounding), sub, 0, 0)
        x,y,z = goal.anchor_position
        self.assertFalse(manager.reached(observation((x,y,z+1)), 0))
        self.assertTrue(manager.reached(observation((x,y,z-1)), 0))

    def test_first_view_near_frame_edge_is_coarse_only(self):
        data = dict(target_visible=True, top_visible=True, bbox_norm=[.44,.02,.73,.70],
                    anchor_uv=[.57,.06])
        coarse = crown_point(observation(),data,90,80,coarse=True)
        self.assertLess(coarse[2],0)
        with self.assertRaises(ValueError):
            crown_point(observation(),data,90,80)
        with self.assertRaises(ValueError):
            crown_point(observation(depth=float('nan')),data,90,80,coarse=True)

    def test_refresh_does_not_silently_switch_object(self):
        g=GoalManager()
        sub=Subgoal('tree',goal_type='above_object',clearance_m=5)
        d=decision(grounding=dict(target_visible=True,top_visible=True,bbox_norm=[.2,.2,.8,.8],anchor_uv=[.5,.22]))
        first=g.acquire(observation(),d,sub,0,0)
        self.assertIsNone(g.acquire(observation(depth=30),d,sub,0,3))
        self.assertIs(g.active,first)

    def test_new_obstacle_invalidates_previously_clear_world_path(self):
        planner=SafeLocalPlanner({'max_step_m':2,'clearance_margin_m':.5,'max_depth_m':80})
        obs=observation()
        self.assertTrue(planner.plan_to_world(obs,obs.pose,(10,0,0)).accepted)
        blocked=observation(depth=.3)
        self.assertFalse(planner.plan_to_world(blocked,blocked.pose,(10,0,0)).accepted)
        unknown=observation(depth=float('nan'))
        self.assertFalse(planner.plan_to_world(unknown,unknown.pose,(10,0,0)).accepted)
        out_of_range=observation(depth=4000)
        self.assertFalse(planner.plan_to_world(out_of_range,out_of_range.pose,(10,0,0)).accepted)
        self.assertFalse(planner.plan_to_world(obs,obs.pose,(0,0,-10)).accepted)


if __name__=='__main__': unittest.main()
