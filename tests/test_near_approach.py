"""Test DowntownWest approach geometry, logging and control with synthetic observations."""
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from icv_nav.bev import box_position
from icv_nav.config import PROJECT_ROOT, load_config
from icv_nav.geometry import depth_cloud_world, pixel_to_world
from icv_nav.instance_selection import approach_in_circle, rank_candidates
from icv_nav.loop import _run_navigation
from icv_nav.types import PoseState, Subgoal
from test_goal_manager import observation
from test_model_accounting import model_mock


class DepthTests(unittest.TestCase):
    def test_body_hint_on_canopy_above_background(self):
        obs = observation(depth=35)
        obs.depth_m[6:11, 34:47] = 16
        box, uv = [.25, .05, .75, .95], [.5, 8/60]
        selected = box_position(obs, box, 90, 150, nearby=True, body_uv=uv)
        self.assertAlmostEqual(selected[0], 16)
        ranked = rank_candidates([dict(bbox_norm=box, body_uv=uv)], obs, (0,0,0), 0,
                                 Subgoal("near the umbrella"), 90, 150)
        np.testing.assert_allclose(ranked[0]["ned"], selected)
        self.assertAlmostEqual(box_position(obs, box, 90, 150, nearby=False, body_uv=uv)[0], 35)

    def test_m3_off_ignores_hint_and_uses_plain_bbox_median(self):
        from icv_nav.bev import coarse_tree
        obs = observation(depth=35)
        obs.depth_m[6:11, 34:47] = 16
        box = [.25,.05,.75,.95]
        item = dict(bbox_norm=box, body_uv=[.5,8/60], target_visible=True)
        decision = SimpleNamespace(grounding=item)
        with patch("icv_nav.bev._near_surface", side_effect=AssertionError):
            point = coarse_tree(obs, decision, 90, 150, nearby=True, foreground_refine=False)
            self.assertEqual(point[0], 35)
            obs.depth_m[28:33,38:43] = np.nan
            obs.depth_m[:,20:34] = 8
            ranked = rank_candidates([item], obs, (0,0,0), 0, Subgoal("near the umbrella"),
                                     90, 150, foreground_refine=False)
            np.testing.assert_allclose(ranked[0]['ned'], [35,0,0])
            obs.depth_m[:] = np.nan
            self.assertIsNone(coarse_tree(obs, decision, 90, 150, foreground_refine=False))

    def test_narrow_pole_in_front_of_wall(self):
        obs = observation(depth=14)
        obs.depth_m[19:48, 41] = 12
        point = box_position(obs, [.25,.15,.75,.85], 90, 150, nearby=True)
        self.assertAlmostEqual(point[0], 12)
        self.assertGreater(point[1], 0)

    def test_small_object_hint_above_floor(self):
        obs = observation(depth=29)
        obs.depth_m[34:39, 39:41] = 23
        obs.depth_m[42:55, :] = 18
        point = box_position(obs, [.43,.53,.56,.88], 90, 150, nearby=True,
                             body_uv=[39/80,36/60])
        self.assertAlmostEqual(point[0], 23)

    def test_background_through_gaps(self):
        obs = observation(depth=110)
        obs.depth_m[20:41, 33:36] = 38
        point = box_position(obs, [.4,.2,.6,.8], 90, 150, nearby=True)
        self.assertAlmostEqual(point[0], 38)
        self.assertLess(point[1], 0)

    def test_no_nearest_pixel_or_unmeasured_point(self):
        obs = observation(depth=30)
        obs.depth_m[20,35] = .8
        self.assertAlmostEqual(box_position(obs, [.4,.2,.6,.8], 90, 150, nearby=True)[0], 30)
        obs.depth_m[:] = 200
        self.assertIsNone(box_position(obs, [.4,.2,.6,.8],90,150,nearby=True))

    def test_vectorized_cloud_equals_per_pixel_projection(self):
        obs = observation()
        obs.camera_position = (4.,-5.,-1.)
        obs.camera_orientation = (.3,.1,.7,.5)
        obs.depth_m[::9,::12] = 0
        obs.depth_m[0,3] = 150
        obs.depth_m[3,0] = np.nan
        actual = depth_cloud_world(obs.depth_m, obs.camera_position, obs.camera_orientation, 83, 3, 80)
        expected = [pixel_to_world(x,y,float(obs.depth_m[y,x]),obs,83)
                    for y in range(0,61,3) for x in range(0,81,3) if .25 < obs.depth_m[y,x] < 80]
        np.testing.assert_allclose(actual, expected, atol=1e-10)


class ApproachTests(unittest.TestCase):
    def test_open_ray_remains_straight(self):
        obs = observation((1,2,-3),100)
        goal, meta = approach_in_circle(obs, obs.pose.position, (16,2,8), 8, 90, {})
        np.testing.assert_allclose(goal, (8,2,-3))
        self.assertAlmostEqual(meta['arc_deg'],0)

    def test_trunk_causes_one_offset_goal_inside_circle(self):
        obs = observation((0,0,-2),80)
        obs.depth_m[:,34:40] = 5
        center = (13.,0.)
        goal, meta = approach_in_circle(obs, obs.pose.position, center, 5, 90, {})
        self.assertAlmostEqual(math.dist(goal[:2],center), 5)
        self.assertGreater(goal[1],0)
        self.assertGreater(meta['selected_gap_m'],meta['straight_gap_m'])
        self.assertEqual(goal[2], -2)

    def test_crowded_view_still_returns_an_ego_destination(self):
        obs = observation(depth=1.)
        goal, _ = approach_in_circle(obs, obs.pose.position, (18,0), 3., 90, {})
        self.assertAlmostEqual(math.hypot(goal[0]-18,goal[1]),3.)

    def test_only_decision_uses_hint_no_world_labels(self):
        obs = observation(depth=16)
        goal = Subgoal("Approach the umbrella on the right", goal_type="near_object",heading_deg=90)
        items = [dict(bbox_norm=[.2,.2,.4,.8]), dict(bbox_norm=[.45,.2,.55,.8])]
        ranked = rank_candidates(items, obs, (0,0,0), -90, goal, 90, 150)
        self.assertEqual(ranked[0]['bbox_norm'],items[1]['bbox_norm'])


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("evidence", PROJECT_ROOT/'scripts/selection_evidence.py')
        cls.ev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ev)

    def test_overlap_rules_preserve_unknowns_and_wrong_ids(self):
        def hits(**labels):
            actors = {key:dict(category=value,x=0,y=0,z=0,ex=1,ey=1,ez=1) for key,value in labels.items()}
            return self.ev.match_instance(actors,(0,0,0),"bench")
        self.assertEqual(hits(other='bench', tree='tree')['actor'],'other')
        self.assertEqual(hits(other='bench',tree='tree')['overlap'],['other','tree'])
        self.assertNotIn('actor', hits(a='bench',b='bench'))
        self.assertNotIn('actor', hits(a='bench',b='fountain'))
        self.assertNotIn('actor', hits(b='tree'))


class LoopReplayTests(unittest.TestCase):
    def run_near(self, method, radius, *, drift=0., depth=16.):
        with tempfile.TemporaryDirectory() as tmp:
            cfg=load_config(PROJECT_ROOT/'configs/ue_ego.yaml')
            cfg['results_dir']=tmp
            cfg['navigation'].update(cache_routes=False,directional_search=False)
            cfg['vlm']['max_requests']=8
            model=model_mock(limit=8)
            target=dict(bbox_norm=[.4,.4,.6,.6], body_uv=[.5,.5])
            visual=dict(u_norm=.5,v_norm=.5,lookahead_m=3,subgoal_reached=False,confidence=.8,
                        grounding=dict(target_visible=True,top_visible=True,**target),candidates=[target])
            goal=dict(label="Fly near the target",goal_type="near_object",arrival_radius_m=radius)
            create=model.client.chat.completions.create
            usage=create.return_value.usage
            create.side_effect=[SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=json.dumps(data)))],usage=usage) for data in [dict(subgoals=[goal]),visual,visual]]
            class Simulator:
                physical_flight=True
                connection_info={}
                position=(0.,0.,-3.)
                moves=[]
                def observe(self): return observation(self.position, depth-self.position[0])
                def _pose_state(self):
                    return PoseState((self.position[0]+drift,0.,-3.),(0.,0.,0.,1.))
                def follow_track_sample(self,t,*,arrival_circle):
                    self.position=tuple(t.position)
                    self.moves.append((self.position, arrival_circle))
                    return True,dict(actual_position=list(t.position),collision=False)
                def tracking_velocity(self):return (0.,0.,0.)
                def stop_tracking(self):pass
            def plan(obs,goal,*a,**kw):
                return SimpleNamespace(waypoint_ned=goal,trajectory_id=1,step_distance_m=1.,
                                       point_count=10,commands_seen=1)
            sim=Simulator()
            planner=SimpleNamespace(info={},plan=plan)
            with patch.dict(os.environ, UAV_INSTANCE_METHOD=method),patch('icv_nav.loop.OpenAICompatibleVLM',return_value=model):
                path=_run_navigation(cfg,0,"Fly near the target",None,3,None,session=(sim,planner))
                result=json.loads(path.read_text(encoding='utf8'))
            return result,sim.moves

    def test_abc_same_acceptance_and_recording(self):
        for method in 'ABC':
            for radius in (None,5.):
                with self.subTest(method=method, radius=radius):
                    r,moves=self.run_near(method,radius)
                    req=radius or 10.
                    self.assertTrue(r['route_completed'])
                    self.assertEqual(len(moves),1)
                    self.assertEqual(moves[0][1][1],req-1)
                    self.assertEqual(r['steps'][0]['arrival_radius_m'],req)
                    audit=r['steps'][0]['instance_selection']
                    self.assertEqual(audit['camera_ned_m'],[0.,0.,-3.])
                    self.assertEqual(audit['depth_size_wh'],[81,61])
                    self.assertAlmostEqual(audit['sample_depth_planar_m'],16.)
                    self.assertEqual(r['vlm']['request_attempts'],3)

    def test_d_reviews_even_when_already_inside(self):
        result, moves = self.run_near("D", None, depth=9.8)
        self.assertTrue(result["route_completed"])
        self.assertFalse(moves)
        first, second = result["steps"]
        self.assertEqual(first["execution"]["status"], "awaiting_instance_review")
        gate = second["instance_selection"]["gate_info"]
        self.assertEqual(gate["review_decision"], "single_candidate")
        review, = result["instance_reviews"]
        for key, value in gate.items():
            self.assertEqual(review[key], value)

    def test_m3_switch_controls_depth_margin_and_arc(self):
        for value in (None, "1", "0"):
            with self.subTest(value=value), patch.dict(os.environ):
                if value is None:
                    os.environ.pop("UAV_NEAR_APPROACH", None)
                else:
                    os.environ["UAV_NEAR_APPROACH"] = value
                with patch("icv_nav.loop.approach_in_circle", wraps=approach_in_circle) as arc:
                    result, moves = self.run_near("D", None)
                enabled = value != "0"
                self.assertTrue(result["route_completed"])
                self.assertEqual(arc.call_count, int(enabled))
                self.assertEqual("near_approach" in result["steps"][0], enabled)
                for step in result["steps"]:
                    self.assertIs(step["near_approach_enabled"], enabled)
                self.assertEqual(len(moves), 1)
                self.assertEqual(moves[0][1][1], 9. if enabled else 10.)
                self.assertEqual(result['steps'][0]['instance_selection']['depth_method'],
                                 'foreground_v4' if enabled else 'center_median')
                if not enabled:
                    np.testing.assert_allclose(moves[0][0], (7., 0., -3.))

    def test_already_inside_and_current_position_after_decision(self):
        r,moves=self.run_near('A',None,depth=9.8)
        self.assertTrue(r['route_completed'])
        self.assertFalse(moves)
        r,moves=self.run_near('B',None,depth=9.8,drift=-.6)
        self.assertEqual(len(moves),1)
        self.assertAlmostEqual(r['steps'][0]['arrival_check_ned'][0],-.6)
        self.assertTrue(r['route_completed'])
