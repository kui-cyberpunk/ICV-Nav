"""Exercise the full navigation loop with synthetic observations and mock model decisions."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from icv_nav.config import load_config, PROJECT_ROOT
from icv_nav.loop import relative_destination, run_instruction
from icv_nav.motion import split_motion
from icv_nav.types import PoseState
from test_goal_manager import observation
from test_model_accounting import model_mock


class BackendStub:
    physical_flight=True
    connection_info={'profile':'TEST-STUB-NO-SIMULATOR'}
    def __init__(self):
        self.position=(0,0,0)
        self.depth=40
        self.moves=[]
        self.closed=False
        self.block_after_move=False
    def open(self): pass
    def prepare_navigation(self): pass
    def observe(self):
        return observation(self.position,.3 if self.block_after_move and self.moves else self.depth)
    def move_one_setpoint(self,target):
        self.position=tuple(target.position)
        self.moves.append(self.position)
        return True,{'actual_position':list(self.position),'collision':False}
    def close(self): self.closed=True


class MotionTests(unittest.TestCase):
    def test_body_relative_commands_use_current_heading_and_ned_height(self):
        for command, expected in [
            ("Fly forward 10 m", (0, 10, -3)),
            ("Move backward 2 meters", (0, -2, -3)),
            ("Fly left 3 m", (3, 0, -3)),
            ("Fly right 4 m", (-4, 0, -3)),
            ("Climb 10 m", (0, 0, -13)),
            ("Descend 1.5 m", (0, 0, -1.5)),
        ]:
            with self.subTest(command=command):
                direction, distance, rest = split_motion(command)
                self.assertEqual(rest, "")
                target = relative_destination((0, 0, -3), 90, direction, distance)
                for actual, wanted in zip(target, expected, strict=True):
                    self.assertAlmostEqual(actual, wanted)

    def test_turn_and_climb_leave_the_visual_instruction_intact(self):
        visual = "find the nearest car"
        turn, degrees, tail = split_motion("Turn left 135 degrees, then climb ten meters and " + visual)
        self.assertEqual((turn, degrees), ("turn_left", 135))
        self.assertEqual(split_motion(tail), ("up", 10, visual))
        self.assertEqual(split_motion("Turn around"), ("turn_right", 180, ""))


class LoopTests(unittest.TestCase):
    def run_case(self, folder, event_driven, max_steps=6, budget=20, top=False, blocked=False, api_error=False, object_grounded=False, coarse_first=False, use_ego=False, clearance=None, pending_frames=0, wait_timeout=12, ego_only=False, waypoint=(1.,0.,0.), ego_error=None, elevated_view=False, arrival=None, tracking_depth=35):
        cfg=load_config(PROJECT_ROOT/'configs'/'ue.yaml')
        cfg['results_dir']=folder
        cfg['navigation']['visual_arrival_review'] = arrival is not None
        # Fix each step at 2 m so user settings cannot change the six-move comparison.
        cfg['safety']['max_step_m']=2
        cfg['navigation']['event_driven']=event_driven
        cfg['navigation']['cache_routes']=False
        if object_grounded:
            # The fixed-depth stub has no parallax. Track only the original world point.
            cfg['navigation']['max_goal_steps'] = 20
        if use_ego:
            cfg['planner']={'backend':'ego', 'obstacle_avoidance':'ego_only' if ego_only else 'depth_recheck'}
        cfg['run']['max_blocked_replans']=2
        cfg['vlm']['max_requests']=budget
        cfg['safety']['clearance_margin_m']=.5
        model=model_mock(limit=budget)
        backend=BackendStub()
        backend.block_after_move=blocked
        if object_grounded: backend.depth=8
        if elevated_view:
            cfg['navigation'].update(tree_observation_clearance_m=5, tree_coarse_standoff_m=9, tree_fine_range_m=10)
        if pending_frames:
            cfg['planner']['tracking_wait_timeout_s'] = wait_timeout
            backend.depth = tracking_depth
            cfg['planner']['continuous_coarse_tracking'] = True
            backend.tracking_velocity = lambda: (0,0,0)
            backend.stop_tracking = lambda: None
            backend.follow_track_sample = backend.move_one_setpoint
        replies=[{'subgoals':[{'label':'TEST-treetop' if top else 'TEST-road',
                  'goal_type':'above_object' if top else 'visual','clearance_m':clearance if top else 0}]}]
        grounding=({'target_visible':True,'top_visible':True,'bbox_norm':[.2,.2,.8,.8],
                    'anchor_uv':[.5,.22]} if object_grounded else {'top_visible':False})
        visual=dict(u_norm=.5,v_norm=.5,lookahead_m=6,subgoal_reached=top,
                    confidence=.6 if object_grounded else .9,reason='TEST-STUB-NO-API',grounding=grounding)
        if arrival is not None:
            visual.update(arrived=arrival)
        replies += [visual]*20
        if coarse_first:
            replies[1] = dict(visual, grounding=dict(grounding, top_visible=False))
        create=model.client.chat.completions.create
        template=create.return_value
        from types import SimpleNamespace
        create.side_effect=[SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(r)))],usage=template.usage) for r in replies]
        if api_error:create.side_effect=TimeoutError('TEST-NO-NETWORK')
        fake_ego = None
        if use_ego:
            from types import SimpleNamespace
            class EGOStub:
                info={'host':'TEST-STUB','port':8765}
                def connect(self): pass
                def close(self): pass
                def plan(self, *args, **kwargs):
                    nonlocal pending_frames
                    if pending_frames:
                        from icv_nav.ego_planner_client import EGOTrackingPending
                        pending_frames -= 1
                        raise EGOTrackingPending("waiting")
                    if ego_error:
                        raise ego_error
                    selected = tuple(args[1]) if kwargs.get('tracking_id') else waypoint
                    return SimpleNamespace(waypoint_ned=selected, trajectory_id=7,
                                           step_distance_m=1.0, point_count=12, commands_seen=4)
            fake_ego=EGOStub()
        with patch('icv_nav.loop.create_backend',return_value=backend),patch('icv_nav.loop.OpenAICompatibleVLM',return_value=model):
            ego_patch = patch('icv_nav.loop.EGOPlannerClient',return_value=fake_ego) if use_ego else patch('icv_nav.loop.EGOPlannerClient')
            with ego_patch:
                if api_error:
                    with self.assertRaises(Exception): run_instruction(cfg,0,'TEST-instruction',max_steps=max_steps)
                    output=next(Path(folder).glob('*interactive*.json'))
                else:output=run_instruction(cfg,0,'TEST-instruction',max_steps=max_steps)
        result=json.loads(output.read_text(encoding='utf-8'))
        self.assertTrue(backend.closed)
        return result,backend,model

    def test_observation_point_is_not_tree_success(self):
        with tempfile.TemporaryDirectory() as folder:
            result, _, _ = self.run_case(folder, True, top=True, object_grounded=True, coarse_first=True)
            rows = result["steps"]
            self.assertFalse(rows[0]["decision"].get("grounding", {}).get("top_visible"))
            self.assertNotEqual(rows[0]["execution"]["status"], "within_success_radius")
            self.assertTrue(Path(rows[0]["bev_path"]).is_file())
            self.assertEqual(rows[1]["target_state"]["goal"]["kind"], "visible_top_estimate")
            self.assertTrue(result["route_completed"])

    def test_same_six_moves_use_fewer_queries(self):
        with tempfile.TemporaryDirectory() as old, tempfile.TemporaryDirectory() as new:
            baseline,_,_=self.run_case(old,False)
            improved,backend,_=self.run_case(new,True)
        self.assertEqual(len(backend.moves),6)
        self.assertEqual(baseline['vlm']['request_attempts'],7)
        self.assertEqual(improved['vlm']['request_attempts'],3)
        self.assertEqual(improved['navigation_policy']['model_skipped_steps'],4)
        self.assertFalse(improved['route_completed'])

    def test_cached_goal_still_checks_new_obstacles(self):
        with tempfile.TemporaryDirectory() as folder:
            result,b,_=self.run_case(folder,True,blocked=True)
        self.assertEqual(len(b.moves),1)
        self.assertEqual(result['termination'],'repeated_safety_rejection')
        self.assertEqual(result['vlm']['request_attempts'],3)

    def test_ego_waypoint_enters_existing_depth_safety_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            result, backend, _ = self.run_case(folder, True, max_steps=1, use_ego=True)
        self.assertEqual(len(backend.moves),1)
        self.assertEqual(backend.moves[0],(1.0,0.0,0.0))
        row=result['steps'][0]['local_planner']['ego']
        self.assertEqual(row['status'],'waypoint_received')
        self.assertEqual(row['trajectory_id'],7)
        self.assertIn('depth check passed',result['steps'][0]['safe_plan']['reason'])

    def test_ego_only_executes_vertical_sample_outside_front_camera(self):
        with tempfile.TemporaryDirectory() as folder:
            result, backend, _ = self.run_case(folder, True, max_steps=1, use_ego=True,
                                                ego_only=True, waypoint=(0,0,.9))
        self.assertEqual(backend.moves, [(0,0,.9)])
        self.assertIsNone(result['steps'][0]['safe_plan']['clearance_m'])

    def test_ego_only_never_substitutes_depth_step_on_local_cloud_failure(self):
        from icv_nav.ego_planner_client import EGONoLocalCloud
        with tempfile.TemporaryDirectory() as folder:
            result, backend, _ = self.run_case(folder, True, max_steps=1, use_ego=True,
                ego_only=True, top=True, object_grounded=True, coarse_first=True,
                pending_frames=1, elevated_view=True,
                ego_error=EGONoLocalCloud("no cloud"))
        self.assertEqual(backend.moves, [])
        # Wait for the first trajectory, then exercise the planner's missing-cloud error.
        self.assertEqual(result['steps'][0]['target_state']['goal']['kind'], 'ego_approach')
        self.assertEqual(result['steps'][1]['local_planner']['ego'],
                         {'status': 'rejected', 'reason': 'no cloud'})
        self.assertEqual(result['termination'], 'repeated_safety_rejection')

    def test_model_cannot_claim_tree_top_success_without_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            result,b,_=self.run_case(folder,True,top=True)
        self.assertEqual(len(b.moves),0)
        self.assertFalse(result['route_completed'])
        self.assertEqual(result['subgoals_confirmed'],0)

    def test_above_object_succeeds_inside_user_radius_without_extra_model_call(self):
        with tempfile.TemporaryDirectory() as folder:
            result,b,model=self.run_case(folder,True,top=True,object_grounded=True)
        self.assertGreater(len(b.moves), 0)
        self.assertTrue(result['route_completed'])
        self.assertEqual(result['termination'],'success_within_goal_radius')
        self.assertEqual(result['steps'][-1]['execution']['status'],'within_success_radius')
        self.assertLessEqual(result['steps'][-1]['execution']['distance_to_goal_m'],10.0)
        self.assertEqual(model.attempts,2)

    def test_explicit_height_uses_tight_radius(self):
        with tempfile.TemporaryDirectory() as folder:
            result, _, _ = self.run_case(folder, True, top=True, object_grounded=True, clearance=5)
        goal = result["steps"][0]["target_state"]["goal"]
        self.assertAlmostEqual(goal["position"][2], goal["anchor_position"][2]-5)
        self.assertLessEqual(goal["success_radius_m"], 2)
        self.assertNotEqual(result["steps"][0]["execution"]["status"], "within_success_radius")

    def test_pending_frames_do_not_consume_safety_or_model_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            result, backend, model = self.run_case(folder, True, top=True, object_grounded=True,
                use_ego=True, max_steps=1, pending_frames=6)
        rows = result["steps"]
        self.assertEqual([r["execution"]["status"] for r in rows[:6]], ["waiting_for_ego"]*6)
        self.assertTrue(backend.moves)
        self.assertEqual(model.attempts, 2)
        self.assertEqual(result["navigation_rounds"], 1)

    def test_coarse_observation_flies_above_remembered_crown(self):
        with tempfile.TemporaryDirectory() as folder:
            result, backend, _ = self.run_case(folder, True, top=True, object_grounded=True,
                use_ego=True, ego_only=True, elevated_view=True, max_steps=1, pending_frames=1)
        state = result["steps"][0]["target_state"]
        tree = state["candidate_tree_ned"]
        goal = state["goal"]["position"]
        self.assertAlmostEqual(goal[2],state["coarse_crown_ned"][2]-5)
        self.assertAlmostEqual(((goal[0]-tree[0])**2+(goal[1]-tree[1])**2)**.5,9)
        self.assertTrue(backend.moves)
        self.assertFalse(result["route_completed"])

    def test_unconfirmed_crown_uses_one_forward_climbing_goal(self):
        with tempfile.TemporaryDirectory() as folder:
            result, backend, model = self.run_case(folder, True, top=True, object_grounded=True,
                coarse_first=True, use_ego=True, ego_only=True, elevated_view=True,
                max_steps=1, pending_frames=2)
        rows = result["steps"]
        goal = rows[0]["target_state"]["goal"]
        self.assertIsNone(rows[0]["target_state"]["coarse_crown_ned"])
        self.assertEqual(goal["kind"], "ego_approach")
        self.assertAlmostEqual(goal["position"][0], 26)
        # Within 40 m of an unconfirmed treetop, climb the configured 5 m instead of using the top of the box.
        self.assertAlmostEqual(goal["position"][2], -5.)
        self.assertTrue(all(row["target_state"]["goal"]["position"] == goal["position"] for row in rows))
        self.assertEqual(backend.moves, [tuple(goal["position"])])
        self.assertEqual(model.attempts, 2)
        self.assertEqual(result["navigation_rounds"], 1)

    def test_far_unconfirmed_crown_reaches_40m_view_before_climb(self):
        with tempfile.TemporaryDirectory() as folder:
            result, backend, _ = self.run_case(folder, True, top=True, object_grounded=True,
                coarse_first=True, use_ego=True, ego_only=True, elevated_view=True,
                max_steps=1, pending_frames=1, tracking_depth=60)
        goal = result['steps'][0]['target_state']['goal']
        self.assertEqual(goal['kind'], 'ego_approach')
        self.assertEqual(tuple(goal['position']), (21., 0., 0.))
        self.assertEqual(backend.moves, [(21., 0., 0.)])

    def test_visual_arrival_checks_rgb_and_map_before_success(self):
        for approved in (True, False):
            with self.subTest(approved=approved), tempfile.TemporaryDirectory() as folder:
                result, _, _ = self.run_case(folder, True, top=True, object_grounded=True, arrival=approved)
                reviewed = [r for r in result["steps"] if "visual_review" in r]
                self.assertTrue(reviewed)
                self.assertTrue(Path(reviewed[0]["bev_path"]).is_file())
                self.assertEqual(result["route_completed"], approved)

    def test_pending_ego_deadline_has_own_termination(self):
        with tempfile.TemporaryDirectory() as folder:
            result, backend, model = self.run_case(folder, True, top=True, object_grounded=True,
                use_ego=True, max_steps=1, pending_frames=10, wait_timeout=0.1)
        self.assertEqual(result["termination"], "ego_tracking_wait_timeout")
        self.assertFalse(backend.moves)
        self.assertEqual(model.attempts, 2)

    def test_budget_exhaustion_is_saved_without_an_extra_request(self):
        with tempfile.TemporaryDirectory() as folder:
            result,b,model=self.run_case(folder,True,budget=1)
        self.assertEqual(result['termination'],'model_budget_exhausted')
        self.assertEqual(model.client.chat.completions.create.call_count,1)
        self.assertEqual(len(b.moves),0)

    def test_api_failure_preserves_attempt_count_and_error_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            result,b,_=self.run_case(folder,True,api_error=True)
        self.assertEqual(result['termination'],'error')
        self.assertEqual(result['vlm']['request_attempts'],1)
        self.assertEqual(result['vlm']['request_events'][0]['status'],'api_error')
        self.assertEqual(len(b.moves),0)


if __name__=='__main__': unittest.main()
