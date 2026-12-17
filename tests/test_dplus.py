"""Test D+ verification with synthetic RGB-D observations and no model or simulator."""
from dataclasses import replace
import os
from unittest.mock import patch

import numpy as np
import pytest

import test_near_approach as replay
from test_goal_manager import observation
from icv_nav.bev import box_position, hint_supports_depth
from icv_nav.instance_selection import blind_lock_review, in_near_blind_zone, rank_candidates
from icv_nav.types import Subgoal


def test_first_frame_unchanged_and_review_discards_unrelated_edge():
    obs = observation(depth=24)
    obs.depth_m[10:51, 20:29] = 6
    box, hint = [.25, .2, .75, .8], [.5, .5]
    args = ([dict(bbox_norm=box, body_uv=hint)], obs, (0, 0, 0), 0, Subgoal('near the umbrella'), 90, 150)
    first = rank_candidates(*args)[0]
    review = rank_candidates(*args, local_foreground=True)[0]
    assert first['ned'][0] == pytest.approx(6)
    assert review['ned'][0] == pytest.approx(24)
    # A foreground point may lie outside the 5x5 window if it contains both matching depth and a farther layer.
    obs.depth_m[30, 42] = 6.4
    assert rank_candidates(*args, local_foreground=True)[0]['ned'][0] == pytest.approx(6.4)
    obs.depth_m[30, 42] = 24
    obs.depth_m[30, 43] = 6
    assert rank_candidates(*args, local_foreground=True)[0]['ned'][0] == pytest.approx(24)


def test_local_check_covers_minimum_of_windows_and_no_hint():
    obs = observation(depth=20)
    obs.depth_m[37:42, 38:43] = 5
    box = [.25, .2, .75, .8]
    assert box_position(obs, box, 90, 150, nearby=True)[0] == pytest.approx(5)
    for uv in ([.5, .5], None):
        p = box_position(obs, box, 90, 150, nearby=True, body_uv=uv, local_foreground=True)
        assert p[0] == pytest.approx(20)
    obs.depth_m[30, 41] = 5.4
    p = box_position(obs, box, 90, 150, nearby=True, body_uv=[.5, .5], local_foreground=True)
    assert p[0] == pytest.approx(5)
    obs.depth_m[:] = np.nan
    assert box_position(obs, box, 90, 150, nearby=True, local_foreground=True) is None


def test_hint_requires_foreground_and_background_only_for_review():
    obs = observation(depth=40)
    assert hint_supports_depth(obs, [.5, .5], 40, 150)
    assert not hint_supports_depth(obs, [.5, .5], 40, 150, require_background=True)
    obs.depth_m[30, 40] = 42.1
    assert hint_supports_depth(obs, [.5, .5], 40, 150, require_background=True)
    assert not hint_supports_depth(obs, [.5, .5], 7, 150)
    assert not hint_supports_depth(obs, None, 40, 150)


def test_blind_zone_uses_camera_pose_and_requested_radius():
    obs = observation(position=(0, 0, -3))
    assert in_near_blind_zone(obs, [3, 0, 0], 5, 90)
    assert in_near_blind_zone(obs, [-2, 0, 0], 5, 90)
    assert not in_near_blind_zone(obs, [3, 0, 0], 2, 90)
    assert not in_near_blind_zone(obs, [3, 0, -3], 5, 90)
    assert not in_near_blind_zone(replace(obs, camera_position=(0, 0, 0)), [3, 0, 0], 5, 90)


def test_do_not_override_a_matched_or_nearby_candidate():
    old, here = [3., 0., 0.], [0., 0., -3.]
    far = {'ned': [21., 0., 0.]}
    assert blind_lock_review([far], old, here, 5, 5)['selected_ned'] == old
    assert blind_lock_review([], old, here, 5, 5)['top_before_gate_ned'] is None
    assert blind_lock_review([far, {'ned': [4, 0, 0]}], old, here, 5, 5) is None
    assert blind_lock_review([{'ned': [-4, 0, 0]}], old, here, 5, 5) is None


def test_dplus_preserves_accepted_evidence_instead_of_latching_onto_far_object():
    # The camera initially sees a target 16 m away. Its anchor drops below the frame on approach.
    def view(position, depth):
        if position[0] == 0:
            return replace(observation(position, depth), camera_position=(0., 0., 0.))
        return observation(position, 22.)
    with patch.dict(os.environ, UAV_NEAR_APPROACH="1"), patch.object(replay, 'observation', view):
        result, moves = replay.LoopReplayTests().run_near('D+', 5.)
    assert result['instance_method'] == 'D+'
    assert result['route_completed'] and len(moves) == 1
    first, last = [step['instance_selection'] for step in result['steps'] if 'instance_selection' in step]
    assert first['depth_method'] == 'foreground_v4'
    assert last['depth_method'] == 'foreground_v4_loose_5x5'
    assert first['hint_supported'] and last['near_blind_zone']
    assert last['gate_info']['review_decision'] == 'near_blind_keep'
    assert last['retained_ned'] == first['selected_ned']
    assert 'selected_ned' not in last
    assert last['rejected_ned'][0] > 30
    assert result['instance_reviews'][0]['shift_xy_m'] == 0.


def test_dplus_still_confirms_visible_target_with_ego():
    with patch.dict(os.environ, UAV_NEAR_APPROACH="1"):
        result, moves = replay.LoopReplayTests().run_near('D+', 5.)
    assert result['route_completed'] and len(moves) == 1
    assert result['steps'][0]['near_approach']['stop_radius_m'] == 4.
    assert result['steps'][-1]['instance_selection']['gate_info']['review_decision'] == 'single_candidate'


def test_blind_zone_alone_must_not_prevent_a_real_correction():
    # Allow correction if the original depth lacks local support, even when the point projects below the frame.
    def view(position, depth):
        if position[0] == 0:
            obs = replace(observation(position, 26.), camera_position=(0., 0., 0.))
            obs.depth_m[33:36, 38:43] = 16
            return obs
        return observation(position, 22.)

    run = replay._run_navigation
    def two_rounds(cfg, scene, instruction, episode, limit, path, **kwargs):
        return run(cfg, scene, instruction, episode, 2, path, **kwargs)

    with patch.dict(os.environ, UAV_NEAR_APPROACH="1"), patch.object(replay, 'observation', view), \
            patch.object(replay, '_run_navigation', two_rounds):
        result, _ = replay.LoopReplayTests().run_near('D+', 5.)
    audit = next(s['instance_selection'] for s in result['steps']
                 if s.get('instance_selection', {}).get('review'))
    assert audit['near_blind_zone'] and not audit['previous_hint_supported']
    assert audit['gate_info']['review_decision'] == 'single_candidate'
    assert audit['selected_ned'][0] > 30
