"""Exercise M1 and M2 with horizontal distances relative to the takeoff position."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from icv_nav.instance_selection import (
    prioritize_memory,
    rank_candidates,
    rank_projected_candidates,
    verify_with_instruction_gate,
)
from icv_nav.types import Subgoal


def candidate(distance, error, confidence=0.5):
    angle = math.radians(error)
    return dict(ned=[distance * math.cos(angle), distance * math.sin(angle), 0],
                distance_m=distance, bearing_error_deg=error, confidence=confidence)


class SectorRankingTests(unittest.TestCase):
    def test_rank_from_takeoff_pose_and_relative_heading(self):
        items = [dict(body_uv=[0.4, 0.5]), dict(body_uv=[0.6, 0.5])]
        goal = Subgoal("streetlight", spatial_constraint="nearest", heading_deg=10)
        args = (items, None, (100, -20, 0), 350, goal, 90, 80)
        points = [np.array([130, -19, 0]), np.array([110, -22, -30])]
        with patch("icv_nav.instance_selection.sample_position", side_effect=points * 2):
            ranked = rank_candidates(*args)
            narrow = rank_candidates(*args, sector_deg=4, sector_margin_deg=1)
        self.assertAlmostEqual(ranked[0]["distance_m"], math.hypot(10, 2))
        self.assertAlmostEqual(ranked[0]["bearing_error_deg"], math.degrees(math.atan2(2, 10)))
        self.assertEqual(narrow[0]["ned"], points[0].tolist())

    def test_distance_words_only_reorder_inside_sector(self):
        for word, expected in [("nearest", 10), ("first", 10), ("farthest", 30), ("second", 20)]:
            with self.subTest(word=word):
                items = [candidate(30, 3.1), candidate(10, 4.2), candidate(20, 15),
                         candidate(1, 35), candidate(50, 15.01)]
                ranked = rank_projected_candidates(items, word + " streetlight")
                self.assertEqual(ranked[0]["distance_m"], expected)
                self.assertEqual([r["distance_m"] for r in ranked[3:]], [50, 1])
                self.assertEqual([r["in_bearing_sector"] for r in ranked],
                                 [True, True, True, False, False])
                self.assertTrue(all(isinstance(r["rank_basis"], str) and r["rank_basis"]
                                    for r in ranked))
                if word == "second":
                    self.assertEqual(ranked[0]["ordinal_selected"], 2)

    def test_sector_expands_from_minimum_and_does_not_promote_outside_second(self):
        items = [candidate(20, 22), candidate(10, 30), candidate(1, 30.01)]
        ranked = rank_projected_candidates(items, "nearest")
        self.assertEqual([r["distance_m"] for r in ranked], [10, 20, 1])
        ranked = rank_projected_candidates(items, "second", sector_margin_deg=7)
        self.assertEqual(ranked[0]["distance_m"], 20)
        self.assertNotEqual(ranked[0].get("ordinal_selected"), 2)

    def test_bearing_then_confidence_without_distance_words(self):
        items = [candidate(10, 3, .6), candidate(20, 3, .7), candidate(2, 4, .9)]
        ranked = rank_projected_candidates(items, "streetlight ahead and to the left")
        self.assertEqual([r["distance_m"] for r in ranked], [20, 10, 2])


class InstructionGateTests(unittest.TestCase):
    def test_single_candidate_does_not_prove_identity(self):
        ranked = rank_projected_candidates([candidate(10, 0)], "nearest")
        ordered, info = verify_with_instruction_gate(ranked, [10, 0, 0], 5, "nearest")
        self.assertEqual(ordered, ranked)
        self.assertEqual(info["review_decision"], "single_candidate")
        self.assertTrue({"memory_matched", "memory_offset_m", "top_before_gate_ned",
                         "selected_ned", "bearing_gap_deg", "distance_gap_m"} <= info.keys())

    def test_horizontal_match_at_radius_and_just_outside(self):
        ranked = rank_projected_candidates([candidate(10, 0), candidate(25, 2)], "")
        previous = [7, 4, -50]
        for radius, matched, decision in [(5, True, "memory_confirmed"),
                                          (4.99, False, "memory_unmatched_reselect")]:
            with self.subTest(radius=radius):
                ordered, info = verify_with_instruction_gate(ranked, previous, radius)
                self.assertEqual(info["review_decision"], decision)
                self.assertEqual(info["memory_matched"], matched)
                self.assertEqual(ordered[0]["ned"], [10, 0, 0])

    def test_keep_closest_memory_at_both_margins_and_honor_overrides(self):
        fresh, old = candidate(10, 2), candidate(12.5, 8)
        for kwargs, keep in [({}, True), ({"bearing_margin_deg": 5.99}, False),
                             ({"distance_margin_deg_or_m": 2.49}, False)]:
            with self.subTest(kwargs=kwargs):
                ranked = rank_projected_candidates([fresh, old], "first")
                ordered, info = verify_with_instruction_gate(ranked, old["ned"], 5, "first", **kwargs)
                self.assertEqual(info["review_decision"],
                                 "memory_tiebreak_keep" if keep else "instruction_override_correct")
                self.assertEqual(info["top_before_gate_ned"], fresh["ned"])
                self.assertEqual(info["selected_ned"], (old if keep else fresh)["ned"])
                self.assertEqual([r["ned"] for r in ordered], [info["selected_ned"],
                                                              (fresh if keep else old)["ned"]])
                self.assertTrue(info["memory_matched"])
                self.assertEqual(info["memory_offset_m"], 0)
                self.assertEqual(info["bearing_gap_deg"], 6)
                self.assertEqual(info["distance_gap_m"], 2.5)

    def test_distance_gap_enabled_only_for_explicit_distance_or_ordinal(self):
        for word in ("nearest", "first", "second", "farthest", ""):
            with self.subTest(word=word):
                ranked = rank_projected_candidates([candidate(10, 1), candidate(20, 3)], word)
                ordered, info = verify_with_instruction_gate(ranked, ranked[1]["ned"], 5, word)
                self.assertEqual(info["review_decision"],
                                 "instruction_override_correct" if word else "memory_tiebreak_keep")
                self.assertEqual(ordered[0]["ned"], ranked[0 if word else 1]["ned"])

    def test_blind_memory_and_instruction_gate_disagree_on_angle_or_sector(self):
        for error, margin in [(8, 6), (16, 20)]:
            with self.subTest(error=error):
                fresh, old = candidate(10, 1), candidate(11, error)
                ranked = rank_projected_candidates([fresh, old], "")
                blind = prioritize_memory(ranked, old["ned"], 5)
                ordered, info = verify_with_instruction_gate(ranked, old["ned"], 5,
                                                             bearing_margin_deg=margin)
                self.assertEqual(blind[0]["ned"], old["ned"])
                self.assertEqual(ordered[0]["ned"], fresh["ned"])
                self.assertEqual(info["review_decision"], "instruction_override_correct")

    def test_second_ordinal_priority_and_passed_frustum_offset(self):
        # The ordinal 2nd takes precedence over the nearer bench mentioned in the instruction.
        items = [candidate(12.9, 6.9), candidate(28.6, 0.2), candidate(60.1, 2.6)]
        ranked0 = rank_projected_candidates(items, "Skip the nearest bench, the first one, and fly to the 2nd wooden bench")
        self.assertEqual(ranked0[0]["distance_m"], 28.6)
        self.assertEqual(ranked0[0]["ordinal_selected"], 2)
        # After passing the first bench at 12.9 m, retain the second at 28.6 m when only two remain in view.
        ranked_review = rank_projected_candidates([candidate(28.6, 0.2), candidate(60.1, 2.6)],
                                                  "second wooden bench from the start", passed_count=1)
        ordered, info = verify_with_instruction_gate(ranked_review, [28.5, 0.1, 0], 5.0, "second wooden bench from the start")
        self.assertEqual(ordered[0]["distance_m"], 28.6)
        self.assertEqual(info["review_decision"], "memory_confirmed")
