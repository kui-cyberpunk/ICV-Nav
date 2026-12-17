"""Compare visible instances in the coordinate frame at takeoff."""
import math
import re
import numpy as np
from .bev import box_position, sample_position
from .geometry import depth_cloud_world, world_to_pixel


def approach_in_circle(obs, start, center, standoff, fov, safety):
    """Choose a level approach on the near side of the arrival circle once per decision."""
    origin = np.asarray(start[:2], dtype=float)
    center = np.asarray(center[:2], dtype=float)
    direction = center - origin
    distance = np.linalg.norm(direction)
    direction /= distance
    side = np.array([-direction[1], direction[0]])
    # Limit the approach arc to the two tangent points.
    arc = math.acos(standoff / distance)
    steps = math.ceil(arc * standoff / float(safety.get("trajectory_sample_m", .75)))
    angles = np.linspace(-arc, arc, 2*steps+1) if steps else np.array([0.])
    offsets = center - origin - standoff * (
        np.cos(angles[:, None]) * direction + np.sin(angles[:, None]) * side)
    margin = float(safety.get("clearance_margin_m", 1.5))
    cloud = depth_cloud_world(obs.depth_m, obs.camera_position, obs.camera_orientation,
                              fov, stride=2, max_depth_m=float(safety.get("max_depth_m", 80)))
    cloud -= np.asarray(start)
    cloud = cloud[np.abs(cloud[:, 2]) < margin]
    # Compare visible clearance and pass the best point to EGO even in tight spaces.
    lengths = np.linalg.norm(offsets, axis=1)
    gaps = []
    for offset, length in zip(offsets, lengths):
        along = np.clip(cloud[:, :2] @ offset / length**2, 0, 1)
        lateral = cloud[:, :2] - along[:, None] * offset
        dist2 = np.sum(lateral**2, axis=1) + cloud[:, 2]**2
        gaps.append(float(np.sqrt(dist2.min())) if len(dist2) else math.inf)
    index = min(range(len(angles)), key=lambda i: (max(0., margin-gaps[i]), lengths[i]))
    point = (*map(float, origin + offsets[index]), float(start[2]))
    info = {"straight_gap_m": gaps[steps] if len(cloud) else None,
            "selected_gap_m": gaps[index] if len(cloud) else None,
            "arc_deg": math.degrees(angles[index]), "goal_ned": point}
    return point, info


def prioritize_memory(ranked, previous_ned, tolerance_m):
    """Favor matches near the previous position and preserve the order outside that radius."""
    for candidate in ranked:
        candidate["memory_offset_m"] = math.dist(candidate["ned"][:2], previous_ned[:2])

    def priority(candidate):
        offset = candidate["memory_offset_m"]
        return offset if offset <= tolerance_m else math.inf

    return sorted(ranked, key=priority)


_DISTANCE_WORD = re.compile(
    r"\b(?P<second>second|2nd)\b|\b(?P<farthest>farthest|furthest)\b|"
    r"\b(?P<nearest>nearest|closest|first|1st)\b", re.I)


def _distance_mode(wording: str) -> str | None:
    # A request for the second instance can mention the first one as a reference.
    modes = {match.lastgroup for match in _DISTANCE_WORD.finditer(wording)}
    return next((mode for mode in ("second", "farthest", "nearest") if mode in modes), None)


def rank_projected_candidates(candidates, wording, sector_deg=15.0, sector_margin_deg=8.0, passed_count=0):
    """M1 ranks live and replayed candidates relative to the takeoff pose."""
    if not candidates:
        return []
    limit = max(sector_deg, min(c["bearing_error_deg"] for c in candidates) + sector_margin_deg)
    mode = _distance_mode(wording)
    inside, outside = [], []
    for item in candidates:
        in_sector = item["bearing_error_deg"] <= limit
        candidate = dict(item, in_bearing_sector=in_sector, rank_basis="bearing")
        (inside if in_sector else outside).append(candidate)

    def bearing(c):
        return c["bearing_error_deg"], -float(c.get("confidence", 0))

    if not mode:
        return sorted(inside + outside, key=bearing)

    farthest = mode == "farthest"
    for c in inside:
        c["rank_basis"] = "distance_desc" if farthest else "distance_asc"
    inside.sort(key=lambda c: c["distance_m"], reverse=farthest)
    if mode == "second":
        idx = max(0, 1 - int(passed_count))
        if len(inside) > idx:
            inside.insert(0, inside.pop(idx))
            inside[0].update(ordinal_selected=2, rank_basis="ordinal_2")
    return inside + sorted(outside, key=bearing)


def verify_with_instruction_gate(ranked, previous_ned, tolerance_m, wording="",
                                 bearing_margin_deg=6.0, distance_margin_deg_or_m=2.5):
    """M2 uses target memory to break ties when the instruction leaves two close choices."""
    top = ranked[0]
    for c in ranked:
        c["memory_offset_m"] = math.dist(c["ned"][:2], previous_ned[:2])
    memory = min(ranked, key=lambda c: c["memory_offset_m"])
    matched = memory["memory_offset_m"] <= tolerance_m
    bearing_gap = memory["bearing_error_deg"] - top["bearing_error_deg"] if matched else None
    distance_gap = abs(memory["distance_m"] - top["distance_m"]) if matched else None
    if len(ranked) == 1:
        decision = "single_candidate"
    elif not matched:
        decision = "memory_unmatched_reselect"
    elif memory is top:
        decision = "memory_confirmed"
    elif (memory["in_bearing_sector"] and bearing_gap <= bearing_margin_deg
          and (_distance_mode(wording) is None or distance_gap <= distance_margin_deg_or_m)):
        decision = "memory_tiebreak_keep"
        ranked = [memory] + [c for c in ranked if c is not memory]
    else:
        decision = "instruction_override_correct"
    return ranked, {
        "review_decision": decision, "memory_matched": matched,
        "memory_offset_m": memory["memory_offset_m"],
        "top_before_gate_ned": top["ned"], "selected_ned": ranked[0]["ned"],
        "bearing_gap_deg": bearing_gap, "distance_gap_m": distance_gap,
    }


def in_near_blind_zone(obs, previous_ned, radius, fov):
    """Check whether a nearby target is below the image or behind the capture pose."""
    if math.dist(obs.pose.position[:2], previous_ned[:2]) > radius:
        return False
    px = world_to_pixel(previous_ned, obs, fov)
    return px is None or bool(px[1] > obs.depth_m.shape[0] - 1)


def blind_lock_review(ranked, previous_ned, position, radius, tolerance_m):
    """Keep the hidden target if the view offers only distant alternatives or no candidates."""
    offset = min((math.dist(c["ned"][:2], previous_ned[:2]) for c in ranked), default=None)
    if ranked and (offset <= tolerance_m or math.dist(position[:2], ranked[0]["ned"][:2]) <= radius):
        return None
    return dict(review_decision="near_blind_keep", memory_matched=False, memory_offset_m=offset,
                top_before_gate_ned=ranked[0]["ned"] if ranked else None, selected_ned=previous_ned,
                bearing_gap_deg=None, distance_gap_m=None)


def rank_candidates(items, obs, origin, initial_yaw, goal, fov, max_depth,
                    sector_deg=15.0, sector_margin_deg=8.0, *, foreground_refine: bool = True,
                    prior_sector_candidates=None, identity_tolerance_m=5.0, raw_instruction="",
                    local_foreground=False):
    angle = goal.heading_deg
    if angle is None:
        angle = {"front": 0, "back": 180, "left": -90, "right": 90}.get(goal.search_direction)
    heading = None if angle is None else angle + (0 if goal.heading_reference == "north" else initial_yaw)
    wording = f"{raw_instruction} {goal.spatial_constraint} {goal.label}".strip()
    minimum = re.search(
        r"\b(?:beyond|over|more than|at least|farther than|further than)\s+"
        r"(\d+(?:\.\d+)?)\s*(?:m|met(?:er|re)s?)\b", wording, re.I)
    ranked = []
    for item in items:
        bbox = item.get("bbox_norm")
        if bbox is not None:
            point = box_position(obs, bbox, fov, max_depth, nearby=True, body_uv=item.get("body_uv"),
                                 foreground_refine=foreground_refine, local_foreground=local_foreground)
        elif item.get("body_uv"):
            # Some candidates include only a point on the visible surface.
            u, v = item["body_uv"]
            if not (0 <= u <= 1 and 0 <= v <= 1):
                continue
            point = sample_position(obs, u, v, fov, max_depth)
        else:
            continue
        if point is None:
            continue
        n, e = point[:2] - origin[:2]
        span = math.hypot(n, e)
        if minimum and span < float(minimum[1]):
            continue
        error = abs((math.degrees(math.atan2(e,n))-heading+180)%360-180) if heading is not None else 0
        ranked.append(dict(item, ned=point.tolist(), distance_m=span, bearing_error_deg=error))
    passed_count = 0
    if prior_sector_candidates and ranked and obs is not None and getattr(obs, "depth_m", None) is not None:
        h, w = obs.depth_m.shape
        limit = max(sector_deg, min(c["bearing_error_deg"] for c in ranked) + sector_margin_deg)
        nearest_in_sector = min((c["distance_m"] for c in ranked if c["bearing_error_deg"] <= limit), default=math.inf)
        for c0 in prior_sector_candidates:
            if c0["distance_m"] >= nearest_in_sector:
                continue
            if any(math.dist(c0["ned"][:2], c["ned"][:2]) <= identity_tolerance_m for c in ranked):
                continue
            px = world_to_pixel(c0["ned"], obs, fov)
            if px is None or not (0 <= px[0] <= w - 1 and 0 <= px[1] <= h - 1):
                passed_count += 1
    return rank_projected_candidates(ranked, wording, sector_deg, sector_margin_deg, passed_count=passed_count)
