"""Post-flight comparison in DowntownWest UE cm or CityEnviron world NED metres."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def annotate(step, output):
    audit = step["instance_selection"]
    ranked = audit.get("ranked", [])
    selected = ranked[0] if ranked else step["decision"].get("grounding") or {}
    with Image.open(step["rgb_path"]) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size

    def point(uv):
        return round(uv[0] * (width - 1)), round(uv[1] * (height - 1))

    def box(item, color):
        coords = item.get("bbox_norm")
        if coords and len(coords) == 4:
            left, top, right, bottom = coords
            if 0 <= left < right <= 1 and 0 <= top < bottom <= 1:
                draw.rectangle([point(coords[:2]), point(coords[2:])], outline=color, width=3)

    for candidate in ranked[1:]:
        box(candidate, "#ffdb17")
    box(selected, "#00ff66")
    uv = audit.get("sample_uv") or selected.get("body_uv")
    if uv:
        x, y = point(uv)
        draw.ellipse((x-5, y-5, x+5, y+5), fill="#ff2020", outline="white", width=1)
    image.save(output)


def match_instance(actors, xyz, category):
    """Keep all overlaps for postflight evaluation. Canopy bounds can cover objects below."""
    hits = [label for label, actor in actors.items()
            if all(abs(value - float(actor[axis])) <= float(actor["e"+axis])
                   for axis, value in zip("xyz", xyz))]
    item = {"overlap": hits}
    candidates = [name for name in hits if actors[name]["category"] == category]
    if len(candidates) == 1 and (len(hits) == 1 or
            all(name == candidates[0] or actors[name]["category"] == "tree" for name in hits)):
        item["actor"] = candidates[0]
        item["match_rule"] = "unique" if len(hits) == 1 else "unique_under_tree"
    else:
        item["match_rule"] = "ambiguous" if len(hits) > 1 else "no_category_match"
    return item


def evaluate(run, start, target, folder, *, city_bounds=None):
    if city_bounds:
        bounds, actors = city_bounds
    else:
        bounds = Path(__file__).resolve().parents[1] / "configs/downtownwest_bounds.csv"
        with bounds.open(encoding="utf-8-sig") as file:
            actors = {row["actor"]: row for row in csv.DictReader(file)}
    rows = [s for s in run["steps"] if s.get("instance_selection", {}).get("selected_ned")]
    evidence = {"selections": len(rows), "bounds_sha256": hashlib.sha256(bounds.read_bytes()).hexdigest(),
                "evaluation_target": target}
    takeoff = (run.get("evaluation_pose") or {}).get("takeoff_ned_m")
    if city_bounds:
        evidence["evaluation_start_ned_m"] = takeoff
    else:
        evidence["evaluation_start_ue_cm"] = start
    if not rows:
        return evidence
    for name, step in (("first", rows[0]), ("final", rows[-1])):
        audit = step["instance_selection"]
        item = {"step": step["step"], "selected_ned": audit["selected_ned"]}
        evidence[name] = item
        if step.get("rgb_path") and Path(step["rgb_path"]).is_file():
            image = folder / (name + "_selection.png")
            annotate(step, image)
            item["image"] = str(image)
        if city_bounds:
            xyz = audit["selected_ned"]
        else:
            if not takeoff or target not in actors or run.get("scene_name") != "UE-DowntownWest":
                continue
            north, east, down = audit["selected_ned"]
            # AirSim's Z origin is the spawn pivot. Takeoff Z includes settling onto the ground.
            xyz = [start[0] + 100*(north-takeoff[0]), start[1] + 100*(east-takeoff[1]),
                   start[2] - 100*down]
            item["ue_cm"] = xyz
        ref = actors[target]
        item["offset_m"] = math.dist(xyz[:2], [float(ref["x"]), float(ref["y"])]) / (1 if city_bounds else 100)
        item.update(match_instance(actors, xyz, ref["category"]))
    return evidence


if __name__ == "__main__":
    record = Path(sys.argv[1])
    run = json.loads(record.read_text(encoding="utf-8-sig"))
    folder = record.with_suffix(".evidence")
    folder.mkdir(exist_ok=True)
    result = evaluate(run, list(map(float, sys.argv[2:5])), sys.argv[5], folder)
    (folder / "selection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
