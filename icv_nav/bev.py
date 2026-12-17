"""从机载观测选择树冠观察点。NED 北向上、东向右，图中每格沿用在线地图分辨率。"""
import math
import numpy as np
from PIL import Image, ImageDraw
from .geometry import pixel_to_world, world_to_pixel


def coarse_tree(obs, decision, fov, max_depth, *, nearby=False, foreground_refine: bool = True,
                local_foreground=False):
    """用模型给出的树框中心附近深度估计候选区域；该位置不作为任务终点。"""
    data = decision.grounding or {}
    if data.get("target_visible") is not True:
        return None
    hint = data.get("body_uv") if local_foreground else data.get("body_uv") or data.get("anchor_uv")
    return box_position(obs, data.get("bbox_norm"), fov, max_depth, nearby=nearby,
                        body_uv=hint, foreground_refine=foreground_refine,
                        local_foreground=local_foreground)


def sample_position(obs, u, v, fov, max_depth):
    h, w = obs.depth_m.shape
    x, y = round(u * (w - 1)), round(v * (h - 1))
    patch = obs.depth_m[max(0, y-2):y+3, max(0, x-2):x+3]
    valid = patch[np.isfinite(patch) & (patch >= .5) & (patch < max_depth)]
    if valid.size >= max(3, patch.size / 2):
        return pixel_to_world(x, y, float(np.median(valid)), obs, fov)
    return None


def _near_surface(obs, bounds, hint, centre, fov, max_depth):
    """实体中线穿过遮阳伞、枝叶时，在同一框内找有深度支持的像素。"""
    depth = obs.depth_m
    h, w = depth.shape
    x0, y0, x1, y1 = np.rint(np.array(bounds) * [w-1, h-1, w-1, h-1]).astype(int)
    crop = depth[y0:y1+1, x0:x1+1]
    ys, xs = np.nonzero((crop >= .5) & (crop < max_depth))
    if len(xs) < 5:
        return centre
    x, y = xs + x0, ys + y0
    z = depth[y, x]
    f = w / (2 * math.tan(math.radians(fov) / 2))
    # 用前景分位数估算物体在该距离处的可见宽度，按物体尺度区分前后层。
    # 只使用真实样本，避免分位数插值在两层表面中间造出一个空层。
    front = np.percentile(z, 10, method="lower")
    width = front * (x1-x0+1) / f
    u, v = hint

    def closest(mask):
        indices = np.flatnonzero(mask)
        i = indices[np.argmin((x[indices] - u*(w-1))**2 + (y[indices] - v*(h-1))**2)]
        return pixel_to_world(x[i], y[i], depth[y[i], x[i]], obs, fov)

    z0 = world_to_pixel(centre, obs, fov)[2]
    if z0 > front + 2*width:
        foreground = abs(z-front) <= width/2
        if np.count_nonzero(foreground) >= 3:
            return closest(foreground)

    # 伞杆、灯杆可能只有 1 像素宽。要求中部连续五行深度稳定、两旁更远。
    mid = (abs(x - (x0+x1)/2) <= (x1-x0)/4) & (y>y0) & (y<y1) & (x>x0) & (x<x1)
    x, y, z = x[mid], y[mid], z[mid]
    stable = np.maximum(abs(depth[y-1,x]-z), abs(depth[y+1,x]-z)) <= z/f
    # 小物体只有两列宽时，中线窗口的多数像素可能是地面。优先采用
    # 模型正好点中的竖直实体，要求两侧均能量到更远的表面。
    at_hint = stable & (x == round(u*(w-1))) & (y == round(v*(h-1)))
    if np.any(at_hint):
        col, row = x[at_hint][0], y[at_hint][0]
        if x0+2 <= col <= x1-2:
            sides = depth[row, [col-2, col+2]]
            hit = float(depth[row, col])
            if hit+hit/f < min(sides) and max(sides) < max_depth:
                return pixel_to_world(col, row, hit, obs, fov)
    left, right = depth[y,x-1], depth[y,x+1]
    post = (stable & (np.minimum(left, right) > z+z/f) & (np.maximum(left, right) < max_depth)
            & (abs(z-z0) <= width/2))
    support = np.zeros_like(crop, dtype=bool)
    support[y-y0, x-x0] = post
    post &= support[y-y0-1, x-x0] & support[y-y0+1, x-x0]
    return closest(post) if np.any(post) else centre


def hint_supports_depth(obs, body_uv, z, max_depth, *, require_background=False):
    """D+ 使用深度图上的 5×5 提示点窗口，允许前景像素位于窗口外。"""
    if body_uv is None:
        return False
    h, w = obs.depth_m.shape
    x, y = round(body_uv[0]*(w-1)), round(body_uv[1]*(h-1))
    patch = obs.depth_m[max(y-2, 0):y+3, max(x-2, 0):x+3]
    valid = patch[(patch >= .5) & (patch < max_depth)]
    supported = np.any(abs(valid-z) <= max(.5, .03*z))
    return bool(supported and (not require_background or np.any(valid >= z + max(1., .05*z))))


def box_position(obs, bbox, fov, max_depth, *, nearby, body_uv=None, foreground_refine: bool = True,
                 local_foreground=False):
    """接近任务同时使用实体提示点与框中线。上方任务保留原有树冠定位。"""
    try:
        left, top, right, bottom = map(float, bbox)
    except (TypeError, ValueError):
        return None
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        return None
    h, w = obs.depth_m.shape
    u = (left + right) * .5
    nearby = nearby and foreground_refine
    fractions = (.5, .75, .25) if nearby else (.5,)
    samples = []
    for fraction in fractions:
        v = (1 - fraction) * top + fraction * bottom
        point = sample_position(obs, u, v, fov, max_depth)
        if point is not None:
            if not nearby:
                return point
            # 比较三处有效窗口的前向深度，避免中点穿过枝叶或伞沿落在背景。
            samples.append((world_to_pixel(point, obs, fov)[2], point))
    if nearby:
        hint = (u, (top + bottom) / 2)
        if (isinstance(body_uv, (list, tuple)) and len(body_uv) == 2
                and all(isinstance(x, (float, int)) for x in body_uv)
                and left <= body_uv[0] <= right and top <= body_uv[1] <= bottom):
            hint = body_uv
            point = sample_position(obs, *hint, fov, max_depth)
            if point is not None:
                samples.append((world_to_pixel(point, obs, fov)[2], point))
        if not samples:
            return None
        centre = min(samples, key=lambda pair: pair[0])[1]
        point = _near_surface(obs, (left, top, right, bottom), hint, centre, fov, max_depth)
        if local_foreground:
            z = world_to_pixel(point, obs, fov)[2]
            if not hint_supports_depth(obs, body_uv, z, max_depth, require_background=True):
                return box_position(obs, bbox, fov, max_depth, nearby=False, foreground_refine=False)
        return point

    # 树冠深度常有空洞，中心小窗失效时退回到框内有效深度点的稳健前景估计。
    x0, x1 = max(0, int(left*w)), min(w, int(np.ceil(right*w)))
    y0, y1 = max(0, int(top*h)), min(h, int(np.ceil(bottom*h)))
    crop = obs.depth_m[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    ys, xs = np.nonzero(np.isfinite(crop) & (crop >= .5) & (crop < max_depth))
    if not foreground_refine:
        if not len(xs):
            return None
        return pixel_to_world(round(u*(w-1)), round(v*(h-1)), float(np.median(crop[ys, xs])), obs, fov)
    if len(xs) < 5:
        return None
    depths = crop[ys, xs]
    # 只用框内较近的一半表面，减轻背景穿透造成的远距离偏差。
    foreground_limit = float(np.quantile(depths, .5))
    keep = depths <= foreground_limit
    if int(keep.sum()) < 3:
        return None
    px = int(round(float(np.median(xs[keep] + x0))))
    py = int(round(float(np.median(ys[keep] + y0))))
    depth = float(np.median(depths[keep]))
    return pixel_to_world(px, py, depth, obs, fov)


def approximate_top(obs, decision, tree, fov):
    """顶端深度混有天空时，用已测树身的前向深度和顶部像素估计观察高度。"""
    data = decision.grounding or {}
    projected = world_to_pixel(tree, obs, fov)
    if projected is None or data.get("target_visible") is not True:
        return None
    try:
        left, top, right, bottom = map(float, data["bbox_norm"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        return None
    h, w = obs.depth_m.shape
    return pixel_to_world((left+right)/2*(w-1), top*(h-1), projected[2], obs, fov)


def observation_point(memory, obs, tree, planner, standoff_m=20.0, max_step_m=None, single_shot=False):
    """朝固定世界树位置规划短步，停在指定观察距离；每段都过当前深度检查。"""
    start = np.asarray(obs.pose.position, dtype=float)
    toward = tree[:2] - start[:2]
    dist = np.linalg.norm(toward)
    if dist < .5:
        return None
    toward /= dist
    side = np.array([-toward[1], toward[0]])
    candidates = []
    limit = float(max_step_m if max_step_m is not None else planner.cfg.get("max_step_m", 5))
    # 粗飞停在20米以内的观察圈；精飞在10米观察圈附近重新定位。
    # 如果已经进入观察圈，则尝试小幅侧移获取树顶/树底的更好视角。
    advance = min(limit, max(0., dist - float(standoff_m)))
    forwards = (advance,) if single_shot else (advance, advance * .6)
    laterals = (0.,) if single_shot else (0., 2., -2., 3., -3.)
    for forward in forwards:
        for lateral in laterals:
            offset = forward * toward + lateral * side
            length = np.linalg.norm(offset)
            if length < .25:
                continue
            offset *= min(1., limit / length)
            end = start.copy()
            end[:2] += offset
            clear = True
            for fraction in np.linspace(.2, 1., 6):
                x, y = np.floor((start[:2]+fraction*offset)/memory.resolution_m).astype(int)
                cell = memory.cells.get(f"{x},{y}")
                if cell and cell["z_min"]-.5 <= start[2] <= cell["z_max"]+.5:
                    clear = False
                    break
            if clear and planner.plan_to_world(obs, obs.pose, end, max_step_m=limit).accepted:
                candidates.append((np.linalg.norm(tree[:2]-end[:2]), tuple(end)))
    return min(candidates)[1] if candidates else None


def save_bev(path, memory, obs, tree=None, waypoint=None, start=None):
    """保存以飞机为中心的局部俯视图；灰底未知、灰白表面、蓝轨迹、黄树、绿观察点。"""
    size, scale = 201, 3
    current = obs.pose.position
    marks = [p for p in (start, tree, waypoint, current) if p is not None]
    extent = max(abs(p[i]-current[i]) for p in marks for i in (0,1))
    scale = min(scale, (size/2-7)/max(extent,1))
    image = Image.new("RGB", (size,size), (32,32,32))
    draw = ImageDraw.Draw(image)
    def pixel(x,y):
        return (round(size//2+(y-obs.pose.position[1])*scale),
                round(size//2-(x-obs.pose.position[0])*scale))
    for cell in memory.cells.values():
        x,y = pixel((cell["ix"]+.5)*memory.resolution_m,(cell["iy"]+.5)*memory.resolution_m)
        half = math.ceil(memory.resolution_m*scale/2)
        draw.rectangle((x-half,y-half,x+half,y+half),fill=(135,135,135))
    for point, color in [(p,"deepskyblue") for p in memory.trajectory]+[(tree,"gold"),(waypoint,"lime")]:
        if point is not None:
            x,y = pixel(*point[:2])
            draw.ellipse((x-2,y-2,x+2,y+2),fill=color)
    if start is not None:
        x,y = pixel(*start[:2])
        draw.rectangle((x-4,y-4,x+4,y+4),outline="white")
    x,y = pixel(*current[:2])
    draw.ellipse((x-4,y-4,x+4,y+4),outline="red")
    image.save(path)
    return np.asarray(image)
