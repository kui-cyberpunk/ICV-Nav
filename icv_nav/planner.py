# 高层决策。先拆解路线，再结合当前图像、地图摘要和执行反馈选择视觉航点。
from __future__ import annotations

from typing import Any
import json
import math
from pathlib import Path

import numpy as np

from .llm import OpenAICompatibleVLM
from .types import Observation, Subgoal, WaypointDecision


# 语言路线拆解和视觉航点选择器。
class RoutePlanner:
    # 保存配置并初始化当前对象的状态，供后续方法使用。
    def __init__(self, vlm: OpenAICompatibleVLM, max_subgoals: int = 8, cache_dir=None):
        self.vlm = vlm
        self.max_subgoals = int(max_subgoals)
        self.cache_dir = Path(cache_dir) if cache_dir else None

    # 请求模型将整条路线拆成有顺序的子目标，并检查返回格式。
    def decompose(self, instruction: str, *, allow_motion=False) -> tuple[list[Subgoal], dict[str, Any]]:
        prompt = f"""将下面的无人机路线指令转换为简短、有顺序的视觉子目标列表。
保留原指令的顺序和空间关系，生成 1 到 {self.max_subgoals} 个子目标，避免编造地图事实。
子目标应是可执行的最终空间目标，不要把“识别、居中、看完整、接近、悬停”拆成独立子目标，
不要额外添加“树冠完整居中”这样的完成要求。例如“飞到第一棵树顶部上方5米”只生成一个above_object子目标。
“飞向正前方树的顶端”或“飞到树顶”以及“飞到车顶”“飞到伞顶”都按顶部定位，goal_type填above_object。
near_object的arrival_radius_m为指令明确指定的最终水平接近半径，例如“靠近到5米以内”填5，只说附近填null；“身后20米开外的树”中的20是选目标的条件，不能填入到达半径。
对于“找车”“飞到那棵树附近”等只要求靠近指定物体的任务，goal_type填near_object。其他路线动作填visual。goal_type只能为visual、near_object或above_object；指令说飞到树/物体正上方、上空或其上悬停时都用above_object；未指定离顶部的距离时clearance_m填null，明确要求顶部上方N米才填N。物体高度、水平距离、方位角都不能当作净空。明确要求在物体上方悬停一段时间时，hover_duration_s填写秒数（分钟换算成秒）；未指定时填null。
heading_deg为搜索方位角，顺时针为正。相对机头方向用heading_reference=relative：前0、右前45、右90、右后135、后180、左后-135、左-90、左前-45。明确角度优先，如左前方30度取-30。明确罗盘方位或航向角用heading_reference=north，正北0正东90。未指定方向或只有物体间空间关系时heading_deg填null。
只返回一个 JSON 对象，字段名严格保持如下格式，字段内容用中文描述：
{{"subgoals":[{{"label":"简短的目标名称","spatial_constraint":"需要遵循的空间关系","completion_cue":"表示本子目标完成的视觉线索","goal_type":"visual","arrival_radius_m":null,"clearance_m":null,"hover_duration_s":null,"heading_deg":null,"heading_reference":"relative"}}]}}
路线指令：{instruction}
"""
        if allow_motion:
            prompt = prompt.replace("有顺序的视觉子目标", "有顺序的动作或视觉子目标").replace(
                "其他路线动作填visual。goal_type只能为visual、near_object或above_object",
                "其他需要视觉的路线动作填visual。goal_type还允许motion和clarify")
            prompt += """你是仿真无人机的指令解释器。按整句意图处理问候、称呼、口语、省略和近似数量。
例如“你好向前跑大概10米”表示motion，label为“向前飞10米”。“亲爱的转一下”缺方向和角度，输出clarify询问两者。
“你好转90度”只缺方向，输出clarify询问左转还是右转，不要猜。未指定左右的180度半圈可默认右转。
收到澄清答复时，将答复与待澄清事项合并，只输出尚未完成的动作；用户明确取消或另发新指令时遵循最新指令。
逐项先判定是否需要看图。纯机体平移、相对转向、起飞、悬停用motion。
motion的label必须规范成单个动作，如 向前飞10米、向下飞2米、左转135度、右转180度、起飞、悬停。
将中文数字及同义表达规范化。掉头或未指定左右的相对半圈用右转180度。
绝对航向不可改写成相对角度。方向有歧义、参数不明或无法表达的纯动作用clarify，label写简短澄清问题。
不许为纯动作编造视觉目标。涉及找车、面向某个物体等需要看图的目标保留视觉类型。混合指令按原顺序输出。"""
        # 文本请求只负责拆解路线。
        # 只缓存同模型、同版本提示词、同原始指令的文本拆解，绝不缓存图像决策。
        cache_file = self.cache_dir / "routes.json" if self.cache_dir else None
        cache = {}
        cache_key = json.dumps([getattr(self.vlm, "model", ""), prompt], ensure_ascii=False)
        if cache_file and cache_file.exists():
            try:
                cache = json.loads(cache_file.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                cache = {}
        if cache_key in cache:
            data, usage = cache[cache_key], {"cache_hit": True, "purpose": "route_decomposition"}
        else:
            data, usage = self.vlm.ask_json(prompt, purpose="route_decomposition")
        raw = data.get("subgoals")
        if not isinstance(raw, list) or not raw:
            raise ValueError("模型未返回有效的有序子目标列表")
        subgoals: list[Subgoal] = []
        for item in raw[: self.max_subgoals]:
            if not isinstance(item, dict) or not str(item.get("label", "")).strip():
                continue
            if "goal_type" not in item:
                raise ValueError("子目标缺少goal_type，拒绝默认按普通视觉目标飞行")
            subgoals.append(Subgoal(
                search_direction=str(item.get("search_direction","unspecified")),
                label=str(item["label"]).strip(),
                spatial_constraint=str(item.get("spatial_constraint", "")).strip(),
                completion_cue=str(item.get("completion_cue", "")).strip(),
                goal_type=str(item["goal_type"]),
                arrival_radius_m=float(item["arrival_radius_m"]) if item.get("arrival_radius_m") is not None else None,
                clearance_m=float(item["clearance_m"]) if item.get("clearance_m") is not None else None,
                hover_duration_s=float(item["hover_duration_s"]) if item.get("hover_duration_s") is not None else None,
                heading_deg=float(item["heading_deg"]) if item.get("heading_deg") is not None else None,
                heading_reference=str(item.get("heading_reference","relative")),
            ))
            goal = subgoals[-1]
            if goal.search_direction not in {"front","right","back","left","unspecified"}:
                raise ValueError("无效的目标搜索方向")
            if goal.heading_reference not in {"relative","north"} or (goal.heading_deg is not None and not math.isfinite(goal.heading_deg)):
                raise ValueError("方位角或参考方向无效")
            if allow_motion and goal.goal_type in {"motion", "clarify"}:
                from .motion import split_motion
                if goal.goal_type == "motion" and goal.label not in {"起飞", "悬停"}:
                    action = split_motion(goal.label)
                    if not action or action[2] or action[1] is None or not math.isfinite(action[1]) or action[1] <= 0 or (action[0].endswith("转") and action[1] > 360):
                        goal.goal_type = "clarify"
                        goal.label = "请明确单次移动方向和距离，或原地转向的方向和角度。"
                continue
            if goal.goal_type not in {"visual", "near_object", "above_object"}:
                raise ValueError("子目标类型或高度无效")
            if goal.goal_type == "above_object" and goal.clearance_m is not None and not (0 < goal.clearance_m <= 50):
                raise ValueError("物体上方目标必须有明确的0～50米高度")
            if goal.hover_duration_s is not None and (goal.goal_type != "above_object"
                    or not math.isfinite(goal.hover_duration_s) or goal.hover_duration_s <= 0):
                raise ValueError("定时悬停需要物体上方目标和有效的正数时长")
        if not subgoals:
            raise ValueError("模型返回的子目标为空或格式无效")
        if cache_file and not usage.get("cache_hit"):
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache[cache_key] = data
            cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        return subgoals, usage

    # 结合当前子目标、图像、地图和反馈选择归一化图像航点，再限制数值范围。
    def decide(
        self,
        instruction: str,
        subgoal: Subgoal,
        subgoal_index: int,
        subgoal_count: int,
        memory_summary: dict[str, Any],
        feedback: str,
        observation: Observation,
        current_pose: list[float],
        max_lookahead_m: float,
        search_views=None,
        history_bev=None,
    ) -> tuple[WaypointDecision, dict[str, Any]]:
        prompt = f"""你负责闭环无人机视觉语言导航中的高层语义决策和图像航点定位。
完整路线指令：{instruction}
当前有序子目标（{subgoal_index + 1}/{subgoal_count}）：{subgoal.label}
目标类型：{subgoal.goal_type}；物体顶部上方高度：{str(subgoal.clearance_m)+"米" if subgoal.clearance_m is not None else "按物体高度估计"}。
空间约束：{subgoal.spatial_constraint or '未指定'}
完成判据：{subgoal.completion_cue or '从画面确认命名的目标或区域'}
当前 AirSim 世界坐标 [北,东,下]：{json.dumps(current_pose)}
在线地图摘要（仅由历史观测建立）：{json.dumps(memory_summary, ensure_ascii=False)}
最近一次执行反馈：{feedback or '暂无'}
若在线地图摘要含 candidate_tree_ned，它是上一视角得到的粗略世界坐标参考，不是真值。保持指令目标身份；目标在当前图像中可见时，用当前RGB-D重新估计其位置，尤其在远距离复核点更新坐标。指令里的“左前方/右前方”只用于首次搜索方位；无人机接近后目标可能自然出现在正前方。
观察附带的当前 RGB 图像，在可见、可通行且有助于接近当前子目标的区域选择一个点。若画面中有多个符合指令的目标，选你判断最可能正确的一个，confidence用于候选排序，不设置固定最低阈值；置信度接近时遵循指令方向和“第一个/最近”。若只有一个可辨认候选，即使把握不高也返回该候选，让深度安全检查决定能否飞这一步。
避免把附近障碍物的表面作为飞行目标。图像坐标归一化到 [0,1]，左上角为 (0,0)。
只返回一个 JSON 对象，字段名保持英文，地标标签和理由用中文：
{{"u_norm":0.5,"v_norm":0.5,"lookahead_m":3.0,"subgoal_reached":false,"finished":false,"landmark_label":"观测到的目标区域简短名称","confidence":0.0,"reason":"简短的视觉依据"}}
对于above_object和near_object额外返回grounding对象：{{"target_visible":true,"top_visible":true,"bbox_norm":[0.2,0.2,0.6,0.8],"anchor_uv":[0.4,0.22]}}。
若未指定悬停高度且能看到物体底部与地面接触处，请在grounding中给base_uv归一化像素；遮挡、截断或不确定则填null。
anchor_uv必须指向目标可见顶部实体，不能指向天空。能辨认物体但看不清顶部时，仍提供该物体可见部分的bbox_norm，target_visible=true、top_visible=false，用于选择观察位置；confidence表示候选物体身份的把握。不能辨认目标时target_visible=false。
识别出目标不要求它居中；顶部不可见时不要一直向树前地面靠近，应指出需要改变视角。
above_object必须结合在线目标摘要中的几何到达证据才可设置subgoal_reached，不能仅凭“树很近”宣布到达。
仅在画面明确支持完成判据时设置 subgoal_reached=true；所有子目标完成后才设置 finished=true。
不确定时选择更短的前进距离或保守的可见点，最大前进距离为 {max_lookahead_m:.1f} 米。
"""
        # 图文请求负责当前画面的视觉航点选择。
        images = observation.rgb
        if search_views:
            labels = list(search_views)
            prompt += ("图像按顺序对应 " + ", ".join(labels) +
                       "。如果多张图中有多个符合描述的候选，优先选择模型置信度最高的目标；"
                       "分数接近时按指令方位和‘第一个/最近’排序。只在所有图都没有可辨认候选时返回 none。"
                       "不要因最高置信度低于固定阈值而返回 none，也不要因置信度低而省略可见候选。"
                       f"必须额外返回matched_view，值只能是 {labels} 或 none；matched_view对应你选中候选所在的原图。"
                       "纯动作指令以可执行的路面或空间为目标。"
                       "所有像素、树框、到达判断都相对于所选单张原图。")
            prompt = prompt.replace(
                '"confidence":0.0,"reason":"简短的视觉依据"}',
                f'"confidence":0.0,"reason":"简短的视觉依据","matched_view":"{labels[0]}"}}'
            )
            images = [view.rgb for view in search_views.values()]
        if history_bev is not None:
            prompt += ("最后一张图是历史俯视图，北向上、东向右，白框为起点、蓝点为轨迹、黄点为估计树位、"
                       "绿点为粗飞航点、红圈为当前位置。用它复核同一目标。只在前面的当前相机图中标注顶部像素。")
            images = [*(images if isinstance(images, list) else [images]), history_bev]
        if subgoal.goal_type == "near_object":
            prompt += ("接近任务请在 grounding 中另给 body_uv，点在物体可见的实体内部。"
                       "每个框只紧贴一个实例，不把前后排列的物体合框。"
                       "伞选伞面，树选主干或密实树冠，细杆选杆身，避开空隙、地面及其后的背景。"
                       "按实体结构区分相似目标，例如有水盆的饮水台与平面广告牌。")
        if memory_summary.get("compare_instances"):
            prompt += ("在 matched_view 所选原图列出所有符合类别和外观描述的不同实例，"
                       "返回 candidates 数组，每项含 label、bbox_norm、body_uv（落在可见实体内部的归一化点）、confidence。"
                       "保留方位或距离不同的候选，由程序比较几何条件。")
        data, usage = self.vlm.ask_json(prompt, images, purpose="visual_decision")
        if memory_summary.get("compare_instances"):
            usage["candidates"] = data.get("candidates", [])
        if search_views:
            selected = data.get("matched_view")
            if selected not in [*search_views, "none"]:
                raise ValueError("模型缺少有效的 matched_view，停止移动")
            if subgoal.goal_type in {"above_object", "near_object"} and (data.get("grounding") or {}).get("target_visible") is not True:
                selected = "none"
            usage["matched_view"] = selected
        try:
            u = float(data.get("u_norm", 0.5))
            v = float(data.get("v_norm", 0.5))
            lookahead = float(data.get("lookahead_m", min(2.0, max_lookahead_m)))
            confidence = float(data.get("confidence", 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError("模型的航点字段必须为数值") from exc
        if not all(math.isfinite(x) for x in (u, v, lookahead, confidence)):
            raise ValueError("模型的航点字段必须为有限数值")
        # 将模型数值裁剪到允许范围，防止越界坐标和超长步长。
        decision = WaypointDecision(
            u_norm=float(np.clip(u, 0.0, 1.0)),
            v_norm=float(np.clip(v, 0.0, 1.0)),
            lookahead_m=float(np.clip(lookahead, 0.25, max_lookahead_m)),
            subgoal_reached=data.get("subgoal_reached") is True,
            finished=data.get("finished") is True,
            landmark_label=str(data.get("landmark_label", subgoal.label))[:160],
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            reason=str(data.get("reason", ""))[:500],
            grounding=data.get("grounding") if isinstance(data.get("grounding"), dict) else None,
        )
        return decision, usage
