"""无需视觉模型的机体相对动作解析。"""
import re


def split_climb(text):
    """识别句首相对上升命令，保留后续视觉指令。"""
    match = re.fullmatch(
        r"(?:请)?(?:先|再|继续)?(?:向上飞行?|往上飞行?|向上|往上|飞高|升高|上升|爬升|升空)"
        r"\s*(?:(\d+(?:\.\d+)?|十|五|一)\s*(?:米|m))?\s*"
        r"(?:[，,。；;]\s*|(?=然后|接着|再)|$)(.*)", text.strip(), re.I)
    if not match:
        return None
    n, rest = match.groups()
    meters = {"十": "10", "五": "5", "一": "1"}.get(n, n)
    return (float(meters) if meters else None,
            re.sub(r"^(?:然后|接着)?再?\s*", "", rest).strip())


def split_motion(text):
    # 不指定左右的半圈，终点航向唯一。采用向右旋转的约定。
    text = re.sub(r"^(?:请)?(?:先|再)?(?:原地)?(?:转向|旋转|转动|转)\s*180(?:\.0+)?\s*(?:度|°)(?=$|[，,。；;]|然后|接着|再)",
                  "右转180度", text.strip())
    text = re.sub(r"^(?:原地)?(?:掉头|调头)(?=$|[，,。；;]|然后|接着|再)", "右转180度", text)
    climb = split_climb(text)
    if climb is not None:
        return "上", *climb
    turn = re.fullmatch(
        r"(?:请)?(?:先|再|继续)?(?:原地)?(?:向|往)?([左右])(?:转动|旋转|转向|转)"
        r"\s*(\d+(?:\.\d+)?)\s*(?:度|°)\s*"
        r"(?:[，,。；;]\s*|(?=然后|接着|再)|$)(.*)", text.strip())
    if turn:
        side, degrees, rest = turn.groups()
        return side + "转", float(degrees), re.sub(r"^(?:然后|接着)?再?\s*", "", rest).strip()
    match = re.fullmatch(
        r"(?:请)?(?:先|再|继续)?(?:(?:向|往|朝)?(前|后|左|右|下)(?:方)?(?:飞行?|移动|平移|走)?|"
        r"(前进|后退|左移|右移|下降))\s*(?:(\d+(?:\.\d+)?|十)\s*(?:米|m))?\s*"
        r"(?:[，,。；;]\s*|(?=然后|接着|再)|$)(.*)", text.strip(), re.I)
    if not match:
        return None
    direction, verb, amount, rest = match.groups()
    direction = direction or {"前进":"前", "后退":"后", "左移":"左", "右移":"右", "下降":"下"}[verb]
    return direction, (float("10" if amount == "十" else amount) if amount else None), re.sub(r"^(?:然后|接着)?再?\s*", "", rest).strip()
