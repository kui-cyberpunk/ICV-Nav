"""Parse body-relative motion commands and retain any following instruction."""
import re


_PREFIX = r"(?:(?:please|first|next|then|continue|in place)\b[,\s]+)*"
_NUMBER = r"\d+(?:\.\d+)?|one|five|ten"
_DISTANCE = rf"(?:\s+(?:by\s+)?({_NUMBER})\s*(?:m|met(?:er|re)s?))?"
_ANGLE = r"\s*(?:deg(?:rees?)?|°)"
_TAIL = r"\s*(?:[,;.!]\s*|(?=(?:and|then|next)\b)|$)(.*)"
_WORDS = {"one": 1, "five": 5, "ten": 10}


def _meters(value):
    if value is None:
        return None
    return float(_WORDS.get(value.lower(), value))


def _rest(text):
    return re.sub(r"^(?:and\s+)?(?:(?:then|next)\b[,\s]*)?", "", text, flags=re.I).strip()


def split_climb(text):
    """Return the initial climb distance and the unconsumed part of the route."""
    match = re.fullmatch(
        _PREFIX + r"(?:(?:fly|move|go)\s+)?(?:up(?:wards?)?|higher|climb|ascend)"
        + _DISTANCE + _TAIL, text.strip(), re.I)
    if not match:
        return None
    amount, rest = match.groups()
    return _meters(amount), _rest(rest)


def split_motion(text):
    text = text.strip()
    climb = split_climb(text)
    if climb is not None:
        return "up", *climb
    # A half turn has the same end heading in either direction.
    turn = re.fullmatch(
        _PREFIX + r"(?:turn|rotate)\s+(?:around|180(?:\.0+)?" + _ANGLE + ")" + _TAIL,
        text, re.I)
    if turn:
        return "turn_right", 180.0, _rest(turn[1])
    turn = re.fullmatch(
        _PREFIX + r"(?:turn|rotate|yaw)\s+(left|right)\s+(?:by\s+)?(\d+(?:\.\d+)?)"
        + _ANGLE + _TAIL, text, re.I)
    if turn:
        side, degrees, rest = turn.groups()
        return "turn_" + side.lower(), float(degrees), _rest(rest)
    match = re.fullmatch(
        _PREFIX + r"(?:(?:fly|move|go|strafe)\s+)?"
        r"(forwards?|ahead|back(?:wards?)?|left|right|down(?:wards?)?|descend)"
        + _DISTANCE + _TAIL, text, re.I)
    if not match:
        return None
    direction, amount, rest = match.groups()
    direction = direction.lower().removesuffix("s")
    direction = {"ahead": "forward", "back": "backward",
                 "descend": "down", "downward": "down"}.get(direction, direction)
    return direction, _meters(amount), _rest(rest)
