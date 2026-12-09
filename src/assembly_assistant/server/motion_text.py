"""Short text about the hand motion, made from the skeleton. Only NumPy."""

from __future__ import annotations

import math

from assembly_assistant.station.hands.types import Hand

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_BASE = 0, 4, 8, 9
GRIP_CHANGE = 0.02  # thumb-index distance change (image sizes) that counts as "closed"/"opened"
MOVE_MIN = 0.02  # smaller wrist shifts are "not moved"
TURN_MIN_DEG = 10.0  # smaller turns are "not turned"


def describe_motion(before: list[Hand], now: list[Hand]) -> str:
    """Compare the hands of two frames. Example:
    "Right hand: moved right 12%, up 3%; grip closed (0.08 -> 0.02); turned 35 deg clockwise."
    """
    old = {hand.label: hand for hand in before}
    parts = []
    for hand in now:
        previous = old.get(hand.label)
        if previous is None:
            parts.append(f"{hand.label} hand: came into the image.")
            continue
        parts.append(
            f"{hand.label} hand: {_move(previous, hand)}; {_grip(previous, hand)}; "
            f"{_turn(previous, hand)}."
        )
    for label in old.keys() - {hand.label for hand in now}:
        parts.append(f"{label} hand: left the image.")
    if not parts:
        return "No hands in either image."
    return " ".join(parts)


def _move(a: Hand, b: Hand) -> str:
    dx = b.points[WRIST][0] - a.points[WRIST][0]
    dy = b.points[WRIST][1] - a.points[WRIST][1]  # image y grows downwards
    words = []
    if abs(dx) >= MOVE_MIN:
        words.append(f"{'right' if dx > 0 else 'left'} {abs(dx) * 100:.0f}%")
    if abs(dy) >= MOVE_MIN:
        words.append(f"{'down' if dy > 0 else 'up'} {abs(dy) * 100:.0f}%")
    return "moved " + ", ".join(words) if words else "not moved"


def _grip(a: Hand, b: Hand) -> str:
    da, db = _dist(a, THUMB_TIP, INDEX_TIP), _dist(b, THUMB_TIP, INDEX_TIP)
    if db < da - GRIP_CHANGE:
        state = "closed"
    elif db > da + GRIP_CHANGE:
        state = "opened"
    else:
        state = "same"
    return f"grip {state} ({da:.2f} -> {db:.2f})"


def _turn(a: Hand, b: Hand) -> str:
    diff = _angle(b) - _angle(a)
    diff = (diff + 180.0) % 360.0 - 180.0
    if abs(diff) < TURN_MIN_DEG:
        return "not turned"
    # Image y points down, so a positive angle change is clockwise on the screen.
    return f"turned {abs(diff):.0f} deg {'clockwise' if diff > 0 else 'counterclockwise'}"


def _angle(hand: Hand) -> float:
    (x0, y0), (x1, y1) = hand.points[WRIST], hand.points[MIDDLE_BASE]
    return math.degrees(math.atan2(y1 - y0, x1 - x0))


def _dist(hand: Hand, i: int, j: int) -> float:
    (x0, y0), (x1, y1) = hand.points[i], hand.points[j]
    return math.hypot(x1 - x0, y1 - y0)
