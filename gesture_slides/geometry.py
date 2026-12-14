"""Pure geometry on the 21 hand landmarks that MediaPipe returns.

Nothing here imports MediaPipe or OpenCV, so this file ports to Rust almost
line for line. Coordinates are normalised to the camera frame: x and y run
from 0.0 to 1.0, with (0, 0) at the top left of the (mirrored) image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

# MediaPipe hand landmark indices.
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

NUM_LANDMARKS = 21

# (pip, tip) pairs for the four long fingers.
FINGERS = (
    (INDEX_PIP, INDEX_TIP),
    (MIDDLE_PIP, MIDDLE_TIP),
    (RING_PIP, RING_TIP),
    (PINKY_PIP, PINKY_TIP),
)

# Lines drawn between landmarks in the preview window.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass(frozen=True)
class Point:
    x: float
    y: float


def distance(a: Point, b: Point) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def palm_center(lm: Sequence[Point]) -> Point:
    """Average of the wrist and the four knuckles: steadier than any one point."""
    ids = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
    return Point(
        sum(lm[i].x for i in ids) / len(ids),
        sum(lm[i].y for i in ids) / len(ids),
    )


def palm_size(lm: Sequence[Point]) -> float:
    """Wrist to middle knuckle: a rough measure of how big the hand looks."""
    return distance(lm[WRIST], lm[MIDDLE_MCP])


def finger_extended(lm: Sequence[Point], pip: int, tip: int, ratio: float = 1.15) -> bool:
    """A finger counts as straight when its tip is clearly further from the
    wrist than its middle joint. Works whichever way the hand is turned."""
    wrist = lm[WRIST]
    return distance(lm[tip], wrist) > ratio * distance(lm[pip], wrist)


def thumb_extended(lm: Sequence[Point], ratio: float = 1.1) -> bool:
    """The thumb is out when its tip is further from the pinky knuckle than its
    middle joint is."""
    anchor = lm[PINKY_MCP]
    return distance(lm[THUMB_TIP], anchor) > ratio * distance(lm[THUMB_IP], anchor)


def count_extended_fingers(lm: Sequence[Point]) -> int:
    """How many of the four long fingers (thumb not counted) are straight."""
    return sum(1 for pip, tip in FINGERS if finger_extended(lm, pip, tip))


def is_open_palm(lm: Sequence[Point], min_fingers: int = 4) -> bool:
    """The arming pose: an open hand with the long fingers straight.

    The thumb is ignored by default because it is the finger the tracker gets
    wrong most often, and people rarely spread it on purpose.
    """
    if len(lm) < NUM_LANDMARKS:
        return False
    return count_extended_fingers(lm) >= min_fingers
