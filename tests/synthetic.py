"""Made-up hand landmarks for tests, so no camera is needed."""

from __future__ import annotations

from typing import List

from gesture_slides.geometry import Point

# Finger bases relative to the palm, for an upright right hand seen in a
# mirrored image. Units are frame fractions.
_KNUCKLES = [(-0.045, 0.0), (-0.015, -0.005), (0.015, -0.003), (0.04, 0.005)]


def open_hand(cx: float = 0.5, cy: float = 0.5) -> List[Point]:
    """An open palm, fingers pointing up, with its knuckle line at (cx, cy)."""
    pts = [Point(0.0, 0.0)] * 21
    pts[0] = Point(cx, cy + 0.12)  # wrist
    # thumb, out to the side
    pts[1] = Point(cx - 0.05, cy + 0.09)
    pts[2] = Point(cx - 0.08, cy + 0.06)
    pts[3] = Point(cx - 0.10, cy + 0.03)
    pts[4] = Point(cx - 0.12, cy + 0.01)
    for f, (kx, ky) in enumerate(_KNUCKLES):
        base = 5 + f * 4
        for j in range(4):  # mcp, pip, dip, tip going up
            pts[base + j] = Point(cx + kx, cy + ky - 0.035 * j)
    return pts


def fist(cx: float = 0.5, cy: float = 0.5) -> List[Point]:
    """A closed hand: fingertips curled back towards the palm."""
    pts = list(open_hand(cx, cy))
    for f, (kx, ky) in enumerate(_KNUCKLES):
        base = 5 + f * 4
        pts[base + 1] = Point(cx + kx, cy + ky - 0.03)   # pip, up a little
        pts[base + 2] = Point(cx + kx, cy + ky - 0.005)  # dip, folded down
        pts[base + 3] = Point(cx + kx, cy + ky + 0.02)   # tip, back at the palm
    pts[4] = Point(cx - 0.03, cy + 0.03)
    return pts
