"""Draws the small preview window: the hand, the state and the last action."""

from __future__ import annotations

from typing import Optional

import cv2

from .geometry import HAND_CONNECTIONS, palm_center
from .swipe import State
from .tracker import HandObservation

_STATE_COLOURS = {  # BGR
    State.IDLE: (160, 160, 160),
    State.ARMING: (0, 200, 255),
    State.ARMED: (0, 220, 0),
    State.COOLDOWN: (255, 140, 0),
}

_STATE_TEXT = {
    State.IDLE: "Show an open palm",
    State.ARMING: "Hold still...",
    State.ARMED: "Ready - swipe",
    State.COOLDOWN: "Done",
}


def draw(
    frame,
    hand: Optional[HandObservation],
    open_palm: bool,
    state: State,
    arm_progress: float,
    last_action: Optional[str],
    paused: bool,
) -> None:
    h, w = frame.shape[:2]
    colour = _STATE_COLOURS[state]

    if hand is not None:
        pts = [(int(p.x * w), int(p.y * h)) for p in hand.landmarks]
        line = (0, 220, 0) if open_palm else (200, 200, 200)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], line, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
        c = palm_center(hand.landmarks)
        cv2.circle(frame, (int(c.x * w), int(c.y * h)), 9, colour, -1, cv2.LINE_AA)

    text = "PAUSED (space to resume)" if paused else _STATE_TEXT[state]
    cv2.rectangle(frame, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 0, 255) if paused else colour, 2, cv2.LINE_AA)
    if last_action:
        cv2.putText(frame, last_action, (w - 170, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)

    if state is State.ARMING:
        cv2.rectangle(frame, (0, h - 8), (int(w * arm_progress), h), colour, -1)
    elif state is State.ARMED:
        cv2.rectangle(frame, (0, h - 8), (w, h), colour, -1)
