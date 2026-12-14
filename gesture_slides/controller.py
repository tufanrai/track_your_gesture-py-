"""Glue: one camera frame in, at most one key press out.

Kept apart from the camera loop so it can be driven by recorded or synthetic
frames in tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .geometry import is_open_palm, palm_center
from .keys import KeySender, SlideAction
from .swipe import Direction, HandSample, State, SwipeDetector
from .tracker import HandObservation, HandTracker


def direction_to_action(direction: Direction, invert: bool = False) -> SlideAction:
    """By default a swipe to your left means "next", like turning a page or
    swiping on a phone. --invert flips it."""
    nxt = Direction.RIGHT if invert else Direction.LEFT
    return SlideAction.NEXT if direction is nxt else SlideAction.PREVIOUS


@dataclass
class StepResult:
    hand: Optional[HandObservation]
    open_palm: bool
    state: State
    action: Optional[SlideAction]


class GestureController:
    def __init__(
        self,
        tracker: HandTracker,
        detector: SwipeDetector,
        sender: KeySender,
        invert: bool = False,
    ) -> None:
        self.tracker = tracker
        self.detector = detector
        self.sender = sender
        self.invert = invert
        self.paused = False

    def step(self, frame_bgr, t: float) -> StepResult:
        """Process a frame that is already mirrored (flipped left-right).

        `t` is seconds from a steady clock such as time.monotonic().
        """
        hand = self.tracker.process(frame_bgr, int(t * 1000))
        open_palm = hand is not None and is_open_palm(hand.landmarks)

        if self.paused:
            self.detector.reset()
            return StepResult(hand, open_palm, self.detector.state, None)

        sample = None
        if hand is not None:
            c = palm_center(hand.landmarks)
            sample = HandSample(c.x, c.y, open_palm)

        action = None
        direction = self.detector.update(t, sample)
        if direction is not None:
            action = direction_to_action(direction, self.invert)
            self.sender.send(action)
        return StepResult(hand, open_palm, self.detector.state, action)
