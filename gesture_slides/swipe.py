"""Swipe detection as a small state machine.

The detector only sees (time, palm position, is the palm open). It has no
camera, no MediaPipe and no clock of its own, so it is easy to unit test with
made-up data and to port to Rust as a struct with an `update` method.

How a swipe is recognised:

1. IDLE     No open hand in view.
2. ARMING   An open palm is in view. It has to stay roughly still for
            `arm_time` seconds. Talking with your hands moves them, so this
            stops accidental swipes.
3. ARMED    The palm was held still. Any quick sideways move of at least
            `min_distance` (a fraction of the frame width) within `window`
            seconds fires a swipe. Mostly vertical moves are ignored.
4. COOLDOWN After a swipe nothing fires for `cooldown` seconds, and the hand
            has to be held still again to re-arm. That is what stops the
            hand's return trip from firing a swipe the other way.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
from typing import Deque, Optional, Tuple


class Direction(Enum):
    LEFT = "left"    # palm moved towards the presenter's left
    RIGHT = "right"  # palm moved towards the presenter's right


class State(Enum):
    IDLE = "idle"
    ARMING = "arming"
    ARMED = "armed"
    COOLDOWN = "cooldown"


@dataclass(frozen=True)
class HandSample:
    """One frame's worth of what the detector needs about the hand.

    x and y are the palm centre in normalised, mirrored image coordinates
    (0..1, so x grows towards the presenter's right).
    """

    x: float
    y: float
    open_palm: bool


@dataclass(frozen=True)
class SwipeConfig:
    arm_time: float = 0.25          # seconds the open palm must be held still
    still_tolerance: float = 0.05   # how far (frame widths) it may drift while arming
    window: float = 0.5             # a swipe must happen within this many seconds
    min_distance: float = 0.20      # sideways travel needed, in frame widths
    max_vertical_ratio: float = 0.7 # |dy| may be at most this share of |dx|
    cooldown: float = 0.8           # seconds after a swipe before the next can arm
    grace: float = 0.15             # seconds the palm may close or vanish mid-swipe

    def with_sensitivity(self, sensitivity: float) -> "SwipeConfig":
        """Higher sensitivity means a shorter swipe is enough.

        1.0 is the default, 2.0 halves the distance needed, 0.5 doubles it.
        """
        if sensitivity <= 0:
            raise ValueError("sensitivity must be greater than 0")
        return replace(self, min_distance=self.min_distance / sensitivity)


class SwipeDetector:
    def __init__(self, config: SwipeConfig = SwipeConfig()) -> None:
        self.config = config
        self.state = State.IDLE
        self._arm_start = 0.0
        self._anchor: Optional[Tuple[float, float]] = None
        self._history: Deque[Tuple[float, float, float]] = deque()
        self._lost_since: Optional[float] = None
        self._cooldown_until = 0.0
        self._last_t = 0.0

    # ----------------------------------------------------------------- public

    def reset(self) -> None:
        """Forget everything except an active cooldown."""
        if self.state is not State.COOLDOWN:
            self.state = State.IDLE
        self._anchor = None
        self._history.clear()
        self._lost_since = None

    def arm_progress(self) -> float:
        """0..1, for drawing a progress bar while the palm is being held."""
        if self.state is State.ARMED:
            return 1.0
        if self.state is not State.ARMING or self.config.arm_time <= 0:
            return 0.0
        return max(0.0, min(1.0, (self._last_t - self._arm_start) / self.config.arm_time))

    def update(self, t: float, hand: Optional[HandSample]) -> Optional[Direction]:
        """Feed one frame. `t` is in seconds and must not go backwards.

        Returns the swipe direction on the frame where a swipe is recognised,
        otherwise None.
        """
        self._last_t = t
        cfg = self.config

        if self.state is State.COOLDOWN:
            if t < self._cooldown_until:
                return None
            self.state = State.IDLE

        if self.state is State.ARMED:
            return self._update_armed(t, hand)

        # IDLE or ARMING from here on.
        if hand is None or not hand.open_palm:
            self.reset()
            return None

        if self.state is State.IDLE or self._anchor is None:
            self._start_arming(t, hand)
            return None

        # ARMING: the palm must stay near where it started.
        ax, ay = self._anchor
        if abs(hand.x - ax) > cfg.still_tolerance or abs(hand.y - ay) > cfg.still_tolerance:
            self._start_arming(t, hand)
            return None

        if t - self._arm_start >= cfg.arm_time:
            self.state = State.ARMED
            self._history.clear()
            self._history.append((t, hand.x, hand.y))
            self._lost_since = None
        return None

    # ---------------------------------------------------------------- private

    def _start_arming(self, t: float, hand: HandSample) -> None:
        self.state = State.ARMING
        self._arm_start = t
        self._anchor = (hand.x, hand.y)
        self._history.clear()

    def _update_armed(self, t: float, hand: Optional[HandSample]) -> Optional[Direction]:
        cfg = self.config

        # A fast swipe blurs the fingers, so a closed or missing palm is
        # tolerated for a moment before we give up.
        if hand is None or not hand.open_palm:
            if self._lost_since is None:
                self._lost_since = t
            if t - self._lost_since > cfg.grace:
                self.reset()
                return None
            if hand is None:
                return None
        else:
            self._lost_since = None

        self._history.append((t, hand.x, hand.y))
        while self._history and t - self._history[0][0] > cfg.window:
            self._history.popleft()

        _, x0, y0 = self._history[0]
        dx = hand.x - x0
        dy = hand.y - y0
        if abs(dx) >= cfg.min_distance and abs(dy) <= cfg.max_vertical_ratio * abs(dx):
            self.state = State.COOLDOWN
            self._cooldown_until = t + cfg.cooldown
            self._anchor = None
            self._history.clear()
            self._lost_since = None
            return Direction.RIGHT if dx > 0 else Direction.LEFT
        return None
