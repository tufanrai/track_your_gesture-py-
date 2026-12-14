"""Drives the controller with a fake tracker, so no camera or model is needed."""


import pytest

from gesture_slides.keys import DryRunKeySender, KeyStyle, SlideAction, key_name
from gesture_slides.swipe import Direction, SwipeDetector

from synthetic import fist, open_hand

# controller.py imports tracker.py, which imports mediapipe and cv2. Skip
# cleanly if they are not installed.
pytest.importorskip("mediapipe")
pytest.importorskip("cv2")

from gesture_slides.controller import GestureController, direction_to_action  # noqa: E402
from gesture_slides.tracker import HandObservation  # noqa: E402


class ScriptedTracker:
    """Returns pre-made hands instead of looking at frames."""

    def __init__(self, hands):
        self.hands = list(hands)

    def process(self, frame, timestamp_ms):
        return self.hands.pop(0) if self.hands else None


def obs(lm):
    return HandObservation(lm, "Right", 0.99)


def run(hands, invert=False):
    sender = DryRunKeySender()
    ctl = GestureController(ScriptedTracker(hands), SwipeDetector(), sender, invert)
    actions = []
    for i in range(len(hands)):
        r = ctl.step(None, i / 30)
        if r.action:
            actions.append(r.action)
    assert actions == sender.sent
    return actions


def swipe(x0, x1, hold_frames=15, move_frames=8, make=open_hand):
    hands = [obs(make(x0)) for _ in range(hold_frames)]
    for i in range(1, move_frames + 1):
        hands.append(obs(make(x0 + (x1 - x0) * i / move_frames)))
    return hands


def test_swipe_left_is_next_slide():
    assert run(swipe(0.7, 0.3)) == [SlideAction.NEXT]


def test_swipe_right_is_previous_slide():
    assert run(swipe(0.3, 0.7)) == [SlideAction.PREVIOUS]


def test_invert_swaps_directions():
    assert run(swipe(0.7, 0.3), invert=True) == [SlideAction.PREVIOUS]


def test_fist_swipe_sends_nothing():
    assert run(swipe(0.7, 0.3, make=fist)) == []


def test_paused_controller_sends_nothing():
    sender = DryRunKeySender()
    hands = swipe(0.7, 0.3)
    ctl = GestureController(ScriptedTracker(hands), SwipeDetector(), sender)
    ctl.paused = True
    for i in range(len(hands)):
        ctl.step(None, i / 30)
    assert sender.sent == []


def test_direction_mapping():
    assert direction_to_action(Direction.LEFT) is SlideAction.NEXT
    assert direction_to_action(Direction.RIGHT) is SlideAction.PREVIOUS
    assert direction_to_action(Direction.RIGHT, invert=True) is SlideAction.NEXT


def test_key_names():
    assert key_name(SlideAction.NEXT, KeyStyle.ARROWS) == "Right arrow"
    assert key_name(SlideAction.PREVIOUS, KeyStyle.PAGE) == "Page Up"
