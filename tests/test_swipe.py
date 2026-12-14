import pytest

from gesture_slides.swipe import Direction, HandSample, State, SwipeConfig, SwipeDetector

FPS = 30
DT = 1.0 / FPS


class Clip:
    """Feeds a detector frame by frame and records what it fired."""

    def __init__(self, config: SwipeConfig = SwipeConfig()):
        self.det = SwipeDetector(config)
        self.t = 0.0
        self.fired = []

    def frame(self, hand):
        d = self.det.update(self.t, hand)
        if d is not None:
            self.fired.append((round(self.t, 3), d))
        self.t += DT
        return d

    def hold(self, x, y=0.5, seconds=0.5, open_palm=True):
        for _ in range(int(round(seconds * FPS))):
            self.frame(HandSample(x, y, open_palm))

    def move(self, x0, x1, seconds, y0=0.5, y1=None, open_palm=True):
        y1 = y0 if y1 is None else y1
        n = max(1, int(round(seconds * FPS)))
        for i in range(1, n + 1):
            f = i / n
            self.frame(HandSample(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, open_palm))

    def gone(self, seconds):
        for _ in range(int(round(seconds * FPS))):
            self.frame(None)

    @property
    def directions(self):
        return [d for _, d in self.fired]


def test_hold_then_swipe_left_fires_once():
    c = Clip()
    c.hold(0.7, seconds=0.5)
    assert c.det.state is State.ARMED
    c.move(0.7, 0.3, seconds=0.25)
    assert c.directions == [Direction.LEFT]
    assert c.det.state is State.COOLDOWN


def test_hold_then_swipe_right_fires_once():
    c = Clip()
    c.hold(0.3)
    c.move(0.3, 0.7, seconds=0.25)
    assert c.directions == [Direction.RIGHT]


def test_no_swipe_without_holding_still_first():
    # Hand comes into view already moving, as when gesturing while talking.
    c = Clip()
    c.move(0.9, 0.1, seconds=0.5)
    assert c.directions == []


def test_closed_hand_never_fires():
    c = Clip()
    c.hold(0.7, open_palm=False)
    c.move(0.7, 0.2, seconds=0.25, open_palm=False)
    assert c.directions == []
    assert c.det.state is State.IDLE


def test_slow_drift_does_not_fire():
    c = Clip()
    c.hold(0.7)
    c.move(0.7, 0.3, seconds=3.0)  # 0.4 of the frame over 3 seconds
    assert c.directions == []


def test_mostly_vertical_move_does_not_fire():
    c = Clip()
    c.hold(0.5, y=0.3)
    c.move(0.5, 0.65, seconds=0.25, y0=0.3, y1=0.8)
    assert c.directions == []


def test_short_move_does_not_fire():
    c = Clip()
    c.hold(0.5)
    c.move(0.5, 0.4, seconds=0.2)
    assert c.directions == []


def test_return_stroke_after_swipe_does_not_fire():
    c = Clip()
    c.hold(0.7)
    c.move(0.7, 0.3, seconds=0.25)
    # Bring the hand straight back without pausing.
    c.move(0.3, 0.7, seconds=0.3)
    c.move(0.7, 0.3, seconds=0.3)
    assert c.directions == [Direction.LEFT]


def test_second_swipe_after_cooldown_and_rearm():
    c = Clip()
    c.hold(0.7)
    c.move(0.7, 0.3, seconds=0.25)
    c.hold(0.3, seconds=1.2)  # cooldown passes, then hold still to re-arm
    assert c.det.state is State.ARMED
    c.move(0.3, 0.7, seconds=0.25)
    assert c.directions == [Direction.LEFT, Direction.RIGHT]


def test_nothing_fires_during_cooldown():
    c = Clip(SwipeConfig(cooldown=2.0))
    c.hold(0.7)
    c.move(0.7, 0.3, seconds=0.25)
    c.hold(0.3, seconds=0.5)
    c.move(0.3, 0.7, seconds=0.25)
    assert c.directions == [Direction.LEFT]


def test_brief_blur_mid_swipe_still_fires():
    c = Clip()
    c.hold(0.7)
    c.move(0.7, 0.55, seconds=0.1)
    c.frame(HandSample(0.5, 0.5, open_palm=False))  # fingers blurred
    c.frame(None)                                    # hand lost for a frame
    c.move(0.5, 0.35, seconds=0.1)
    assert c.directions == [Direction.LEFT]


def test_hand_gone_too_long_disarms():
    c = Clip()
    c.hold(0.7)
    c.gone(0.5)
    assert c.det.state is State.IDLE
    c.move(0.7, 0.3, seconds=0.25)
    assert c.directions == []


def test_drift_while_arming_restarts_the_hold():
    c = Clip()
    # Moves 0.1 of the frame during what would have been the hold.
    c.move(0.5, 0.6, seconds=0.3)
    assert c.det.state is State.ARMING
    assert c.det.arm_progress() < 1.0


@pytest.mark.parametrize("sensitivity, fires", [(1.0, False), (2.0, True)])
def test_sensitivity_changes_distance_needed(sensitivity, fires):
    c = Clip(SwipeConfig().with_sensitivity(sensitivity))
    c.hold(0.5)
    c.move(0.5, 0.36, seconds=0.2)  # 0.14 of the frame
    assert (c.directions == [Direction.LEFT]) is fires


def test_sensitivity_must_be_positive():
    with pytest.raises(ValueError):
        SwipeConfig().with_sensitivity(0)


def test_arm_progress_rises_while_holding():
    c = Clip(SwipeConfig(arm_time=0.3))
    c.hold(0.5, seconds=0.1)
    p1 = c.det.arm_progress()
    c.hold(0.5, seconds=0.1)
    p2 = c.det.arm_progress()
    assert 0.0 < p1 < p2 < 1.0
    c.hold(0.5, seconds=0.2)
    assert c.det.arm_progress() == 1.0
