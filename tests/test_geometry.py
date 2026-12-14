from gesture_slides.geometry import (
    count_extended_fingers,
    is_open_palm,
    palm_center,
    thumb_extended,
)

from synthetic import fist, open_hand


def test_open_hand_counts_four_fingers():
    lm = open_hand()
    assert count_extended_fingers(lm) == 4
    assert is_open_palm(lm)
    assert thumb_extended(lm)


def test_fist_is_not_open():
    lm = fist()
    assert count_extended_fingers(lm) == 0
    assert not is_open_palm(lm)


def test_open_palm_needs_all_21_points():
    assert not is_open_palm(open_hand()[:20])


def test_open_palm_works_when_hand_is_sideways():
    # Rotate the open hand 90 degrees around the wrist: fingers point left.
    lm = open_hand()
    w = lm[0]
    rotated = [type(p)(w.x - (p.y - w.y), w.y + (p.x - w.x)) for p in lm]
    assert is_open_palm(rotated)


def test_palm_center_follows_the_hand():
    a = palm_center(open_hand(0.3, 0.5))
    b = palm_center(open_hand(0.7, 0.5))
    assert abs((b.x - a.x) - 0.4) < 1e-9
    assert abs(b.y - a.y) < 1e-9
