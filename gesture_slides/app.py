"""Command line entry point: python -m gesture_slides [options]"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from . import __version__
from .keys import DryRunKeySender, KeyStyle, key_name, SlideAction
from .swipe import SwipeConfig, SwipeDetector

log = logging.getLogger("gesture_slides")

WINDOW = "Gesture Slides (q to quit, space to pause)"


def build_parser() -> argparse.ArgumentParser:
    d = SwipeConfig()
    p = argparse.ArgumentParser(
        prog="gesture_slides",
        description="Change presentation slides with a hand swipe in front of your webcam. "
        "Hold an open palm still for a moment, then swipe left or right.",
    )
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--list-cameras", action="store_true",
                   help="print which camera indexes open, then exit")
    p.add_argument("--sensitivity", type=float, default=1.0,
                   help="higher = shorter swipe needed; 2.0 halves it, 0.5 doubles it (default 1.0)")
    p.add_argument("--arm-time", type=float, default=d.arm_time,
                   help=f"seconds to hold the open palm still before a swipe counts (default {d.arm_time})")
    p.add_argument("--cooldown", type=float, default=d.cooldown,
                   help=f"seconds after a swipe before another can fire (default {d.cooldown})")
    p.add_argument("--invert", action="store_true",
                   help="swipe right for next slide instead of swipe left")
    p.add_argument("--keys", choices=[s.value for s in KeyStyle], default=KeyStyle.ARROWS.value,
                   help="arrows = Right/Left arrow (default), page = Page Down/Page Up")
    p.add_argument("--no-preview", action="store_true", help="run without the preview window")
    p.add_argument("--no-topmost", action="store_true",
                   help="do not keep the preview window above other windows")
    p.add_argument("--dry-run", action="store_true", help="log swipes instead of pressing keys")
    p.add_argument("--model", default=None, help="path to hand_landmarker.task (downloaded if missing)")
    p.add_argument("--width", type=int, default=640, help="camera width to ask for (default 640)")
    p.add_argument("--height", type=int, default=480, help="camera height to ask for (default 480)")
    p.add_argument("-v", "--verbose", action="store_true", help="more logging")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def list_cameras(max_index: int = 6) -> None:
    import cv2

    found = False
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            found = True
            print(f"camera {i}: works")
    if not found:
        print("No camera opened. Check that no other app is using it and that this "
              "terminal is allowed to use the camera.")


def open_camera(index: int, width: int, height: int):
    import cv2

    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera {index}. Try --list-cameras, close other apps "
            "using the camera, and check camera permission for your terminal."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def make_sender(args):
    style = KeyStyle(args.keys)
    if args.dry_run:
        return DryRunKeySender(style)
    from .keys import PynputKeySender

    return PynputKeySender(style)


def run(args) -> int:
    import cv2

    from .controller import GestureController
    from .model import ensure_model
    from .overlay import draw
    from .tracker import HandTracker

    config = SwipeConfig(arm_time=args.arm_time, cooldown=args.cooldown).with_sensitivity(
        args.sensitivity
    )
    model_path = ensure_model(args.model)
    sender = make_sender(args)
    cap = open_camera(args.camera, args.width, args.height)
    preview = not args.no_preview

    next_word = "right" if args.invert else "left"
    prev_word = "left" if args.invert else "right"
    style = KeyStyle(args.keys)
    log.info("Ready. Hold an open palm still, then swipe %s for next (%s) or %s for "
             "previous (%s).", next_word, key_name(SlideAction.NEXT, style),
             prev_word, key_name(SlideAction.PREVIOUS, style))
    log.info("Click your presentation so it has keyboard focus. %s",
             "Press q in the preview to quit." if preview else "Press Ctrl+C to quit.")

    last_action_text = None
    last_action_until = 0.0
    failures = 0
    try:
        with HandTracker(model_path) as tracker:
            controller = GestureController(tracker, SwipeDetector(config), sender, args.invert)
            if preview:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW, 480, 360)
                if not args.no_topmost:
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)

            while True:
                ok, frame = cap.read()
                if not ok:
                    failures += 1
                    if failures > 30:
                        raise RuntimeError("The camera stopped sending frames.")
                    time.sleep(0.05)
                    continue
                failures = 0

                frame = cv2.flip(frame, 1)  # mirror, so your left is the image's left
                now = time.monotonic()
                result = controller.step(frame, now)

                if result.action is not None:
                    last_action_text = "NEXT >" if result.action is SlideAction.NEXT else "< PREV"
                    last_action_until = now + 1.0

                if preview:
                    draw(frame, result.hand, result.open_palm, result.state,
                         controller.detector.arm_progress(),
                         last_action_text if now < last_action_until else None,
                         controller.paused)
                    cv2.imshow(WINDOW, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord(" "):
                        controller.paused = not controller.paused
                        log.info("Paused." if controller.paused else "Resumed.")
                    try:
                        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                            break  # window closed with its X button
                    except cv2.error:
                        break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if preview:
            cv2.destroyAllWindows()
    log.info("Stopped.")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.sensitivity <= 0:
        print("--sensitivity must be greater than 0", file=sys.stderr)
        return 2
    if args.list_cameras:
        list_cameras()
        return 0
    try:
        return run(args)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
