"""Reference hand tracker using the ONNX models directly, no MediaPipe.

This is the exact recipe the Rust version should follow: palm detector,
rotated crop, landmark model, then tracking from the previous frame's
landmarks. It only needs numpy, OpenCV (for the affine warp) and
onnxruntime, and every step is written out so it maps to Rust one to one.

Run it against MediaPipe to check it matches:

    python reference/onnx_pipeline.py --models models/onnx --image some_hand.jpg

All coordinates inside are in pixels of the original frame unless named
otherwise.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

# ----------------------------------------------------------------- constants

DET_SIZE = 192            # palm detector input is 192 x 192 RGB
LMK_SIZE = 224            # landmark model input is 224 x 224 RGB
DET_SCORE_THRESHOLD = 0.5
NMS_IOU_THRESHOLD = 0.3
PRESENCE_THRESHOLD = 0.5  # below this the landmark model says "no hand"

# SSD anchor settings from MediaPipe's palm detection graph.
ANCHOR_STRIDES = (8, 16, 16, 16)
ANCHORS_PER_LAYER = 2     # aspect ratio 1.0 plus the interpolated scale

# Detection rect -> landmark crop (MediaPipe palm_detection_detection_to_roi).
DET_ROI_SCALE = 2.6
DET_ROI_SHIFT_Y = -0.5

# Landmarks -> next frame's crop (MediaPipe hand_landmark_landmarks_to_roi).
TRACK_ROI_SCALE = 2.0
TRACK_ROI_SHIFT_Y = -0.1
TRACK_LANDMARK_IDS = (0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18)


# --------------------------------------------------------------------- types

@dataclass
class Detection:
    score: float
    box: Tuple[float, float, float, float]  # xmin, ymin, xmax, ymax, normalised 0..1
    keypoints: np.ndarray                   # (7, 2) normalised 0..1; 0 = wrist, 2 = middle knuckle


@dataclass
class RotatedRect:
    cx: float
    cy: float
    w: float
    h: float
    rotation: float  # radians


@dataclass
class Hand:
    landmarks: np.ndarray  # (21, 3): x, y in pixels of the frame, z relative
    presence: float
    handedness: float      # model output; > 0.5 means "right hand" in a non-mirrored image
    roi: RotatedRect


# -------------------------------------------------------------------- anchors

def generate_anchors() -> np.ndarray:
    """2016 anchor centres (x, y), normalised. Layers with the same stride
    share one grid, so this gives 24*24*2 + 12*12*6 = 2016."""
    anchors = []
    i = 0
    while i < len(ANCHOR_STRIDES):
        stride = ANCHOR_STRIDES[i]
        repeats = 0
        while i < len(ANCHOR_STRIDES) and ANCHOR_STRIDES[i] == stride:
            repeats += ANCHORS_PER_LAYER
            i += 1
        grid = math.ceil(DET_SIZE / stride)
        for y in range(grid):
            for x in range(grid):
                for _ in range(repeats):
                    anchors.append(((x + 0.5) / grid, (y + 0.5) / grid))
    return np.array(anchors, dtype=np.float32)


ANCHORS = generate_anchors()
assert ANCHORS.shape == (2016, 2)


# ------------------------------------------------------------------ helpers

def normalize_radians(a: float) -> float:
    return a - 2 * math.pi * math.floor((a + math.pi) / (2 * math.pi))


def letterbox(frame_rgb: np.ndarray, size: int) -> Tuple[np.ndarray, float, float, float]:
    """Resize keeping aspect ratio, pad with black to size x size.

    Returns the image and (scale, pad_x, pad_y) as fractions of the padded
    square, used to undo the padding afterwards."""
    h, w = frame_rgb.shape[:2]
    side = max(h, w)
    pad_x = (side - w) / 2 / side
    pad_y = (side - h) / 2 / side
    square = np.zeros((side, side, 3), dtype=frame_rgb.dtype)
    ox, oy = (side - w) // 2, (side - h) // 2
    square[oy:oy + h, ox:ox + w] = frame_rgb
    resized = cv2.resize(square, (size, size), interpolation=cv2.INTER_LINEAR)
    return resized, side, pad_x, pad_y


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100, 100)))


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def weighted_nms(dets: List[Detection]) -> List[Detection]:
    """MediaPipe's WEIGHTED non-max suppression: overlapping boxes are
    averaged, weighted by score, instead of being dropped."""
    dets = sorted(dets, key=lambda d: d.score, reverse=True)
    out = []
    while dets:
        top = dets[0]
        group = [d for d in dets if iou(top.box, d.box) > NMS_IOU_THRESHOLD]
        dets = [d for d in dets if iou(top.box, d.box) <= NMS_IOU_THRESHOLD]
        ws = np.array([d.score for d in group])
        box = tuple(np.average([d.box for d in group], axis=0, weights=ws))
        kps = np.average([d.keypoints for d in group], axis=0, weights=ws)
        out.append(Detection(top.score, box, kps))
    return out


# ------------------------------------------------------------ palm detector

def detect_palms(session: ort.InferenceSession, frame_rgb: np.ndarray) -> List[Detection]:
    img, side, pad_x, pad_y = letterbox(frame_rgb, DET_SIZE)
    x = (img.astype(np.float32) / 255.0)[None]             # NHWC, 0..1
    raw_boxes, raw_scores = session.run(None, {session.get_inputs()[0].name: x})
    raw_boxes, raw_scores = raw_boxes[0], raw_scores[0, :, 0]

    scores = sigmoid(raw_scores)
    dets = []
    for i in np.nonzero(scores >= DET_SCORE_THRESHOLD)[0]:
        ax, ay = ANCHORS[i]
        r = raw_boxes[i] / DET_SIZE
        cx, cy, w, h = r[0] + ax, r[1] + ay, r[2], r[3]
        kps = r[4:18].reshape(7, 2) + np.array([ax, ay])
        dets.append(Detection(float(scores[i]), (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), kps))
    dets = weighted_nms(dets)

    # Undo the letterbox: padded-square coords -> frame coords (still 0..1).
    fh, fw = frame_rgb.shape[:2]
    sx, sy = side / fw, side / fh
    for d in dets:
        x0, y0, x1, y1 = d.box
        d.box = ((x0 - pad_x) * sx, (y0 - pad_y) * sy, (x1 - pad_x) * sx, (y1 - pad_y) * sy)
        d.keypoints = np.stack([(d.keypoints[:, 0] - pad_x) * sx, (d.keypoints[:, 1] - pad_y) * sy], axis=1)
    return dets


def detection_to_roi(d: Detection, fw: int, fh: int) -> RotatedRect:
    """Box + wrist/middle-knuckle direction -> rotated square crop."""
    x0, y0 = d.keypoints[0] * (fw, fh)
    x1, y1 = d.keypoints[2] * (fw, fh)
    rotation = normalize_radians(math.pi / 2 - math.atan2(-(y1 - y0), x1 - x0))
    bx0, by0, bx1, by1 = d.box
    rect = RotatedRect((bx0 + bx1) / 2 * fw, (by0 + by1) / 2 * fh,
                       (bx1 - bx0) * fw, (by1 - by0) * fh, rotation)
    return transform_rect(rect, DET_ROI_SCALE, DET_ROI_SHIFT_Y)


def transform_rect(r: RotatedRect, scale: float, shift_y: float) -> RotatedRect:
    """Shift along the rect's own (rotated) y axis, then square it on the
    long side and scale it up (MediaPipe RectTransformationCalculator)."""
    dx = -r.h * shift_y * math.sin(r.rotation)
    dy = r.h * shift_y * math.cos(r.rotation)
    side = max(r.w, r.h) * scale
    return RotatedRect(r.cx + dx, r.cy + dy, side, side, r.rotation)


# ---------------------------------------------------------- landmark model

def crop_matrix(roi: RotatedRect, size: int) -> np.ndarray:
    """2x3 affine matrix taking frame pixels to crop pixels (size x size)."""
    c, s = math.cos(roi.rotation), math.sin(roi.rotation)
    # crop -> frame: rotate the unit square by `rotation`, scale to roi size.
    a = roi.w / size
    m = np.array([
        [a * c, -a * s, roi.cx - a * c * size / 2 + a * s * size / 2],
        [a * s,  a * c, roi.cy - a * s * size / 2 - a * c * size / 2],
    ], dtype=np.float64)
    return cv2.invertAffineTransform(m)


def run_landmarks(session: ort.InferenceSession, frame_rgb: np.ndarray, roi: RotatedRect) -> Hand:
    m = crop_matrix(roi, LMK_SIZE)
    crop = cv2.warpAffine(frame_rgb, m, (LMK_SIZE, LMK_SIZE), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    x = (crop.astype(np.float32) / 255.0)[None]
    outs = session.run(None, {session.get_inputs()[0].name: x})
    by_name = {o.name: v for o, v in zip(session.get_outputs(), outs)}
    pts = by_name["Identity"].reshape(21, 3)       # pixels of the 224 crop
    presence = float(by_name["Identity_1"].reshape(-1)[0])
    handed = float(by_name["Identity_2"].reshape(-1)[0])

    inv = cv2.invertAffineTransform(m)             # crop -> frame
    xy = pts[:, :2] @ inv[:, :2].T + inv[:, 2]
    z = pts[:, 2:3] * (roi.w / LMK_SIZE)
    return Hand(np.hstack([xy, z]), presence, handed, roi)


def landmarks_to_roi(lm: np.ndarray) -> RotatedRect:
    """Next frame's crop from this frame's landmarks."""
    x0, y0 = lm[0, :2]
    mid = (lm[5, :2] + lm[13, :2]) / 2
    mid = (mid + lm[9, :2]) / 2
    rotation = normalize_radians(math.pi / 2 - math.atan2(-(mid[1] - y0), mid[0] - x0))

    pts = lm[list(TRACK_LANDMARK_IDS), :2]
    c, s = math.cos(-rotation), math.sin(-rotation)
    centre = pts.mean(axis=0)
    rel = pts - centre
    rx = rel[:, 0] * c - rel[:, 1] * s
    ry = rel[:, 0] * s + rel[:, 1] * c
    w, h = rx.max() - rx.min(), ry.max() - ry.min()
    mx, my = (rx.max() + rx.min()) / 2, (ry.max() + ry.min()) / 2
    c2, s2 = math.cos(rotation), math.sin(rotation)
    cx = centre[0] + mx * c2 - my * s2
    cy = centre[1] + mx * s2 + my * c2
    return transform_rect(RotatedRect(cx, cy, w, h, rotation), TRACK_ROI_SCALE, TRACK_ROI_SHIFT_Y)


# ------------------------------------------------------------------ tracker

class OnnxHandTracker:
    """One hand. Runs the palm detector only when no hand is being tracked."""

    def __init__(self, model_dir: Path) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.det = ort.InferenceSession(str(model_dir / "hand_detector.onnx"), opts)
        self.lmk = ort.InferenceSession(str(model_dir / "hand_landmarks_detector.onnx"), opts)
        self.roi: Optional[RotatedRect] = None

    def process(self, frame_rgb: np.ndarray) -> Optional[Hand]:
        fh, fw = frame_rgb.shape[:2]
        if self.roi is None:
            dets = detect_palms(self.det, frame_rgb)
            if not dets:
                return None
            self.roi = detection_to_roi(dets[0], fw, fh)
        hand = run_landmarks(self.lmk, frame_rgb, self.roi)
        if hand.presence < PRESENCE_THRESHOLD:
            self.roi = None
            return None
        self.roi = landmarks_to_roi(hand.landmarks)
        return hand


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", type=Path, required=True, help="folder with the two .onnx files")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--json", type=Path, default=None,
                   help="write the landmarks to this file, as a golden fixture for the Rust tests")
    p.add_argument("--compare-mediapipe", type=Path, default=None,
                   help="path to hand_landmarker.task, to print the difference from MediaPipe")
    args = p.parse_args()

    bgr = cv2.imread(str(args.image))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    fh, fw = rgb.shape[:2]
    tracker = OnnxHandTracker(args.models)
    hand = tracker.process(rgb)
    if hand is None:
        print("no hand found")
        return
    hand2 = tracker.process(rgb)  # second frame uses the tracking crop
    print(f"presence {hand.presence:.3f}, handedness {hand.handedness:.3f}")
    print("wrist px", hand.landmarks[0, :2].round(1), "index tip px", hand.landmarks[8, :2].round(1))

    if args.json:
        import json

        def roi_dict(r):
            return {"cx": r.cx, "cy": r.cy, "w": r.w, "h": r.h, "rotation": r.rotation}

        args.json.write_text(json.dumps({
            "image": args.image.name,
            "width": fw,
            "height": fh,
            "first_frame": {"roi": roi_dict(hand.roi), "presence": hand.presence,
                            "landmarks_px": hand.landmarks[:, :2].tolist()},
            "second_frame": {"roi": roi_dict(hand2.roi), "presence": hand2.presence,
                             "landmarks_px": hand2.landmarks[:, :2].tolist()},
        }, indent=1))
        print("wrote", args.json)

    if args.compare_mediapipe:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(args.compare_mediapipe)), num_hands=1))
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        lm.close()
        ref = np.array([(q.x * fw, q.y * fh) for q in res.hand_landmarks[0]])
        for name, h in (("detector crop", hand), ("tracking crop", hand2)):
            err = np.linalg.norm(h.landmarks[:, :2] - ref, axis=1)
            print(f"{name}: mean error {err.mean():.1f} px, max {err.max():.1f} px "
                  f"(hand is about {np.ptp(ref[:, 1]):.0f} px tall)")


if __name__ == "__main__":
    main()
