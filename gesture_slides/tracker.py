"""Thin wrapper around MediaPipe's HandLandmarker.

This is the only file that imports MediaPipe. In a Rust port it is the part
you swap out (for example for an ONNX hand model run with `ort`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from .geometry import Point


@dataclass(frozen=True)
class HandObservation:
    landmarks: List[Point]  # 21 points, normalised to the frame
    handedness: str         # "Left" or "Right" as MediaPipe reports it
    score: float


class HandTracker:
    def __init__(
        self,
        model_path: Path,
        min_detection_confidence: float = 0.6,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr, timestamp_ms: int) -> Optional[HandObservation]:
        """Find one hand in a BGR frame. Timestamps must keep increasing."""
        timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.hand_landmarks:
            return None

        landmarks = [Point(p.x, p.y) for p in result.hand_landmarks[0]]
        handedness, score = "Unknown", 0.0
        if result.handedness and result.handedness[0]:
            cat = result.handedness[0][0]
            handedness, score = cat.category_name, float(cat.score)
        return HandObservation(landmarks, handedness, score)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
