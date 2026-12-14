"""Make the two ONNX models the Rust version uses from MediaPipe's model file.

hand_landmarker.task is a zip holding two TensorFlow Lite models. This
unpacks them and converts each to ONNX with tf2onnx.

Use a separate virtual environment, because TensorFlow is large:

    python -m venv .venv-export
    .venv-export/bin/pip install tensorflow-cpu==2.22.0 tf2onnx==1.17.0 onnx==1.23.2 onnxruntime==1.32.0
    .venv-export/bin/python tools/export_onnx.py models/hand_landmarker.task models/onnx

(On Windows use .venv-export\\Scripts\\python.) Tested on Linux with
those versions and Python 3.13.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

EXPECTED = {
    # name: (input shape, output shapes)
    "hand_detector": ([1, 192, 192, 3], [[1, 2016, 18], [1, 2016, 1]]),
    "hand_landmarks_detector": ([1, 224, 224, 3], [[1, 63], [1, 1], [1, 1], [1, 63]]),
}


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    task, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        zipfile.ZipFile(task).extractall(tmp)
        for name in EXPECTED:
            src = Path(tmp) / f"{name}.tflite"
            dst = out_dir / f"{name}.onnx"
            subprocess.run(
                [sys.executable, "-m", "tf2onnx.convert", "--tflite", str(src),
                 "--output", str(dst), "--opset", "17"],
                check=True,
            )

    import onnxruntime as ort

    ok = True
    for name, (inp, outs) in EXPECTED.items():
        s = ort.InferenceSession(str(out_dir / f"{name}.onnx"))
        got_in = s.get_inputs()[0].shape
        got_out = [o.shape for o in s.get_outputs()]
        good = got_in == inp and got_out == outs
        ok &= good
        print(f"{name}: input {got_in}, outputs {got_out} {'OK' if good else 'UNEXPECTED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
