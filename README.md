# Gesture Slides

Change presentation slides with a hand swipe in front of your laptop webcam.

1. Raise an **open palm** (fingers straight) and hold it still for a moment. The bar at the bottom of the preview fills and turns green.
2. **Swipe left** for the next slide, **swipe right** for the previous one.
3. Hold still again before the next swipe. Moving your hand back after a swipe does not count, so the slide won't jump back.

It presses the Right / Left arrow keys (or Page Down / Page Up with `--keys page`), so it works with PowerPoint, Keynote, Google Slides, LibreOffice Impress, Canva and PDF viewers. **The presentation window must have keyboard focus**: start the app, then click once on your slides.

## Setup

You need **Python 3.12 or 3.13, 64-bit**. Check with `python --version` (or `python3 --version`).

### Windows

```powershell
cd gesture-slides
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m gesture_slides
```

If Windows asks, allow camera access under Settings > Privacy & security > Camera > "Let desktop apps access your camera".

### macOS (Apple Silicon: M1 or newer)

```bash
cd gesture-slides
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m gesture_slides
```

macOS needs two permissions for the app you run it from (Terminal, iTerm, or VS Code):

- **Camera**: macOS asks the first time. If you said no, turn it on in System Settings > Privacy & Security > Camera.
- **Accessibility** (to press keys): System Settings > Privacy & Security > Accessibility, add your terminal app and switch it on. Without this the swipes are detected but no slide moves.

Quit and reopen the terminal after changing either one.

Intel Macs: current MediaPipe has no Intel Mac build. An older one (`mediapipe==0.10.14` with Python 3.11) may work but this was not tested.

### Linux (Ubuntu and similar)

```bash
sudo apt install python3-venv libegl1 libgl1
cd gesture-slides
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m gesture_slides
```

Key presses work on an **X11** session. On **Wayland** (default on new Ubuntu and Fedora) most apps ignore simulated keys; pick "Ubuntu on Xorg" at the login screen, or run with `--dry-run` to check detection only.

The first run downloads MediaPipe's hand model (about 7.5 MB) to `~/.cache/gesture-slides/` (Windows: `%LOCALAPPDATA%\gesture-slides\`). To work offline, put `hand_landmarker.task` in a `models/` folder next to this README, or pass `--model path/to/hand_landmarker.task`.

## Options

| Flag | What it does |
| --- | --- |
| `--camera 1` | Use another camera. `--list-cameras` shows which ones open. |
| `--sensitivity 1.5` | Shorter swipe needed. `0.7` needs a longer one. Default `1.0` is about a fifth of the frame width. |
| `--arm-time 0.4` | Hold the open palm longer before a swipe counts. Default `0.25` s. |
| `--cooldown 1.0` | Wait longer after a swipe. Default `0.8` s. |
| `--invert` | Swipe right for next instead. |
| `--keys page` | Send Page Down / Page Up, like a presenter clicker. |
| `--no-preview` | No window. Quit with Ctrl+C. |
| `--no-topmost` | Don't keep the preview above other windows. |
| `--dry-run` | Show swipes in the log without pressing keys. Good for practice. |
| `-v` | More logging. |

In the preview window: **space** pauses and resumes, **q** or **Esc** quits.

## Tips for presenting

- Practise with `--dry-run` first and tune `--sensitivity`.
- Good front light helps. A bright window behind you makes tracking worse.
- Keep your hand roughly 0.5 to 2 m from the camera. Swipe at chest height across your body.
- Talking with your hands is fine: nothing fires unless the palm is open and held still first.
- The preview window floats on top. Drag it to a corner, or resize it; it does not need focus.

## How it works

```
camera frame ─► tracker.py (MediaPipe HandLandmarker: 21 points per hand)
             ─► geometry.py (open palm? where is the palm centre?)
             ─► swipe.py (state machine: idle → arming → armed → cooldown)
             ─► controller.py (swipe left = next, right = previous)
             ─► keys.py (pynput presses the key)
```

| File | Role | Depends on |
| --- | --- | --- |
| `gesture_slides/geometry.py` | Landmark maths, open-palm test | nothing |
| `gesture_slides/swipe.py` | Swipe state machine | nothing |
| `gesture_slides/keys.py` | Key presses, dry-run sender | pynput |
| `gesture_slides/tracker.py` | MediaPipe wrapper | mediapipe, OpenCV |
| `gesture_slides/model.py` | Model download | standard library |
| `gesture_slides/controller.py` | Frame in, key out | the files above |
| `gesture_slides/overlay.py` | Preview drawing | OpenCV |
| `gesture_slides/app.py` | Command line and camera loop | everything |

`geometry.py` and `swipe.py` are plain Python with no libraries, which is what makes the later Rust port straightforward.

## Rust version

`RUST_PLAN.md` is a step-by-step build plan for the Rust port, written so Claude Code can follow it. Supporting files:

- `reference/onnx_pipeline.py`: the hand tracker re-done with plain ONNX models (no MediaPipe), matching MediaPipe within about 2 px. This is what the Rust code ports.
- `tools/export_onnx.py`: makes the ONNX models from MediaPipe's model file.
- `models/`: the MediaPipe model and the two ONNX models. Not committed to git (see `.gitignore`); keep them locally or regenerate them.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

The tests feed made-up hand positions through the swipe logic and the controller, so they need no camera.

## What was and wasn't tested

- Tested on Linux with Python 3.13: all 29 unit tests pass, and the real MediaPipe model was run on a sample hand photo slid across frames, which produced Next then Previous as expected.
- **Not tested: a live webcam and real key presses**, because the build machine has no camera or screen. Windows and macOS were not run either. Please try `--dry-run` first on your laptop.
