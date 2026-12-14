# Rust port of Gesture Slides: build plan for Claude Code

## Prompt to paste into Claude Code

> Build the Rust version of Gesture Slides by following RUST_PLAN.md in this folder, phase by phase. The Python code in `gesture_slides/` and `reference/onnx_pipeline.py` is the reference: match its behaviour and constants exactly. Do not start a phase until the previous phase's done check passes. Create the crate in a new `rust/` folder. Ask me before installing system packages or publishing anything.

---

## 0. What you are building

A command line app, `gesture-slides`, that watches the webcam, tracks one hand, and presses Right/Left arrow (or Page Down/Up) when the presenter holds an open palm still and then swipes. It must behave like the Python app in this folder:

- Same gesture: open palm, hold still for `arm_time`, quick sideways move of `min_distance`, cooldown, re-arm by holding still.
- Same defaults and flags (`--camera`, `--list-cameras`, `--sensitivity`, `--arm-time`, `--cooldown`, `--invert`, `--keys arrows|page`, `--no-preview`, `--no-topmost`, `--dry-run`, `--models`, `-v`).
- Swipe left = next slide, swipe right = previous, `--invert` swaps them. The frame is mirrored before anything else.

The one real difference: Python uses MediaPipe's own runtime. Rust runs the same two neural networks as ONNX files with ONNX Runtime (`ort` crate), and re-implements MediaPipe's pre and post processing. `reference/onnx_pipeline.py` already does exactly that in plain numpy, and matches MediaPipe within about 2 px. Port that file, not MediaPipe.

### Status of this plan (written 2026-12-14)

Checked on Linux x86_64 with rustc 1.97.0:

- The Cargo.toml below resolves and builds, including `nokhwa`, `enigo`, `minifb`, `imageproc` and `ort`.
- The ort, nokhwa, enigo, minifb and imageproc snippets in section 6 compile against those exact versions, and the ort snippet ran.
- `ort` 2.0.0-rc.15 loaded both ONNX models (through `load-dynamic` with ONNX Runtime 1.32.0) and returned the shapes listed in section 2.
- `reference/onnx_pipeline.py` matches MediaPipe's HandLandmarker on a sample photo: mean error 2.1 px from the detector crop, 1.9 px from the tracking crop.

**Not verified**, check these as you go:

- No camera, screen or keyboard output was available: nothing in phases 4 to 6 was run live.
- Windows and macOS were not built.
- `ort`'s default `download-binaries` feature was not tested (its download host was blocked on the build machine). It is the normal, documented setup and should work on a laptop.
- The image warp direction in `imageproc::Projection` (section 6.5): confirm with the golden test, it is the most likely place for a sign or inverse mistake.
- Licence of the MediaPipe hand models: believed to be Apache 2.0, as published by Google with MediaPipe, but not re-checked. Check before redistributing the model files.

---

## 1. Folder layout

```
gesture-slides/
  gesture_slides/         Python app (reference behaviour)
  reference/
    onnx_pipeline.py      Python ONNX pipeline: THE spec for the Rust tracker
  tests/                  Python tests: port each one
  tools/export_onnx.py    makes the ONNX models from MediaPipe's model file
  models/
    hand_landmarker.task  MediaPipe model (Python app)
    onnx/
      hand_detector.onnx
      hand_landmarks_detector.onnx
  rust/                   <- you create this
    Cargo.toml
    src/
      main.rs             CLI + camera loop        (Python: app.py)
      cli.rs              clap arguments           (Python: app.py build_parser)
      geometry.rs         landmark maths           (Python: geometry.py)
      swipe.rs            swipe state machine      (Python: swipe.py)
      controller.rs       frame in, key out        (Python: controller.py)
      keys.rs             enigo key presses        (Python: keys.py)
      camera.rs           nokhwa wrapper           (Python: OpenCV VideoCapture in app.py)
      preview.rs          minifb window + drawing  (Python: overlay.py)
      tracker/
        mod.rs            HandTracker: detect or track, one hand   (reference: OnnxHandTracker)
        anchors.rs        2016 SSD anchors          (reference: generate_anchors)
        palm.rs           palm detector + NMS       (reference: detect_palms, weighted_nms)
        roi.rs            rotated rects             (reference: detection_to_roi, landmarks_to_roi, transform_rect)
        landmarks.rs      crop + landmark model     (reference: crop_matrix, run_landmarks)
        session.rs        ort environment/sessions
    tests/
      swipe.rs            ports tests/test_swipe.py
      geometry.rs         ports tests/test_geometry.py
      controller.rs       ports tests/test_controller.py
      tracker_golden.rs   compares with reference JSON (phase 3)
      fixtures/           golden JSON + test image
```

Keep `geometry.rs`, `swipe.rs` and `controller.rs` free of camera, ONNX and window types so they test without hardware, exactly as in Python.

---

## 2. Model files

The tracker needs two ONNX files. Both come from MediaPipe's `hand_landmarker.task` (a zip of two TensorFlow Lite models), converted with tf2onnx.

**Option A (simplest):** use the copies in `models/onnx/` that come with this project. SHA-256 of those copies:

```
2e83c2bdb4b6b8b8d812d0c5e54decad2645adc1e1ccad45096da643975078cb  hand_detector.onnx
d64137545673b3805847eaec53667124e149f3ffefc08ac3788248d0a6bda67f  hand_landmarks_detector.onnx
fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  hand_landmarker.task
```

**Option B:** regenerate them. tf2onnx output is not byte-identical between runs, so check shapes, not hashes:

```bash
# download the .task file if models/ is empty
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
python -m venv .venv-export
.venv-export/bin/pip install tensorflow-cpu==2.22.0 tf2onnx==1.17.0 onnx==1.23.2 onnxruntime==1.32.0
.venv-export/bin/python tools/export_onnx.py models/hand_landmarker.task models/onnx
```

`export_onnx.py` prints OK for each model when the shapes are right. The `latest` URL can change; the hash above is the version this plan was checked against.

**Expected shapes (both models: float32, NHWC, RGB, values 0..1):**

| Model | Input `input_1` | Outputs |
| --- | --- | --- |
| hand_detector.onnx | [1, 192, 192, 3] | `Identity` [1, 2016, 18] raw boxes; `Identity_1` [1, 2016, 1] raw scores (apply sigmoid) |
| hand_landmarks_detector.onnx | [1, 224, 224, 3] | `Identity` [1, 63] 21 x (x, y, z) in crop pixels; `Identity_1` [1, 1] hand presence, already 0..1; `Identity_2` [1, 1] handedness, already 0..1; `Identity_3` [1, 63] world landmarks (unused) |

At runtime, look for the models in this order: `--models <dir>`, then `models/onnx` next to the executable, then the user cache dir (`dirs::cache_dir()/gesture-slides/onnx`). Do not download ONNX files at runtime in version 1; print a clear message saying where to put them.

---

## 3. Cargo.toml

Use exactly these versions (all checked to build together on 2026-12-14). `ort` is a release candidate and its API changes between candidates, so pin it with `=`.

```toml
[package]
name = "gesture-slides"
version = "0.1.0"
edition = "2024"
rust-version = "1.92"
description = "Change presentation slides with hand swipes in front of a webcam"
license = "MIT OR Apache-2.0"   # ask the user which licence they want
readme = "README.md"
keywords = ["gesture", "webcam", "presentation", "hand-tracking", "slides"]
categories = ["command-line-utilities", "computer-vision"]

[dependencies]
anyhow = "1.0.105"
clap = { version = "4.6.10", features = ["derive"] }
log = "0.4.35"
env_logger = "0.11.13"
ndarray = "0.17.2"
image = { version = "0.25.10", default-features = false, features = ["png", "jpeg"] }
imageproc = { version = "0.27.0", default-features = false }
ort = { version = "=2.0.0-rc.15", features = ["ndarray"] }
nokhwa = { version = "0.10.11", features = ["input-native"] }
enigo = "0.6.1"
minifb = "0.29.1"
dirs = "6"

[dev-dependencies]
serde = { version = "1", features = ["derive"] }
serde_json = "1"

[profile.release]
lto = "thin"
```

Notes:

- `ort` with default features downloads a prebuilt ONNX Runtime 1.31 at build time and copies it next to the binary. If that download is blocked, use `default-features = false, features = ["std", "ndarray", "tracing", "api-31", "load-dynamic"]` and load the library from a path at startup (`ort::init_from(path)`, section 6.1). A Python `onnxruntime` wheel contains a usable library (`onnxruntime/capi/libonnxruntime.so.*`, `.dylib` on macOS, `onnxruntime.dll` on Windows); version 1.32.0 worked on Linux.
- `dirs` was not part of the build check; any recent version is fine.
- Linux needs `libv4l-dev`/`libudev-dev`-style headers only if the build asks; on the test machine no extra packages were needed. For the preview window on X11, `libx11-dev`, `libxkbcommon-dev` may be needed on minimal systems (not verified).

---

## 4. The tracker algorithm (port of reference/onnx_pipeline.py)

Use `f32` everywhere except the affine maths, where `f64` is safer. All constants must match the reference file.

```
DET_SIZE = 192, LMK_SIZE = 224
DET_SCORE_THRESHOLD = 0.5, NMS_IOU_THRESHOLD = 0.3, PRESENCE_THRESHOLD = 0.5
ANCHOR_STRIDES = [8, 16, 16, 16], ANCHORS_PER_LAYER = 2
DET_ROI_SCALE = 2.6, DET_ROI_SHIFT_Y = -0.5
TRACK_ROI_SCALE = 2.0, TRACK_ROI_SHIFT_Y = -0.1
TRACK_LANDMARK_IDS = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]
```

Per frame (the frame is already mirrored, RGB):

1. **If no hand is being tracked, run the palm detector.**
   1. Letterbox: paste the frame centred on a black square of side `max(w, h)`, resize to 192 x 192 (bilinear). Remember `side`, `pad_x = (side - w) / 2 / side`, `pad_y = (side - h) / 2 / side`.
   2. Input tensor `[1, 192, 192, 3]` = pixel / 255.0.
   3. Anchors: for each group of equal strides, `grid = ceil(192 / stride)`, loop y, then x, then `repeats = 2 * layers_in_group` times, push `((x + 0.5) / grid, (y + 0.5) / grid)`. Result: 24x24x2 + 12x12x6 = 2016. Unit test the count and the first and last anchor.
   4. For each `i` with `sigmoid(score[i]) >= 0.5`: `r = raw_box[i] / 192`; centre `= (r[0] + ax, r[1] + ay)`, size `= (r[2], r[3])`; keypoint `k` = `(r[4 + 2k] + ax, r[5 + 2k] + ay)` for k in 0..7. Keypoint 0 is the wrist, keypoint 2 the middle finger knuckle.
   5. Weighted NMS: sort by score; take the top box, group every box with IoU > 0.3 against it, replace the group with its score-weighted average box and keypoints (score stays the top score); repeat on the rest.
   6. Undo the letterbox: `x_frame = (x - pad_x) * side / w`, `y_frame = (y - pad_y) * side / h` (still 0..1).
   7. ROI from the best detection: in pixels, `rotation = normalize(PI/2 - atan2(-(y_mid - y_wrist), x_mid - x_wrist))`, rect centre = box centre, size = box size, then `transform_rect(scale 2.6, shift_y -0.5)`.
2. **Run the landmark model on the ROI.**
   1. `transform_rect(r, scale, shift_y)`: `dx = -r.h * shift_y * sin(rot)`, `dy = r.h * shift_y * cos(rot)`, new centre `(cx + dx, cy + dy)`, side `= max(w, h) * scale`, square.
   2. Crop-to-frame affine (a = side / 224, c = cos(rot), s = sin(rot)):
      ```
      [ a*c, -a*s, cx - a*c*112 + a*s*112 ]
      [ a*s,  a*c, cy - a*s*112 - a*c*112 ]
      ```
      Warp the frame into a 224 x 224 crop with the inverse of this (frame to crop), bilinear, black border.
   3. Input = crop / 255.0. Outputs: landmarks (21 x 3, crop pixels), presence, handedness.
   4. If presence < 0.5: forget the ROI, report no hand.
   5. Map each landmark (x, y) back to frame pixels with the crop-to-frame affine.
3. **Next frame's ROI from these landmarks** (no detector while tracking holds):
   `mid = ((lm5 + lm13) / 2 + lm9) / 2`; `rotation = normalize(PI/2 - atan2(-(mid.y - lm0.y), mid.x - lm0.x))`; take the 12 TRACK_LANDMARK_IDS points, rotate them by `-rotation` about their mean, take the axis-aligned bounding box there, rotate its centre back, then `transform_rect(scale 2.0, shift_y -0.1)`.
4. `normalize(a) = a - 2*PI * floor((a + PI) / (2*PI))`.
5. Output landmarks normalised to 0..1 (divide by frame width and height) for the gesture code.

Performance target: 30 fps on a laptop CPU. Set `with_intra_threads(2)`. Reuse input buffers between frames.

---

## 5. The gesture logic (port of geometry.py and swipe.py)

### geometry.rs

- Landmark indices as constants (WRIST = 0, INDEX_PIP = 6, INDEX_TIP = 8, ... PINKY_TIP = 20).
- `palm_center` = mean of landmarks 0, 5, 9, 13, 17.
- `finger_extended(pip, tip)`: `dist(tip, wrist) > 1.15 * dist(pip, wrist)`.
- `is_open_palm`: at least 4 of the four long fingers extended (thumb ignored). False if fewer than 21 points.
- `HAND_CONNECTIONS` list for drawing, copied from geometry.py.

### swipe.rs

States `Idle, Arming, Armed, Cooldown`. Config defaults:

| Field | Default | Meaning |
| --- | --- | --- |
| arm_time | 0.25 s | open palm held still this long |
| still_tolerance | 0.05 | max drift in x or y while arming (frame fraction) |
| window | 0.5 s | swipe must happen within this time |
| min_distance | 0.20 | sideways travel needed; divided by `--sensitivity` |
| max_vertical_ratio | 0.7 | abs(dy) must be <= this * abs(dx) |
| cooldown | 0.8 s | nothing fires after a swipe |
| grace | 0.15 s | palm may close or vanish mid-swipe |

`update(t, Option<HandSample>) -> Option<Direction>` must follow `swipe.py` line for line: cooldown check first; armed handling with grace; otherwise reset when no open palm; start arming; restart arming on drift; arm after arm_time. In Armed: push `(t, x, y)`, drop entries older than `window`, compare with the oldest entry, fire `Right` if dx > 0 else `Left`, enter cooldown, clear history. Also `reset()` and `arm_progress()`.

Use `f64` seconds from `std::time::Instant` (`elapsed().as_secs_f64()` from app start) for `t`.

### controller.rs

`direction_to_action(dir, invert)`: Left means Next unless inverted. `GestureController<T: Tracker, S: KeySender>` with `paused`; when paused, reset the detector and send nothing. Make `Tracker` and `KeySender` traits so tests use fakes, just like `tests/test_controller.py`.

---

## 6. API snippets that compile with the pinned versions

These were compiled on 2026-12-14. They show the shape of each API; adapt as needed.

### 6.1 ort 2.0.0-rc.15

Sessions need an `Environment` in this version, and `SessionBuilder` errors are not `Send + Sync`, so map them to a string before using `?` with `anyhow`.

```rust
use anyhow::{anyhow, Result};
use ort::session::Session;
use ort::value::Tensor;

// Default features (library bundled at build time):
let env = ort::init().build()?;
// Or with the load-dynamic feature:
// let env = ort::init_from("/path/to/libonnxruntime.so")?.build()?;

let mut session = Session::builder(&env)?
    .with_intra_threads(2)
    .map_err(|e| anyhow!(e.to_string()))?
    .commit_from_file("models/onnx/hand_detector.onnx")?;

let input = Tensor::from_array(([1usize, 192, 192, 3], pixels_f32_vec))?;
let outputs = session.run(ort::inputs!["input_1" => input])?;
let (shape, boxes) = outputs["Identity"].try_extract_tensor::<f32>()?;   // shape [1, 2016, 18]
let (_, scores) = outputs["Identity_1"].try_extract_tensor::<f32>()?;
```

Both `outputs["Identity"]` and `outputs.iter()` were compiled and run.

### 6.2 nokhwa 0.10.11 (camera)

```rust
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{ApiBackend, CameraIndex, RequestedFormat, RequestedFormatType};
use nokhwa::Camera;

let fmt = RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
let mut cam = Camera::new(CameraIndex::Index(index), fmt)?;
cam.open_stream()?;
let rgb: image::RgbImage = cam.frame()?.decode_image::<RgbFormat>()?;
let cameras = nokhwa::query(ApiBackend::Auto)?;   // for --list-cameras
```

On macOS call `nokhwa::nokhwa_initialize(|granted| ...)` once before opening the camera, and wait for the callback, so macOS shows the camera permission prompt (not verified). Prefer a mode near 640 x 480 if the highest-frame-rate mode is large; smaller frames are faster to process.

### 6.3 enigo 0.6.1 (keys)

```rust
use enigo::{Direction, Enigo, Key, Keyboard, Settings};
let mut enigo = Enigo::new(&Settings::default())?;
enigo.key(Key::RightArrow, Direction::Click)?;   // LeftArrow, PageDown, PageUp
```

### 6.4 minifb 0.29.1 (preview)

```rust
use minifb::{Window, WindowOptions};
let mut w = Window::new("Gesture Slides (q to quit, space to pause)", 480, 360,
    WindowOptions { topmost: !no_topmost, resize: true, ..WindowOptions::default() })?;
w.update_with_buffer(&argb_u32_pixels, width, height)?;   // 0x00RRGGBB per pixel
let quit = w.is_key_down(minifb::Key::Q) || w.is_key_down(minifb::Key::Escape) || !w.is_open();
```

Draw the hand lines, palm dot, state text and arm bar with `imageproc::drawing` on the RGB image, then pack to `u32`. Text needs a font: use `ab_glyph` with a bundled TTF, or skip text and use coloured bars only in version 1. Match the colours in `overlay.py`.

### 6.5 imageproc 0.27.0 (rotated crop)

```rust
use imageproc::geometric_transformations::{warp_into, Border, Interpolation, Projection};
let proj = Projection::from_matrix([m00, m01, m02, m10, m11, m12, 0.0, 0.0, 1.0]).expect("invertible");
let mut crop = image::RgbImage::new(224, 224);
warp_into(&frame, proj, Interpolation::Bilinear, Border::Constant(image::Rgb([0, 0, 0])), &mut crop);
```

Which direction `Projection` maps (frame to crop, or crop to frame) is not verified. Pass the frame-to-crop matrix first; if the golden test in phase 3 fails with a large error, pass the inverse.

---

## 7. Phases

Do them in order. Each ends with a done check that must pass.

### Phase 1: crate, geometry and swipe logic

- `cargo new rust --name gesture-slides`, paste the Cargo.toml, add `geometry.rs`, `swipe.rs`.
- Port `tests/synthetic.py` (open hand and fist builders) and every test in `tests/test_geometry.py` and `tests/test_swipe.py` to `rust/tests/`. Same names, same numbers, same 30 fps clip helper.
- **Done:** `cargo build` and `cargo test` pass, with all 22 tests from those two files ported (the sensitivity test is two cases).

### Phase 2: keys and controller

- `keys.rs`: `KeySender` trait, `DryRunKeySender` (records and logs), `EnigoKeySender`; `KeyStyle::{Arrows, Page}`; `key_name()`.
- `controller.rs` with `Tracker` trait and a scripted fake tracker in tests.
- Port `tests/test_controller.py`.
- **Done:** `cargo test` passes, including the controller tests (swipe left is Next, right is Previous, invert, fist sends nothing, paused sends nothing).

### Phase 3: ONNX tracker

- `session.rs`, `anchors.rs`, `palm.rs`, `roi.rs`, `landmarks.rs`, `tracker/mod.rs` as in section 4.
- Make a golden fixture with the Python reference. Use any clear photo of one open hand (ask the user for one, or capture one in phase 4 and come back):
  ```bash
  pip install -r requirements.txt -r reference/requirements.txt
  python reference/onnx_pipeline.py --models models/onnx --image rust/tests/fixtures/hand.jpg \
      --json rust/tests/fixtures/hand_golden.json --compare-mediapipe models/hand_landmarker.task
  ```
  The script prints how far the reference is from MediaPipe (it was about 2 px on the test photo).
- `tests/tracker_golden.rs`: load the image, run the Rust tracker twice (detector frame, then tracking frame), compare the ROI and the 21 landmarks with the JSON. Skip the test with a message if the model files are missing.
- **Done:** `cargo test` passes; every landmark is within 3 px of the reference and ROI centres within 3 px, rotation within 0.02 rad. Also a unit test that the anchor count is 2016.

### Phase 4: camera loop with dry run

- `camera.rs` (open by index, read RGB frames, list cameras), `cli.rs` with the flags from section 0, `main.rs` loop: read frame, mirror (`image::imageops::flip_horizontal`), track, controller step, log.
- **Done:** `cargo run --release -- --dry-run --no-preview -v` on a laptop logs "would press Right arrow" when the user does the gesture, and runs at 25 fps or more (log the frame rate every 5 seconds with `-v`). This needs the user and a webcam: ask them to try it and tell you what they see.

### Phase 5: preview window and real key presses

- `preview.rs` with minifb; space pauses, q or Esc quits, closing the window quits.
- Real key presses through enigo when not `--dry-run`.
- **Done:** with a slide deck open and focused, the user can move forward and back with swipes. `cargo clippy -- -D warnings` is clean.

### Phase 6: packaging

- `rust/README.md`: install Rust, build, where the models go, permissions per OS (copy the Python README's camera and Accessibility notes; Wayland note for Linux).
- `cargo build --release` on each OS the user has. Check that the ONNX Runtime library is found next to the binary (with default `ort` features it is copied there).
- **Done:** `cargo publish --dry-run` succeeds (see section 9) and the release binary runs from a fresh folder that contains only the binary, the ONNX Runtime library and `models/onnx/`.

---

## 8. Cross-platform notes

| | Windows | macOS (Apple Silicon) | Linux |
| --- | --- | --- | --- |
| Camera | nokhwa Media Foundation backend | AVFoundation; call `nokhwa_initialize` first; terminal needs Camera permission | V4L2 (`/dev/video*`); user must be in the `video` group on some distros |
| Keys | enigo SendInput, works as is | Terminal (or the app) needs Accessibility permission, otherwise keys are silently dropped | X11 works; on Wayland enigo needs its experimental `wayland` or `libei_*` features, and many compositors still ignore it, so tell the user to use an Xorg session |
| ONNX Runtime | `onnxruntime.dll` next to the exe | `libonnxruntime.dylib` next to the binary | `libonnxruntime.so` next to the binary |
| Preview | minifb, `topmost` works | minifb; window must be created on the main thread | minifb on X11 |

None of the Windows or macOS rows were run during planning.

---

## 9. Publishing as a crate

- crates.io names `gesture-slides` and `gesture_slides` were free on 2026-12-14 (they count as the same name). Check again before publishing.
- crates.io limits a crate to 10 MB, and the models are about 15 MB, so **do not include the models in the crate**. Add `exclude = ["models/", "tests/fixtures/*.jpg"]` to Cargo.toml. Instead, attach `hand_detector.onnx` and `hand_landmarks_detector.onnx` to a GitHub release, and either document where to put them or add a `--download-models` flag later (with SHA-256 checks against the release files).
- Fill `repository`, `homepage` and `license` (ask the user), then `cargo publish --dry-run`.
- Publishing itself (`cargo publish`) and creating a GitHub release are public actions: ask the user first.
- For people who don't have Rust, `cargo-dist` can build release binaries per OS from GitHub Actions; leave that as a follow-up.

---

## 10. Pitfalls to watch for

- **Mirroring:** mirror the frame before tracking, as Python does, so "left" means the presenter's left. Do not mirror again when drawing.
- **Landmark order:** the landmark model returns x, y, z interleaved: index `3*i`, `3*i+1`, `3*i+2`.
- **Timestamps:** use one monotonic clock for the detector; never let `t` go backwards.
- **Focus:** key presses go to the focused window. The preview window must not take focus (minifb windows can grab it when created; tell the user to click the slides afterwards).
- **Detector every frame is wasteful:** only run it when tracking is lost (presence < 0.5), as in the reference.
- **Thread count:** more ONNX threads is not faster for these small models; 2 is a good start.
