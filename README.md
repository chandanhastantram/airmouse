# 🖐️ Hand Gesture Mouse Control — Enhanced Edition

Control your computer mouse using hand gestures detected through your webcam.

Built with **OpenCV**, **MediaPipe**, **PyAutoGUI**, **NumPy**, **pycaw**, and **screen-brightness-control**.

---

## ✨ Features

### Core Gestures

| Gesture | Action |
|---|---|
| ☝️ Index finger up | Move cursor (Kalman-filtered, adaptive speed) |
| ✌️ Index + middle finger | Scroll mode |
| 👌 Thumb pinch index | Left click (multi-frame confirmed) |
| 🤏 Thumb pinch middle | Right click (multi-frame confirmed) |
| ✋ Open palm | Pause cursor |

### New Gestures

| Gesture | Action |
|---|---|
| 👌 Hold pinch > 0.4s | **Drag & Drop** — hold to drag, release to drop |
| 👌 Quick double-pinch | **Double Click** — pinch-release-pinch within 0.5s |
| 🤟 Ring + pinky up | **Volume Control** — move hand up/down to adjust |
| ✊ Fist + vertical movement | **Brightness Control** — adjust screen brightness |
| ✌️ Peace sign held still 1.5s | **Screenshot** — saves to Desktop with timestamp |
| 👌+☝️ Pinch + middle up | **Zoom** — Ctrl+scroll for maps, browsers, images |

### Technical Improvements

- 🎯 **Kalman Filter** — dramatically reduces cursor jitter vs. simple smoothing
- ⚡ **Adaptive Velocity** — slow hand = precision, fast hand = responsive sweeps
- 🔒 **Multi-frame Confirmation** — gestures must persist 3 frames before triggering (no false clicks)
- 🖐️ **Better Thumb Detection** — distance-based method works for both left and right hands
- 📊 **Live FPS & Latency** — real-time performance stats on the HUD
- ✨ **Gesture Trail** — fading cursor trail on the webcam feed
- 📊 **Status Bar** — live volume/brightness percentages and system info
- 🎯 **Progress Ring** — visual countdown for screenshot hold gesture

---

## 📋 Prerequisites

- **Python 3.8+**
- A working **webcam**
- **Windows** (volume control uses `pycaw`; brightness uses `screen-brightness-control`)

> **Note:** On macOS / Linux, the volume and brightness gestures will be disabled but everything else works.

---

## 🚀 Installation

1. **Clone or download** this folder.

2. **Create a virtual environment** (recommended):

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ Running

```bash
python hand_mouse.py
```

A window will appear showing your webcam feed with hand landmarks, gesture trail, FPS counter, and status bar.

**To exit**, press **`q`** or **`ESC`**.

---

## ⚙️ Configuration

All tunable constants are at the top of `hand_mouse.py`:

| Constant | Default | Description |
|---|---|---|
| `CAM_WIDTH` / `CAM_HEIGHT` | 640 × 480 | Webcam resolution |
| `ROI_LEFT`, `ROI_TOP`, etc. | 0.12 – 0.88 | Active region of the frame |
| `KALMAN_PROCESS_NOISE` | 0.01 | Kalman filter process noise |
| `KALMAN_MEASURE_NOISE` | 0.1 | Kalman filter measurement noise |
| `SMOOTHING_SLOW` / `SMOOTHING_FAST` | 0.65 / 0.15 | Adaptive smoothing range |
| `CLICK_COOLDOWN` | 0.30 s | Min time between repeated clicks |
| `GESTURE_CONFIRM_FRAMES` | 3 | Frames a gesture must persist to trigger |
| `PINCH_THRESHOLD` | 0.18 | Sensitivity for pinch detection |
| `SCROLL_SPEED` | 18 | Scroll sensitivity multiplier |
| `DRAG_HOLD_TIME` | 0.4 s | How long to hold pinch before dragging |
| `DOUBLE_CLICK_WINDOW` | 0.5 s | Max time between pinches for double-click |
| `SCREENSHOT_HOLD_TIME` | 1.5 s | Hold peace sign still for screenshot |
| `VOLUME_SENSITIVITY` | 1.8 | Volume change speed |
| `BRIGHTNESS_SENSITIVITY` | 2.0 | Brightness change speed |
| `TRAIL_LENGTH` | 30 | Number of gesture trail points |

---

## 🛠️ Troubleshooting

- **Webcam not detected** — Make sure no other application is using the camera.
- **Cursor too jittery** — Increase `KALMAN_MEASURE_NOISE` or decrease `KALMAN_PROCESS_NOISE`.
- **Clicks fire too often** — Increase `CLICK_COOLDOWN` or `GESTURE_CONFIRM_FRAMES`.
- **Gestures not recognised** — Ensure good lighting and keep your hand within the ROI rectangle.
- **Volume/brightness not working** — Ensure `pycaw` and `screen-brightness-control` are installed. These only work on Windows.
- **FPS too low** — Reduce `CAM_WIDTH`/`CAM_HEIGHT` or lower MediaPipe confidence thresholds.

---

## 📄 License

This project is provided as-is for educational purposes. Feel free to modify and redistribute.
