"""
Hand Gesture Mouse Control — Enhanced Edition
================================================
Control your computer mouse using hand gestures detected through a webcam.

Uses:
  - OpenCV      : Real-time webcam capture and display
  - MediaPipe   : Hand detection and 21-landmark tracking
  - PyAutoGUI   : System mouse control (move, click, scroll, hotkeys)
  - NumPy       : Coordinate interpolation, Kalman filtering
  - pycaw       : Windows system volume control
  - screen_brightness_control : Screen brightness adjustment

Core Gestures:
  Index finger up              →  Move cursor (adaptive velocity)
  Thumb ↔ index pinch          →  Left click (multi-frame confirmed)
  Thumb ↔ middle pinch         →  Right click (multi-frame confirmed)
  Two-finger vertical slide    →  Scroll up / down
  Open palm (all fingers)      →  Pause cursor movement

New Gestures:
  Hold pinch > 0.4 s           →  Drag & drop
  Quick pinch-release-pinch    →  Double click
  Ring + pinky up only         →  Volume control (vertical hand movement)
  Fist + vertical movement     →  Brightness control
  Peace sign held 1.5 s still  →  Screenshot (saved to Desktop)
  Pinch + middle finger up     →  Zoom (Ctrl+scroll)

Press 'q' or ESC to quit.
"""

import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import math
import os
import ctypes
from collections import deque
from datetime import datetime

# ──────────────────────────────────────────────
# Optional imports (degrade gracefully)
# ──────────────────────────────────────────────
try:
    from ctypes import cast, POINTER
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    _devices = AudioUtilities.GetSpeakers()
    _interface = _devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    volume_ctrl = cast(_interface, POINTER(IAudioEndpointVolume))
    VOL_RANGE = volume_ctrl.GetVolumeRange()  # (min, max, increment)
    HAS_VOLUME = True
except Exception:
    HAS_VOLUME = False
    volume_ctrl = None
    VOL_RANGE = (-65.25, 0.0, 0.5)

try:
    import screen_brightness_control as sbc
    HAS_BRIGHTNESS = True
except Exception:
    HAS_BRIGHTNESS = False


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

# Webcam settings
CAM_WIDTH = 640
CAM_HEIGHT = 480

# Region of interest (fraction of the frame)
ROI_LEFT   = 0.12
ROI_TOP    = 0.12
ROI_RIGHT  = 0.88
ROI_BOTTOM = 0.88

# Kalman filter process / measurement noise
KALMAN_PROCESS_NOISE  = 1e-2
KALMAN_MEASURE_NOISE  = 1e-1

# Adaptive velocity parameters
VELOCITY_SLOW_THRESHOLD  = 0.008   # Normalised hand-speed below this = slow
VELOCITY_FAST_THRESHOLD  = 0.05    # Above this = fast
SMOOTHING_SLOW = 0.65              # Heavy smoothing when moving slowly (precision)
SMOOTHING_FAST = 0.15              # Light smoothing when moving fast (responsive)

# Click cooldown (seconds)
CLICK_COOLDOWN = 0.30

# Multi-frame gesture confirmation (frames a gesture must persist)
GESTURE_CONFIRM_FRAMES = 3

# Pinch-distance threshold (normalised to hand size)
PINCH_THRESHOLD = 0.18

# Scroll sensitivity
SCROLL_SPEED = 18

# Drag activation hold time (seconds)
DRAG_HOLD_TIME = 0.4

# Double-click window (seconds)
DOUBLE_CLICK_WINDOW = 0.5

# Screenshot hold time (seconds)
SCREENSHOT_HOLD_TIME = 1.5
SCREENSHOT_STILL_THRESHOLD = 0.012   # Max normalised movement to count as "still"

# Volume & Brightness sensitivity
VOLUME_SENSITIVITY   = 1.8
BRIGHTNESS_SENSITIVITY = 2.0

# Gesture trail settings
TRAIL_LENGTH = 30          # Number of trail points
TRAIL_FADE = True          # Fade older points

# MediaPipe confidence
MIN_DETECTION_CONFIDENCE = 0.75
MIN_TRACKING_CONFIDENCE  = 0.75


# ──────────────────────────────────────────────
# Screen size
# ──────────────────────────────────────────────
SCREEN_W, SCREEN_H = pyautogui.size()
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0


# ──────────────────────────────────────────────
# MediaPipe setup
# ──────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
)

# ──────────────────────────────────────────────
# Landmark indices
# ──────────────────────────────────────────────
FINGER_TIPS = [
    mp_hands.HandLandmark.INDEX_FINGER_TIP,
    mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
    mp_hands.HandLandmark.RING_FINGER_TIP,
    mp_hands.HandLandmark.PINKY_TIP,
]
FINGER_PIPS = [
    mp_hands.HandLandmark.INDEX_FINGER_PIP,
    mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
    mp_hands.HandLandmark.RING_FINGER_PIP,
    mp_hands.HandLandmark.PINKY_PIP,
]
THUMB_TIP = mp_hands.HandLandmark.THUMB_TIP
THUMB_IP  = mp_hands.HandLandmark.THUMB_IP
THUMB_MCP = mp_hands.HandLandmark.THUMB_MCP

INDEX_TIP  = mp_hands.HandLandmark.INDEX_FINGER_TIP
MIDDLE_TIP = mp_hands.HandLandmark.MIDDLE_FINGER_TIP
RING_TIP   = mp_hands.HandLandmark.RING_FINGER_TIP
PINKY_TIP  = mp_hands.HandLandmark.PINKY_TIP
WRIST      = mp_hands.HandLandmark.WRIST


# ══════════════════════════════════════════════
#  Kalman Filter (2D position + velocity)
# ══════════════════════════════════════════════

class KalmanFilter2D:
    """A simple 2D Kalman filter tracking (x, y) position and velocity."""

    def __init__(self):
        # State: [x, y, vx, vy]
        self.state = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 1000  # Large initial uncertainty

        # State transition (constant velocity model, dt filled each step)
        self.F = np.eye(4, dtype=np.float64)

        # Measurement matrix (we observe x, y)
        self.H = np.zeros((2, 4), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0

        # Process noise
        self.Q = np.eye(4, dtype=np.float64) * KALMAN_PROCESS_NOISE
        # Measurement noise
        self.R = np.eye(2, dtype=np.float64) * KALMAN_MEASURE_NOISE

        self._initialised = False

    def predict(self, dt: float):
        self.F[0, 2] = dt
        self.F[1, 3] = dt
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray):
        """z = [measured_x, measured_y]"""
        if not self._initialised:
            self.state[0] = z[0]
            self.state[1] = z[1]
            self._initialised = True
            return
        y = z - self.H @ self.state
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

    @property
    def position(self):
        return self.state[0], self.state[1]

    @property
    def velocity(self):
        return math.hypot(self.state[2], self.state[3])


# ══════════════════════════════════════════════
#  Helper functions
# ══════════════════════════════════════════════

def landmark_px(landmark, frame_w, frame_h):
    """Convert a normalised MediaPipe landmark to pixel coordinates."""
    return int(landmark.x * frame_w), int(landmark.y * frame_h)


def distance(lm1, lm2):
    """Euclidean distance between two landmarks (normalised coords)."""
    return math.hypot(lm1.x - lm2.x, lm1.y - lm2.y)


def hand_size(landmarks):
    """Approximate hand size as wrist → middle-finger-tip distance."""
    return distance(landmarks[WRIST], landmarks[MIDDLE_TIP])


def fingers_up(landmarks):
    """Return [index, middle, ring, pinky] booleans for raised fingers."""
    return [
        landmarks[tip].y < landmarks[pip].y
        for tip, pip in zip(FINGER_TIPS, FINGER_PIPS)
    ]


def thumb_extended(landmarks):
    """
    Robust thumb detection using distance:
    thumb is extended when TIP is farther from wrist than MCP.
    Works for both left and right hands.
    """
    d_tip = distance(landmarks[THUMB_TIP], landmarks[WRIST])
    d_mcp = distance(landmarks[THUMB_MCP], landmarks[WRIST])
    return d_tip > d_mcp * 1.2


def is_pinch(landmarks, tip_id, threshold=PINCH_THRESHOLD):
    """Check if thumb tip is pinching (close to) a given fingertip."""
    h = hand_size(landmarks)
    if h == 0:
        return False
    d = distance(landmarks[THUMB_TIP], landmarks[tip_id])
    return (d / h) < threshold


def is_fist(landmarks):
    """All four fingers are down (curled) and thumb is not extended."""
    fu = fingers_up(landmarks)
    return not any(fu) and not thumb_extended(landmarks)


# ══════════════════════════════════════════════
#  Gesture Detection (raw, before confirmation)
# ══════════════════════════════════════════════

def detect_gesture_raw(landmarks):
    """
    Analyse landmarks and return a raw gesture string.
    Priority order ensures pinch gestures take precedence.
    """
    fu = fingers_up(landmarks)
    idx_up, mid_up, ring_up, pinky_up = fu

    # --- Pinch gestures (highest priority) ---
    # Zoom: pinch index + middle finger extended
    if is_pinch(landmarks, INDEX_TIP) and mid_up and not ring_up and not pinky_up:
        return "zoom"

    if is_pinch(landmarks, INDEX_TIP):
        return "left_click"

    if is_pinch(landmarks, MIDDLE_TIP):
        return "right_click"

    # --- Fist → brightness ---
    if is_fist(landmarks):
        return "brightness"

    # --- Open palm (all four fingers + thumb) ---
    if all(fu) and thumb_extended(landmarks):
        return "pause"

    # --- Volume: ring + pinky only ---
    if not idx_up and not mid_up and ring_up and pinky_up:
        return "volume"

    # --- Two-finger scroll (index + middle up, others down) ---
    if idx_up and mid_up and not ring_up and not pinky_up:
        return "scroll"

    # --- Index finger only → move ---
    if idx_up and not mid_up and not ring_up and not pinky_up:
        return "move"

    return "none"


# ══════════════════════════════════════════════
#  HUD Drawing
# ══════════════════════════════════════════════

GESTURE_COLORS = {
    "move":        (0, 255, 0),
    "left_click":  (0, 100, 255),
    "right_click": (0, 0, 255),
    "scroll":      (255, 255, 0),
    "pause":       (200, 200, 200),
    "drag":        (255, 0, 255),
    "double_click":(0, 255, 255),
    "volume":      (255, 165, 0),
    "brightness":  (0, 215, 255),
    "screenshot":  (128, 255, 0),
    "zoom":        (255, 100, 100),
    "none":        (100, 100, 100),
}

GESTURE_LABELS = {
    "move":        "MOVE CURSOR",
    "left_click":  "LEFT CLICK",
    "right_click": "RIGHT CLICK",
    "scroll":      "SCROLL",
    "pause":       "PAUSED",
    "drag":        "DRAGGING",
    "double_click":"DOUBLE CLICK",
    "volume":      "VOLUME",
    "brightness":  "BRIGHTNESS",
    "screenshot":  "SCREENSHOT (hold still...)",
    "zoom":        "ZOOM",
    "none":        "No Gesture",
}


def draw_roi(frame):
    h, w, _ = frame.shape
    x1, y1 = int(w * ROI_LEFT), int(h * ROI_TOP)
    x2, y2 = int(w * ROI_RIGHT), int(h * ROI_BOTTOM)
    # Rounded corners effect
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1, cv2.LINE_AA)
    # Corner accents
    corner_len = 20
    accent_color = (0, 200, 200)
    for cx, cy, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1),
                            (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), accent_color, 2, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), accent_color, 2, cv2.LINE_AA)


def draw_gesture_label(frame, gesture, extra=""):
    label = GESTURE_LABELS.get(gesture, gesture)
    if extra:
        label += f"  {extra}"
    color = GESTURE_COLORS.get(gesture, (255, 255, 255))

    # Background pill
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    cv2.rectangle(frame, (8, 8), (tw + 24, th + 22), (0, 0, 0), -1)
    cv2.rectangle(frame, (8, 8), (tw + 24, th + 22), color, 2, cv2.LINE_AA)
    cv2.putText(frame, label, (16, th + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)


def draw_fps(frame, fps, latency_ms):
    h, w, _ = frame.shape
    text = f"FPS: {fps:.0f} | Latency: {latency_ms:.0f}ms"
    cv2.putText(frame, text, (w - 300, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 1, cv2.LINE_AA)


def draw_status_bar(frame, gesture, vol_pct=None, bright_pct=None):
    """Draw a status bar at the bottom with system info."""
    h, w, _ = frame.shape
    cv2.rectangle(frame, (0, h - 50), (w, h), (20, 20, 20), -1)

    parts = []
    if vol_pct is not None:
        parts.append(f"Vol: {vol_pct:.0f}%")
    if bright_pct is not None:
        parts.append(f"Bright: {bright_pct:.0f}%")
    parts.append("Q/ESC=Quit")

    text = "  |  ".join(parts)
    cv2.putText(frame, text, (10, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)


def draw_gesture_trail(frame, trail_points):
    """Draw a fading trail of recent finger positions."""
    n = len(trail_points)
    if n < 2:
        return
    for i in range(1, n):
        alpha = i / n  # 0..1, newer = brighter
        thickness = max(1, int(alpha * 4))
        r = int(0 + 255 * alpha)
        g = int(200 * alpha)
        b = int(255 - 200 * alpha)
        cv2.line(frame, trail_points[i - 1], trail_points[i], (b, g, r), thickness, cv2.LINE_AA)


def draw_progress_ring(frame, cx, cy, progress, radius=25, color=(0, 255, 200)):
    """Draw a circular progress indicator (0.0 to 1.0)."""
    angle = int(progress * 360)
    cv2.ellipse(frame, (cx, cy), (radius, radius), -90, 0, angle, color, 3, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), radius, (60, 60, 60), 1, cv2.LINE_AA)


def draw_volume_bar(frame, pct):
    """Draw a vertical volume bar on the left side of the frame."""
    h, w, _ = frame.shape
    bar_x = 30
    bar_w = 18
    bar_h = 200
    bar_y = (h - bar_h) // 2

    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    fill_h = int(bar_h * pct / 100)
    fill_y = bar_y + bar_h - fill_h
    color = (0, int(255 * pct / 100), int(255 * (1 - pct / 100)))
    cv2.rectangle(frame, (bar_x, fill_y), (bar_x + bar_w, bar_y + bar_h), color, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (180, 180, 180), 1)
    cv2.putText(frame, f"{pct:.0f}%", (bar_x - 5, bar_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, "VOL", (bar_x - 2, bar_y + bar_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)


def draw_brightness_bar(frame, pct):
    """Draw a vertical brightness bar on the right side of the frame."""
    h, w, _ = frame.shape
    bar_x = w - 48
    bar_w = 18
    bar_h = 200
    bar_y = (h - bar_h) // 2

    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    fill_h = int(bar_h * pct / 100)
    fill_y = bar_y + bar_h - fill_h
    color = (0, int(215 * pct / 100), 255)
    cv2.rectangle(frame, (bar_x, fill_y), (bar_x + bar_w, bar_y + bar_h), color, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (180, 180, 180), 1)
    cv2.putText(frame, f"{pct:.0f}%", (bar_x - 5, bar_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, "BRT", (bar_x, bar_y + bar_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)


# ══════════════════════════════════════════════
#  Volume / Brightness helpers
# ══════════════════════════════════════════════

def get_volume_pct():
    if not HAS_VOLUME:
        return 50.0
    try:
        return volume_ctrl.GetMasterVolumeLevelScalar() * 100
    except Exception:
        return 50.0


def set_volume_pct(pct):
    if not HAS_VOLUME:
        return
    pct = max(0.0, min(100.0, pct))
    try:
        volume_ctrl.SetMasterVolumeLevelScalar(pct / 100, None)
    except Exception:
        pass


def get_brightness_pct():
    if not HAS_BRIGHTNESS:
        return 50.0
    try:
        b = sbc.get_brightness(display=0)
        return b[0] if isinstance(b, list) else b
    except Exception:
        return 50.0


def set_brightness_pct(pct):
    if not HAS_BRIGHTNESS:
        return
    pct = int(max(0, min(100, pct)))
    try:
        sbc.set_brightness(pct, display=0)
    except Exception:
        pass


# ══════════════════════════════════════════════
#  Main loop
# ══════════════════════════════════════════════

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Exiting.")
        return

    # ── State variables ──────────────────────────
    kalman = KalmanFilter2D()
    prev_x, prev_y = SCREEN_W // 2, SCREEN_H // 2
    prev_idx_x, prev_idx_y = 0.5, 0.5  # Previous index finger normalised pos

    last_click_time = 0.0
    prev_scroll_y = None

    # Multi-frame gesture confirmation
    gesture_history = deque(maxlen=GESTURE_CONFIRM_FRAMES)
    confirmed_gesture = "none"

    # Drag state
    is_dragging = False
    pinch_start_time = 0.0

    # Double-click state
    last_click_release_time = 0.0
    was_pinching = False

    # Screenshot state
    peace_start_time = 0.0
    peace_start_pos = None

    # Volume / brightness state
    prev_hand_y = None
    current_vol = get_volume_pct()
    current_bright = get_brightness_pct()

    # Gesture trail
    trail = deque(maxlen=TRAIL_LENGTH)

    # FPS tracking
    fps_time = time.time()
    fps_counter = 0
    display_fps = 0.0

    prev_time = time.time()

    print("[INFO] Hand Gesture Mouse Control (Enhanced) started. Press 'q' or ESC to quit.")
    if HAS_VOLUME:
        print("[INFO] Volume control: ENABLED")
    else:
        print("[WARN] Volume control: DISABLED (pycaw not installed)")
    if HAS_BRIGHTNESS:
        print("[INFO] Brightness control: ENABLED")
    else:
        print("[WARN] Brightness control: DISABLED (screen-brightness-control not installed)")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        frame_h, frame_w, _ = frame.shape

        now = time.time()
        dt = now - prev_time
        prev_time = now

        # FPS calculation
        fps_counter += 1
        if now - fps_time >= 1.0:
            display_fps = fps_counter / (now - fps_time)
            fps_counter = 0
            fps_time = now
        latency_ms = dt * 1000

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        raw_gesture = "none"
        display_gesture = confirmed_gesture
        extra_hud = ""

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            lm = hand_landmarks.landmark

            # Draw hand skeleton
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )

            # Raw gesture detection
            raw_gesture = detect_gesture_raw(lm)

            # ── Multi-frame confirmation ─────────────
            gesture_history.append(raw_gesture)
            if len(gesture_history) == GESTURE_CONFIRM_FRAMES and len(set(gesture_history)) == 1:
                confirmed_gesture = gesture_history[0]
            # If gesture changes, keep the old confirmed until new one is stable
            display_gesture = confirmed_gesture

            # Kalman filter step
            ix_norm, iy_norm = lm[INDEX_TIP].x, lm[INDEX_TIP].y
            kalman.predict(dt)
            kalman.update(np.array([ix_norm, iy_norm]))

            # Adaptive velocity: compute hand speed
            hand_speed = math.hypot(ix_norm - prev_idx_x, iy_norm - prev_idx_y) / max(dt, 0.001)
            prev_idx_x, prev_idx_y = ix_norm, iy_norm

            # Map speed to smoothing factor
            speed_ratio = np.clip(
                (hand_speed - VELOCITY_SLOW_THRESHOLD) /
                max(VELOCITY_FAST_THRESHOLD - VELOCITY_SLOW_THRESHOLD, 0.001),
                0.0, 1.0
            )
            adaptive_smooth = SMOOTHING_SLOW + (SMOOTHING_FAST - SMOOTHING_SLOW) * speed_ratio

            # Trail update (pixel position of index finger)
            trail_px = landmark_px(lm[INDEX_TIP], frame_w, frame_h)
            trail.append(trail_px)

            # ── MOVE CURSOR ──────────────────────────
            if confirmed_gesture == "move":
                kx, ky = kalman.position
                screen_x = int(np.interp(kx, [ROI_LEFT, ROI_RIGHT], [0, SCREEN_W]))
                screen_y = int(np.interp(ky, [ROI_TOP, ROI_BOTTOM], [0, SCREEN_H]))
                screen_x = max(0, min(SCREEN_W - 1, screen_x))
                screen_y = max(0, min(SCREEN_H - 1, screen_y))

                curr_x = int(prev_x + (screen_x - prev_x) * (1 - adaptive_smooth))
                curr_y = int(prev_y + (screen_y - prev_y) * (1 - adaptive_smooth))

                pyautogui.moveTo(curr_x, curr_y, _pause=False)
                prev_x, prev_y = curr_x, curr_y
                prev_scroll_y = None
                prev_hand_y = None

            # ── LEFT CLICK / DRAG / DOUBLE CLICK ─────
            elif confirmed_gesture == "left_click":
                if not was_pinching:
                    # Pinch just started
                    pinch_start_time = now
                    was_pinching = True

                    # Check for double-click: quick re-pinch
                    if now - last_click_release_time < DOUBLE_CLICK_WINDOW and last_click_release_time > 0:
                        if now - last_click_time > CLICK_COOLDOWN:
                            if is_dragging:
                                pyautogui.mouseUp(_pause=False)
                                is_dragging = False
                            pyautogui.doubleClick(_pause=False)
                            last_click_time = now
                            last_click_release_time = 0
                            display_gesture = "double_click"
                    else:
                        # Single click
                        if now - last_click_time > CLICK_COOLDOWN and not is_dragging:
                            pyautogui.click(_pause=False)
                            last_click_time = now

                # Check for drag: held pinch
                if was_pinching and (now - pinch_start_time > DRAG_HOLD_TIME) and not is_dragging:
                    pyautogui.mouseDown(_pause=False)
                    is_dragging = True

                if is_dragging:
                    display_gesture = "drag"
                    # Move while dragging
                    kx, ky = kalman.position
                    screen_x = int(np.interp(kx, [ROI_LEFT, ROI_RIGHT], [0, SCREEN_W]))
                    screen_y = int(np.interp(ky, [ROI_TOP, ROI_BOTTOM], [0, SCREEN_H]))
                    screen_x = max(0, min(SCREEN_W - 1, screen_x))
                    screen_y = max(0, min(SCREEN_H - 1, screen_y))
                    curr_x = int(prev_x + (screen_x - prev_x) * (1 - adaptive_smooth))
                    curr_y = int(prev_y + (screen_y - prev_y) * (1 - adaptive_smooth))
                    pyautogui.moveTo(curr_x, curr_y, _pause=False)
                    prev_x, prev_y = curr_x, curr_y

                prev_scroll_y = None
                prev_hand_y = None

            # ── RIGHT CLICK ──────────────────────────
            elif confirmed_gesture == "right_click":
                if now - last_click_time > CLICK_COOLDOWN:
                    pyautogui.rightClick(_pause=False)
                    last_click_time = now
                prev_scroll_y = None
                prev_hand_y = None
                was_pinching = False

            # ── SCROLL ───────────────────────────────
            elif confirmed_gesture == "scroll":
                avg_y = (lm[INDEX_TIP].y + lm[MIDDLE_TIP].y) / 2.0

                # Check for screenshot: peace sign held still
                if peace_start_pos is None:
                    peace_start_time = now
                    peace_start_pos = (lm[INDEX_TIP].x, lm[INDEX_TIP].y)
                else:
                    movement = math.hypot(
                        lm[INDEX_TIP].x - peace_start_pos[0],
                        lm[INDEX_TIP].y - peace_start_pos[1]
                    )
                    if movement < SCREENSHOT_STILL_THRESHOLD:
                        hold_time = now - peace_start_time
                        if hold_time >= SCREENSHOT_HOLD_TIME:
                            # Take screenshot!
                            desktop = os.path.join(os.path.expanduser("~"), "Desktop")
                            fname = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                            fpath = os.path.join(desktop, fname)
                            try:
                                pyautogui.screenshot(fpath)
                                print(f"[INFO] Screenshot saved: {fpath}")
                            except Exception as e:
                                print(f"[WARN] Screenshot failed: {e}")
                            peace_start_time = now
                            peace_start_pos = None
                            display_gesture = "screenshot"
                        else:
                            # Show progress
                            progress = hold_time / SCREENSHOT_HOLD_TIME
                            tip_px = landmark_px(lm[INDEX_TIP], frame_w, frame_h)
                            draw_progress_ring(frame, tip_px[0], tip_px[1] - 40, progress)
                            display_gesture = "screenshot"
                            extra_hud = f"{hold_time:.1f}s / {SCREENSHOT_HOLD_TIME}s"
                    else:
                        # Hand moved — normal scroll
                        peace_start_pos = (lm[INDEX_TIP].x, lm[INDEX_TIP].y)
                        peace_start_time = now

                        if prev_scroll_y is not None:
                            delta = prev_scroll_y - avg_y
                            scroll_amount = int(delta * SCROLL_SPEED * 100)
                            if abs(scroll_amount) > 0:
                                pyautogui.scroll(scroll_amount, _pause=False)
                        prev_scroll_y = avg_y

                was_pinching = False
                prev_hand_y = None

            # ── ZOOM ────────────────────────────────
            elif confirmed_gesture == "zoom":
                avg_y = (lm[INDEX_TIP].y + lm[MIDDLE_TIP].y) / 2.0
                if prev_scroll_y is not None:
                    delta = prev_scroll_y - avg_y
                    scroll_amount = int(delta * SCROLL_SPEED * 80)
                    if abs(scroll_amount) > 0:
                        pyautogui.keyDown('ctrl', _pause=False)
                        pyautogui.scroll(scroll_amount, _pause=False)
                        pyautogui.keyUp('ctrl', _pause=False)
                prev_scroll_y = avg_y
                was_pinching = False
                prev_hand_y = None

            # ── VOLUME CONTROL ───────────────────────
            elif confirmed_gesture == "volume":
                wrist_y = lm[WRIST].y
                if prev_hand_y is not None:
                    delta = prev_hand_y - wrist_y  # up = positive
                    current_vol = get_volume_pct()
                    new_vol = current_vol + delta * VOLUME_SENSITIVITY * 100
                    set_volume_pct(new_vol)
                    current_vol = get_volume_pct()
                prev_hand_y = wrist_y
                prev_scroll_y = None
                was_pinching = False

            # ── BRIGHTNESS CONTROL ───────────────────
            elif confirmed_gesture == "brightness":
                wrist_y = lm[WRIST].y
                if prev_hand_y is not None:
                    delta = prev_hand_y - wrist_y
                    current_bright = get_brightness_pct()
                    new_bright = current_bright + delta * BRIGHTNESS_SENSITIVITY * 100
                    set_brightness_pct(new_bright)
                    current_bright = get_brightness_pct()
                prev_hand_y = wrist_y
                prev_scroll_y = None
                was_pinching = False

            # ── PAUSE ────────────────────────────────
            elif confirmed_gesture == "pause":
                prev_scroll_y = None
                prev_hand_y = None
                was_pinching = False

            else:
                prev_scroll_y = None
                prev_hand_y = None

            # Release drag if gesture changed from left_click
            if confirmed_gesture != "left_click" and was_pinching:
                last_click_release_time = now
                was_pinching = False
                if is_dragging:
                    pyautogui.mouseUp(_pause=False)
                    is_dragging = False

            if confirmed_gesture not in ("scroll", "screenshot"):
                peace_start_pos = None

        else:
            # No hand detected
            prev_scroll_y = None
            prev_hand_y = None
            peace_start_pos = None
            trail.clear()

            if was_pinching:
                last_click_release_time = now
                was_pinching = False
            if is_dragging:
                pyautogui.mouseUp(_pause=False)
                is_dragging = False

        # ── Draw HUD ─────────────────────────────────
        draw_roi(frame)
        draw_gesture_trail(frame, list(trail))
        draw_gesture_label(frame, display_gesture, extra_hud)
        draw_fps(frame, display_fps, latency_ms)

        # Volume / brightness bars (show when active or recently active)
        vol_display = current_vol if confirmed_gesture == "volume" else None
        bright_display = current_bright if confirmed_gesture == "brightness" else None
        if confirmed_gesture == "volume":
            draw_volume_bar(frame, current_vol)
        if confirmed_gesture == "brightness":
            draw_brightness_bar(frame, current_bright)

        draw_status_bar(frame, display_gesture,
                        vol_pct=current_vol if HAS_VOLUME else None,
                        bright_pct=current_bright if HAS_BRIGHTNESS else None)

        cv2.imshow("Hand Gesture Mouse Control", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    # Cleanup
    if is_dragging:
        pyautogui.mouseUp(_pause=False)
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("[INFO] Hand Gesture Mouse Control stopped.")


if __name__ == "__main__":
    main()
