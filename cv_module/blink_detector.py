"""
cv_module/blink_detector.py
Computer Vision module for:
  1. Gaze detection — is patient looking at the monitor?
  2. Double-blink detection — triggers EEG acquisition session
Uses MediaPipe Face Mesh for real-time facial landmark tracking.
No dlib required — MediaPipe is faster and lighter.
"""

import cv2
import numpy as np
import time
from collections import deque
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import CV

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError:
    MP_AVAILABLE = False
    print("⚠️  MediaPipe not installed. Install with: pip install mediapipe")


# MediaPipe landmark indices for eyes
# Left eye: 33, 7, 163, 144, 145, 153 (outer, inner, top, bottom)
# Right eye: 362, 382, 381, 380, 374, 373
LEFT_EYE_IDXS  = [33, 160, 158, 133, 153, 144]   # 6 landmarks for EAR
RIGHT_EYE_IDXS = [362, 385, 387, 263, 373, 380]


def eye_aspect_ratio(landmarks, eye_idxs, img_w: int, img_h: int) -> float:
    """
    Compute Eye Aspect Ratio (EAR) using 6 landmark points.
    EAR ≈ 0.25–0.35 when eye is open; < threshold when closed.
    Formula: EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    def lm_to_xy(idx):
        lm = landmarks[idx]
        return np.array([lm.x * img_w, lm.y * img_h])

    p1, p2, p3, p4, p5, p6 = [lm_to_xy(i) for i in eye_idxs]

    vertical1   = np.linalg.norm(p2 - p6)
    vertical2   = np.linalg.norm(p3 - p5)
    horizontal  = np.linalg.norm(p1 - p4)

    ear = (vertical1 + vertical2) / (2.0 * horizontal + 1e-6)
    return float(ear)


def gaze_score(landmarks, img_w: int, img_h: int) -> float:
    """
    Estimate if face is directed at monitor.
    Uses nose tip vs face midpoint offset as a proxy for yaw.
    Returns 0.0 (looking away) to 1.0 (looking at screen).
    """
    nose_tip = landmarks[1]
    left_ear  = landmarks[234]
    right_ear = landmarks[454]

    # Horizontal center of face
    face_cx = (left_ear.x + right_ear.x) / 2
    offset  = abs(nose_tip.x - face_cx)

    # If nose is close to center of the face horizontally, facing forward
    score = max(0.0, 1.0 - (offset / 0.15))
    return min(score, 1.0)


class BlinkDetector:
    """
    Real-time double-blink detector using webcam + MediaPipe.

    States:
      IDLE          → waiting for face + attention
      ATTENTIVE     → face detected, looking at screen
      BLINK_1       → first blink detected
      TRIGGER_READY → double blink confirmed → signal EEG module

    Usage:
        detector = BlinkDetector(callback=my_trigger_fn)
        detector.start()          # blocking — Ctrl+C to stop
        # or
        detector.process_frame(frame)  # manual per-frame usage
    """

    def __init__(self, callback=None, show_window: bool = True):
        """
        Args:
            callback:    Function called when double-blink is confirmed.
                         Receives no arguments.
            show_window: Show OpenCV debug window with EAR overlay.
        """
        self.callback    = callback
        self.show_window = show_window

        self.ear_threshold    = CV["gaze_threshold"]
        self.consec_frames    = CV["blink_consec_frames"]
        self.double_blink_win = CV["double_blink_window"]

        self._ear_history     = deque(maxlen=30)
        self._closed_frames   = 0
        self._blink_count     = 0
        self._last_blink_time = 0.0
        self._state           = "IDLE"
        self._is_attentive    = False

        self._face_mesh = None
        self._cap       = None

    def _init_mediapipe(self):
        if not MP_AVAILABLE:
            raise RuntimeError("MediaPipe not installed.")
        mp_face_mesh = mp.solutions.face_mesh
        self._face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=CV["face_detection_conf"],
            min_tracking_confidence=0.5,
        )

    def process_frame(self, frame: np.ndarray) -> dict:
        """
        Process one BGR frame. Returns status dict.

        Returns:
            {
              "face_detected": bool,
              "attentive":     bool,
              "ear":           float,
              "blink_count":   int,
              "triggered":     bool,   # True when double-blink confirmed
              "state":         str,
            }
        """
        if self._face_mesh is None:
            self._init_mediapipe()

        h, w = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._face_mesh.process(rgb)

        status = {
            "face_detected": False,
            "attentive":     False,
            "ear":           0.0,
            "blink_count":   self._blink_count,
            "triggered":     False,
            "state":         self._state,
        }

        if not result.multi_face_landmarks:
            self._state = "IDLE"
            return status

        lms = result.multi_face_landmarks[0].landmark
        status["face_detected"] = True

        # Gaze check
        gs = gaze_score(lms, w, h)
        status["attentive"] = gs > 0.6
        self._is_attentive  = status["attentive"]

        # EAR
        left_ear  = eye_aspect_ratio(lms, LEFT_EYE_IDXS,  w, h)
        right_ear = eye_aspect_ratio(lms, RIGHT_EYE_IDXS, w, h)
        ear = (left_ear + right_ear) / 2.0
        status["ear"] = ear
        self._ear_history.append(ear)

        # Blink detection state machine
        now = time.time()

        if ear < self.ear_threshold:
            self._closed_frames += 1
        else:
            if self._closed_frames >= self.consec_frames:
                # Eye just reopened → blink completed
                self._blink_count += 1
                self._last_blink_time = now

                if self._blink_count == 1:
                    self._state = "BLINK_1"
                elif self._blink_count >= 2:
                    # Check time window for double blink
                    if (now - self._last_blink_time) <= self.double_blink_win:
                        self._state   = "TRIGGER_READY"
                        self._blink_count = 0
                        status["triggered"] = True
                        if self.callback:
                            self.callback()

            self._closed_frames = 0

        # Reset blink counter if window expired
        if self._blink_count > 0 and (now - self._last_blink_time) > self.double_blink_win:
            self._blink_count = 0
            self._state = "ATTENTIVE" if self._is_attentive else "IDLE"

        status["blink_count"] = self._blink_count
        status["state"]       = self._state

        # Draw overlay if window enabled
        if self.show_window:
            self._draw_overlay(frame, status, ear)

        return status

    def _draw_overlay(self, frame: np.ndarray, status: dict, ear: float):
        """Draw EAR value, state, and blink indicator on frame."""
        h, w = frame.shape[:2]

        # Background panel
        cv2.rectangle(frame, (10, 10), (320, 130), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (320, 130), (100, 100, 100), 1)

        color = (0, 255, 0) if status["attentive"] else (0, 165, 255)
        cv2.putText(frame, f"EAR: {ear:.3f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"State: {status['state']}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"Blinks: {status['blink_count']}", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if status["triggered"]:
            cv2.putText(frame, "✓ DOUBLE BLINK DETECTED!", (w//2 - 200, h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

        # EAR bar
        bar_x, bar_y, bar_w, bar_h = 10, 140, 200, 15
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
        fill = int(bar_w * min(ear / 0.4, 1.0))
        fill_color = (0, 255, 0) if ear >= self.ear_threshold else (0, 0, 255)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), fill_color, -1)
        cv2.putText(frame, "EAR", (bar_x + bar_w + 5, bar_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    def start(self, camera_index: int = None):
        """Start webcam capture loop. Blocking — press Q to quit."""
        idx = camera_index if camera_index is not None else CV["camera_index"]
        self._cap = cv2.VideoCapture(idx)

        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera {idx}. Check camera_index in config.py")

        print(f"📷 Camera opened (index {idx}). Double-blink to trigger EEG session.")
        print("   Press Q to quit.")

        try:
            while True:
                ret, frame = self._cap.read()
                if not ret:
                    print("⚠️  Frame read failed.")
                    break

                status = self.process_frame(frame)

                if self.show_window:
                    cv2.imshow("BCI — Blink Detector", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        finally:
            self.release()

    def release(self):
        """Release camera and MediaPipe resources."""
        if self._cap:
            self._cap.release()
        if self._face_mesh:
            self._face_mesh.close()
        cv2.destroyAllWindows()


# ─── Simulation mode (no webcam) ─────────────────────────────────────────────

class SimulatedBlinkDetector:
    """
    Simulates blink detection without a real webcam.
    Fires a double-blink trigger at configurable intervals.
    Used in --mode run when no camera is available.
    """

    def __init__(self, callback=None, interval_seconds: float = 5.0):
        self.callback = callback
        self.interval = interval_seconds
        self._running = False
        self._thread  = None

    def start(self):
        import threading
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"👁️  Simulated blink detector started (firing every {self.interval}s)")

    def _loop(self):
        while self._running:
            time.sleep(self.interval)
            print("👁️  [SIM] Double-blink triggered!")
            if self.callback:
                self.callback()

    def stop(self):
        self._running = False


if __name__ == "__main__":
    def on_double_blink():
        print("🎯 ACTION: Double blink confirmed — activating EEG!")

    detector = BlinkDetector(callback=on_double_blink, show_window=True)
    detector.start()
