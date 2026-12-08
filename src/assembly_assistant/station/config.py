"""Station settings (features 01 and 02).

Plain constants, no logic. Later these values move to configs/station.yaml.
"""

from pathlib import Path

# Repository root: src/assembly_assistant/station/config.py -> 3 levels up from station/
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Intel RealSense D435
CAMERA_SERIAL: str | None = None  # None = first RealSense camera found
COLOR_WIDTH = 1280
COLOR_HEIGHT = 720
COLOR_FPS = 30
FRAME_TIMEOUT_MS = 5000

# MediaPipe hand landmarker
HAND_MODEL_PATH = PROJECT_ROOT / "models" / "mediapipe" / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
NUM_HANDS = 2
MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
# Swap "Left"/"Right". Tested with mediapipe 1.3.0: the labels are correct for a
# normal (not mirrored) camera image, so False. Set True if they look swapped.
FLIP_HANDEDNESS = False

# Drawing colors (BGR)
LANDMARK_COLOR = (0, 0, 255)  # red points
CONNECTION_COLOR = (0, 255, 0)  # green bones
LABEL_COLOR = (255, 255, 255)  # white text

# FPS counter
SHOW_FPS = True

# OpenCV window
WINDOW_NAME = "Assembly Assistant"
QUIT_KEY = "q"
