"""Station settings (features 01, 02 and 06-09).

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

# Video client (feature 06): camera + window on the laptop, VLM on kiserver
SERVER_WS_URL = "ws://127.0.0.1:8766"  # the server, through the SSH tunnel
CAPTURE_WIDTH = 1280  # camera image; the sent image is a crop of it (feature 09). 1920 x 1080
CAPTURE_HEIGHT = 720  # gives more detail when zoomed in, if the USB 3 port keeps 30 fps
CLIENT_WIDTH = 640  # sent image
CLIENT_HEIGHT = 480
JPEG_QUALITY = 80  # 0 to 100
# The choices and the history length are in server/config.py (FPS_CHOICES, WINDOW_CHOICES,
# HISTORY_LEN), so laptop and server use the same values.
FPS_KEY = "f"  # VLM sampling fps: next value of FPS_CHOICES (2 / 4 / 8)
WINDOW_KEY = "w"  # VLM window: next value of WINDOW_CHOICES (2 / 3 / 4 s)
SAMPLE_BANNER_S = 3.0  # how long "SAMPLED for report" stays on screen (feature 07)
DETECTOR_KEY = "d"  # YOLOE detector before the VLM on/off (feature 08)
# Feature 09: digital zoom, and demonstrations for the VLM
ZOOM_IN_KEYS = "+="  # "=" is "+" without Shift on many keyboards
ZOOM_OUT_KEYS = "-_"
ZOOM_STEP = 1.25  # factor per key press
ZOOM_MAX = 4.0
DEMO_KEYS = {  # press = start recording a demonstration with this label, again = stop
    "1": "pick_up",
    "2": "place",
    "3": "push",
    "4": "rotate",
    "5": "none",
}
DEMOS_KEY = "e"  # recorded examples in the VLM prompt on/off
BOX_FADE_S = 1.0  # boxes of the last call disappear this long after it (no calls in PAUSE)
GPU_PANEL_WIDTH = 230  # px, left side: kiserver GPU memory and KV-cache bars (feature 08)
GPU_STALE_S = 3.0  # no "gpu" message for this long: the panel says so
