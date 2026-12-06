"""Station settings for feature 01 (live camera view).

Plain constants, no logic. Later these values move to configs/station.yaml.
"""

# Intel RealSense D435
CAMERA_SERIAL: str | None = None  # None = first RealSense camera found
COLOR_WIDTH = 1280
COLOR_HEIGHT = 720
COLOR_FPS = 30
FRAME_TIMEOUT_MS = 5000

# OpenCV window
WINDOW_NAME = "Assembly Assistant"
QUIT_KEY = "q"
