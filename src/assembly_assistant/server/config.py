"""Server settings for features 04 and 05 (action recognition on kiserver).

Plain constants, no logic. The hand tracker values come from the station settings,
so MediaPipe works the same on the laptop and on the server.
"""

from assembly_assistant.station.config import (  # noqa: F401  (re-exported settings)
    FLIP_HANDEDNESS,
    HAND_MODEL_PATH,
    HAND_MODEL_URL,
    MIN_HAND_DETECTION_CONFIDENCE,
    MIN_HAND_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    NUM_HANDS,
    PROJECT_ROOT,
)

# WebSocket server: only reachable through the SSH tunnel
WS_HOST = "127.0.0.1"
WS_PORT = 8766  # 8765 is used by scripts/serve_pipeline.py on kiserver
WS_MAX_MESSAGE_BYTES = 4 * 1024 * 1024

# VLM through Ollama (LangChain ChatOllama)
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
VLM_MODEL = "qwen3-vl:2b"
VLM_TEMPERATURE = 0.0
VLM_KEEP_ALIVE = "1h"  # keep the model in the GPU between calls (Ollama default: 5 min)
VLM_TIMEOUT_S = 30.0
# The installed qwen3-vl:2b is the "thinking" variant: Ollama's think=false does not stop it.
# True = start the answer with an empty <think></think> block, so the model answers at once.
VLM_SKIP_THINKING = True
VLM_NUM_PREDICT = 32  # maximum output tokens with VLM_SKIP_THINKING (the JSON needs about 7)
VLM_NUM_PREDICT_THINKING = 2048  # maximum output tokens if the model may think

# Start values of the two A/B switches (keys g and l on the laptop)
GATE_ENABLED = True
LANDMARK_TEXT_ENABLED = False

# Motion gate. Speed = mean speed of wrist + 5 fingertips, in image sizes per second.
GATE_OPEN_SPEED = 0.15
GATE_OPEN_FRAMES = 3  # frames in a row above GATE_OPEN_SPEED to open (~0.1 s)
GATE_CLOSE_SPEED = 0.05
GATE_CLOSE_FRAMES = 10  # frames in a row below GATE_CLOSE_SPEED (or no hand) to close (~0.33 s)
GATE_PRE_ROLL_MS = 300  # the "before" image is this long before the gate opened
RING_BUFFER_MS = 1500  # frames kept on the server for the "before" image
FINAL_CALL_ON_CLOSE = True  # one more VLM call with the end state when the gate closes

# Feature 05: raw VLM action recognition (no MediaPipe), server/raw_action_app.py
RAW_WINDOW_MS = 4000  # length of the window that the VLM sees
RAW_MAX_FRAMES = 120  # maximum frames kept in the window (4 s at 30 fps)
RAW_MIN_FRAMES = 30  # the first call waits for 1 s of video
# Ollama's qwen3-vl scales every image up to about 1 Mpx: each image costs about 1038 tokens,
# also at 320x240 (measured Dec 9, 2026). So the VLM gets every RAW_FRAME_STEP-th frame
# (12 frames, about 3 fps; the prompt says so), counted back from the newest frame.
RAW_FRAME_STEP = 10
# Image size to the VLM. A smaller size saves no tokens (see above), so the original size.
RAW_VLM_WIDTH = 640
RAW_VLM_HEIGHT = 480
RAW_VLM_JPEG_QUALITY = 80  # only used if a frame must be resized
RAW_NUM_CTX = 16384  # Ollama context for one call (12 images = about 12.8k tokens)
RAW_NUM_PREDICT = 96  # maximum output tokens (JSON with 10 numbers is about 40 tokens)
RAW_MAX_KEY_FRAMES = 10  # maximum saved key frames per call

# Log (logs/ is in .gitignore)
LOG_DIR = PROJECT_ROOT / "logs"
